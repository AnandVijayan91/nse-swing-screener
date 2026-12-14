"""SQLite persistence for Multi-User Auth, Watchlist, Swing Trade Journal, and Personal Profile."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from src.charges import calculate_groww_delivery_charges
from src.nse_universe import strip_exchange_suffix
from src.profiler import UserProfile

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DB_PATH = DATA_DIR / "portfolio.db"

_PBKDF2_ITERATIONS = 120_000


@contextmanager
def _get_conn() -> Iterator[sqlite3.Connection]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _hash_password(password: str) -> str:
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS)
    return f"{salt.hex()}${digest.hex()}"


def _verify_password(password: str, stored: str) -> bool:
    try:
        salt_hex, hash_hex = stored.split("$", 1)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
    except ValueError:
        return False
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS)
    return hmac.compare_digest(actual, expected)


def init_db() -> None:
    """Create tables if they do not exist and migrate legacy single-user tables cleanly."""
    with _get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                display_name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                email TEXT,
                is_admin INTEGER NOT NULL DEFAULT 0,
                is_guest INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS user_sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                expires_at TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )

        user_cols = {r["name"] for r in conn.execute("PRAGMA table_info(users)").fetchall()}
        if "email" not in user_cols:
            conn.execute("ALTER TABLE users ADD COLUMN email TEXT")
        if "is_admin" not in user_cols:
            conn.execute("ALTER TABLE users ADD COLUMN is_admin INTEGER NOT NULL DEFAULT 0")
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email ON users(email) WHERE email IS NOT NULL"
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS recovery_codes (
                code_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                used_at TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS password_reset_tokens (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                expires_at TEXT NOT NULL,
                used_at TEXT,
                created_at TEXT NOT NULL
            )
            """
        )

        # Ensure id=1 default local user exists for CLI / legacy local data
        has_user_1 = conn.execute("SELECT 1 FROM users WHERE id = 1").fetchone()
        if not has_user_1:
            now = datetime.now().isoformat(timespec="seconds")
            conn.execute(
                """
                INSERT OR IGNORE INTO users (id, username, display_name, password_hash, is_guest, created_at)
                VALUES (1, 'local', 'Local Trader', ?, 0, ?)
                """,
                (_hash_password(secrets.token_hex(16)), now),
            )

        admin_username = os.getenv("ADMIN_USERNAME", "").strip().lower()
        if admin_username:
            conn.execute(
                "UPDATE users SET is_admin = 1 WHERE username = ? AND is_guest = 0",
                (admin_username,),
            )

        # Migrate legacy tracked_stocks if it lacks user_id
        ts_exists = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='tracked_stocks'"
        ).fetchone()
        if ts_exists:
            ts_cols = {r["name"] for r in conn.execute("PRAGMA table_info(tracked_stocks)").fetchall()}
            if "user_id" not in ts_cols:
                trade_mode_expr = "COALESCE(trade_mode, 'Live')" if "trade_mode" in ts_cols else "'Live'"
                exit_price_expr = "COALESCE(exit_price, 0.0)" if "exit_price" in ts_cols else "0.0"
                closed_at_expr = "COALESCE(closed_at, '')" if "closed_at" in ts_cols else "''"
                realized_pnl_expr = "COALESCE(realized_pnl, 0.0)" if "realized_pnl" in ts_cols else "0.0"
                realized_r_expr = "COALESCE(realized_r, 0.0)" if "realized_r" in ts_cols else "0.0"

                conn.execute("ALTER TABLE tracked_stocks RENAME TO tracked_stocks_legacy")
                _create_tracked_stocks_table(conn)
                conn.execute(
                    f"""
                    INSERT INTO tracked_stocks (
                        user_id, symbol, name, sector, status, trade_mode, setup_type,
                        entry_price, stop_loss, target_price, quantity, exit_price,
                        closed_at, realized_pnl, realized_r, source, notes, created_at, updated_at
                    )
                    SELECT
                        1, symbol, name, sector, status,
                        {trade_mode_expr}, setup_type,
                        entry_price, stop_loss, target_price, quantity,
                        {exit_price_expr}, {closed_at_expr},
                        {realized_pnl_expr}, {realized_r_expr},
                        source, notes, created_at, updated_at
                    FROM tracked_stocks_legacy
                    """
                )
                conn.execute("DROP TABLE tracked_stocks_legacy")
        else:
            _create_tracked_stocks_table(conn)

        # Migrate legacy user_profile if it uses id=1 instead of user_id
        up_exists = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='user_profile'"
        ).fetchone()
        if up_exists:
            up_cols = {r["name"] for r in conn.execute("PRAGMA table_info(user_profile)").fetchall()}
            if "user_id" not in up_cols:
                conn.execute("ALTER TABLE user_profile RENAME TO user_profile_legacy")
                _create_user_profile_table(conn)
                conn.execute(
                    """
                    INSERT INTO user_profile (
                        user_id, risk_tolerance, holding_horizon, style_preference,
                        capital_inr, risk_per_trade_pct, max_atr_pct, preferred_sectors_json, updated_at
                    )
                    SELECT
                        1, risk_tolerance, holding_horizon, style_preference,
                        capital_inr, risk_per_trade_pct, max_atr_pct, preferred_sectors_json, updated_at
                    FROM user_profile_legacy
                    """
                )
                conn.execute("DROP TABLE user_profile_legacy")
        else:
            _create_user_profile_table(conn)
        profile_cols = {r["name"] for r in conn.execute("PRAGMA table_info(user_profile)").fetchall()}
        if "max_position_pct" not in profile_cols:
            conn.execute(
                "ALTER TABLE user_profile ADD COLUMN max_position_pct REAL NOT NULL DEFAULT 20.0"
            )


def _create_tracked_stocks_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS tracked_stocks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL DEFAULT 1,
            symbol TEXT NOT NULL,
            name TEXT DEFAULT '',
            sector TEXT DEFAULT '',
            status TEXT NOT NULL DEFAULT 'Watching',
            trade_mode TEXT NOT NULL DEFAULT 'Live',
            setup_type TEXT DEFAULT '',
            entry_price REAL DEFAULT 0.0,
            stop_loss REAL DEFAULT 0.0,
            target_price REAL DEFAULT 0.0,
            quantity INTEGER DEFAULT 0,
            exit_price REAL DEFAULT 0.0,
            closed_at TEXT DEFAULT '',
            realized_pnl REAL DEFAULT 0.0,
            realized_r REAL DEFAULT 0.0,
            source TEXT DEFAULT 'Manual',
            notes TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE(user_id, symbol)
        )
        """
    )


def _create_user_profile_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS user_profile (
            user_id INTEGER PRIMARY KEY,
            risk_tolerance TEXT NOT NULL,
            holding_horizon TEXT NOT NULL,
            style_preference TEXT NOT NULL,
            capital_inr REAL NOT NULL,
            risk_per_trade_pct REAL NOT NULL,
            max_atr_pct REAL NOT NULL,
            max_position_pct REAL NOT NULL DEFAULT 20.0,
            preferred_sectors_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )


def normalize_email(email: str) -> str:
    return (email or "").strip().lower()


def is_valid_email(email: str) -> bool:
    return bool(re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", normalize_email(email)))


def register_user(
    username: str,
    password: str,
    display_name: str = "",
    email: str = "",
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """Create a new tester/user account with salted PBKDF2 password hashing."""
    init_db()
    clean_user = username.strip().lower()
    if len(clean_user) < 3 or not clean_user.replace("_", "").replace("-", "").isalnum():
        return False, "Username must be at least 3 alphanumeric characters (letters, numbers, _ or -).", None
    if clean_user == "local":
        return False, "Username 'local' is reserved.", None
    if len(password) < 6:
        return False, "Password must be at least 6 characters.", None
    clean_email = normalize_email(email)
    if clean_email and not is_valid_email(clean_email):
        return False, "Enter a valid recovery email address.", None

    clean_display = display_name.strip() or clean_user
    now = datetime.now().isoformat(timespec="seconds")
    pw_hash = _hash_password(password)

    with _get_conn() as conn:
        existing = conn.execute("SELECT id FROM users WHERE username = ?", (clean_user,)).fetchone()
        if existing:
            return False, f"Username '{clean_user}' is already taken.", None
        if clean_email and conn.execute(
            "SELECT id FROM users WHERE email = ?", (clean_email,)
        ).fetchone():
            return False, "That recovery email is already used by another account.", None
        cur = conn.execute(
            """
            INSERT INTO users
                (username, display_name, password_hash, email, is_admin, is_guest, created_at)
            VALUES (?, ?, ?, ?, ?, 0, ?)
            """,
            (
                clean_user,
                clean_display,
                pw_hash,
                clean_email or None,
                1 if clean_user == os.getenv("ADMIN_USERNAME", "").strip().lower() else 0,
                now,
            ),
        )
        user_row = conn.execute(
            "SELECT id, username, display_name, email, is_admin, is_guest, created_at FROM users WHERE id = ?",
            (cur.lastrowid,),
        ).fetchone()
    return True, "Account created!", dict(user_row) if user_row else None


def authenticate_user(username: str, password: str) -> Optional[Dict[str, Any]]:
    """Verify credentials and return public user metadata if valid."""
    init_db()
    clean_user = username.strip().lower()
    if not clean_user or not password:
        return None
    with _get_conn() as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (clean_user,)).fetchone()
    if not row or not _verify_password(password, row["password_hash"]):
        return None
    return {
        "id": int(row["id"]),
        "username": row["username"],
        "display_name": row["display_name"],
        "email": row["email"] or "",
        "is_admin": bool(row["is_admin"]),
        "is_guest": bool(row["is_guest"]),
        "created_at": row["created_at"],
    }


def create_guest_user() -> Dict[str, Any]:
    """Create an isolated temporary guest account so concurrent testers never collide."""
    init_db()
    guest_name = f"guest_{secrets.token_hex(4)}"
    now = datetime.now().isoformat(timespec="seconds")
    pw_hash = _hash_password(secrets.token_hex(16))
    with _get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO users (username, display_name, password_hash, is_guest, created_at)
            VALUES (?, ?, ?, 1, ?)
            """,
            (guest_name, f"Guest ({guest_name[-4:].upper()})", pw_hash, now),
        )
        user_row = conn.execute(
            "SELECT id, username, display_name, email, is_admin, is_guest, created_at FROM users WHERE id = ?",
            (cur.lastrowid,),
        ).fetchone()
    return dict(user_row)


def _hash_session_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def create_session_token(user_id: int, ttl_days: int = 7) -> str:
    """Create a persistent opaque session token valid for `ttl_days`."""
    init_db()
    raw_token = secrets.token_urlsafe(24)
    token_hash = _hash_session_token(raw_token)
    now = datetime.now()
    expires = (now + timedelta(days=ttl_days)).isoformat(timespec="seconds")
    with _get_conn() as conn:
        conn.execute(
            "DELETE FROM user_sessions WHERE expires_at <= ?",
            (now.isoformat(timespec="seconds"),),
        )
        conn.execute(
            """
            INSERT INTO user_sessions (token_hash, user_id, expires_at, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (token_hash, int(user_id), expires, now.isoformat(timespec="seconds")),
        )
    return raw_token


def get_user_by_session_token(raw_token: str) -> Optional[Dict[str, Any]]:
    """Return user metadata if `raw_token` matches an active, unexpired session."""
    if not raw_token or not raw_token.strip():
        return None
    init_db()
    token_hash = _hash_session_token(raw_token.strip())
    now_iso = datetime.now().isoformat(timespec="seconds")
    with _get_conn() as conn:
        row = conn.execute(
            """
            SELECT u.id, u.username, u.display_name, u.email, u.is_admin, u.is_guest, u.created_at
            FROM user_sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = ? AND s.expires_at > ?
            """,
            (token_hash, now_iso),
        ).fetchone()
    if not row:
        return None
    return {
        "id": int(row["id"]),
        "username": row["username"],
        "display_name": row["display_name"],
        "email": row["email"] or "",
        "is_admin": bool(row["is_admin"]),
        "is_guest": bool(row["is_guest"]),
        "created_at": row["created_at"],
    }


def revoke_session_token(raw_token: str) -> None:
    """Invalidate a session token on explicit logout."""
    if not raw_token or not raw_token.strip():
        return
    init_db()
    token_hash = _hash_session_token(raw_token.strip())
    with _get_conn() as conn:
        conn.execute("DELETE FROM user_sessions WHERE token_hash = ?", (token_hash,))


def set_recovery_email(user_id: int, email: str, current_password: str) -> Tuple[bool, str]:
    """Set/change recovery email after verifying the current password."""
    init_db()
    clean_email = normalize_email(email)
    if not is_valid_email(clean_email):
        return False, "Enter a valid recovery email address."
    with _get_conn() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (int(user_id),)).fetchone()
        if not row or row["is_guest"] or not _verify_password(current_password, row["password_hash"]):
            return False, "Current password is incorrect."
        duplicate = conn.execute(
            "SELECT id FROM users WHERE email = ? AND id != ?", (clean_email, int(user_id))
        ).fetchone()
        if duplicate:
            return False, "That recovery email is already used by another account."
        conn.execute("UPDATE users SET email = ? WHERE id = ?", (clean_email, int(user_id)))
    return True, "Recovery email saved."


def create_password_reset_token(
    username_or_email: str, ttl_minutes: int = 30
) -> Optional[Tuple[str, str]]:
    """Create a single-use reset token and return (recovery_email, raw_token).

    Returns None for unknown/guest/no-email accounts so callers can show the
    same generic response without revealing whether an account exists.
    """
    init_db()
    identifier = (username_or_email or "").strip().lower()
    if not identifier:
        return None
    now = datetime.now()
    raw_token = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
    expires = (now + timedelta(minutes=ttl_minutes)).isoformat(timespec="seconds")
    with _get_conn() as conn:
        row = conn.execute(
            """
            SELECT id, email FROM users
            WHERE (username = ? OR email = ?) AND is_guest = 0 AND email IS NOT NULL
            """,
            (identifier, identifier),
        ).fetchone()
        if not row:
            return None
        # Basic rate limit: at most 3 unused tokens created in the last hour.
        recent = conn.execute(
            """
            SELECT COUNT(*) AS n FROM password_reset_tokens
            WHERE user_id = ? AND created_at > ?
            """,
            (int(row["id"]), (now - timedelta(hours=1)).isoformat(timespec="seconds")),
        ).fetchone()["n"]
        if recent >= 3:
            return None
        conn.execute(
            "DELETE FROM password_reset_tokens WHERE user_id = ? AND used_at IS NULL",
            (int(row["id"]),),
        )
        conn.execute(
            """
            INSERT INTO password_reset_tokens
                (token_hash, user_id, expires_at, used_at, created_at)
            VALUES (?, ?, ?, NULL, ?)
            """,
            (token_hash, int(row["id"]), expires, now.isoformat(timespec="seconds")),
        )
    return str(row["email"]), raw_token


def reset_password_with_token(raw_token: str, new_password: str) -> Tuple[bool, str]:
    """Reset a password with a valid token and revoke all existing sessions."""
    init_db()
    if len(new_password) < 6:
        return False, "Password must be at least 6 characters."
    token = (raw_token or "").strip()
    if not token:
        return False, "Enter the reset token from your email."
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    now_iso = datetime.now().isoformat(timespec="seconds")
    with _get_conn() as conn:
        row = conn.execute(
            """
            SELECT user_id FROM password_reset_tokens
            WHERE token_hash = ? AND used_at IS NULL AND expires_at > ?
            """,
            (token_hash, now_iso),
        ).fetchone()
        if not row:
            return False, "Reset token is invalid or expired. Request a new one."
        user_id = int(row["user_id"])
        conn.execute(
            "UPDATE users SET password_hash = ? WHERE id = ?",
            (_hash_password(new_password), user_id),
        )
        conn.execute(
            "UPDATE password_reset_tokens SET used_at = ? WHERE token_hash = ?",
            (now_iso, token_hash),
        )
        conn.execute("DELETE FROM password_reset_tokens WHERE user_id = ? AND used_at IS NULL", (user_id,))
        conn.execute("DELETE FROM user_sessions WHERE user_id = ?", (user_id,))
    return True, "Password reset successfully. Sign in with your new password."


_RECOVERY_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def _normalize_recovery_code(code: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (code or "").upper())


def _hash_recovery_code(code: str) -> str:
    return hashlib.sha256(_normalize_recovery_code(code).encode("utf-8")).hexdigest()


def generate_recovery_codes(
    user_id: int, current_password: str, count: int = 8
) -> Tuple[bool, str, List[str]]:
    """Replace unused recovery codes after verifying the current password."""
    init_db()
    codes = []
    for _ in range(max(1, min(count, 12))):
        raw = "".join(secrets.choice(_RECOVERY_ALPHABET) for _ in range(12))
        codes.append(f"{raw[:4]}-{raw[4:8]}-{raw[8:]}")
    now = datetime.now().isoformat(timespec="seconds")
    with _get_conn() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (int(user_id),)).fetchone()
        if not row or row["is_guest"] or not _verify_password(current_password, row["password_hash"]):
            return False, "Current password is incorrect.", []
        conn.execute(
            "DELETE FROM recovery_codes WHERE user_id = ? AND used_at IS NULL",
            (int(user_id),),
        )
        conn.executemany(
            "INSERT INTO recovery_codes (code_hash, user_id, used_at, created_at) VALUES (?, ?, NULL, ?)",
            [(_hash_recovery_code(code), int(user_id), now) for code in codes],
        )
    return True, "Save these recovery codes now. They will not be shown again.", codes


def count_recovery_codes(user_id: int) -> int:
    init_db()
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM recovery_codes WHERE user_id = ? AND used_at IS NULL",
            (int(user_id),),
        ).fetchone()
    return int(row["n"])


def _set_password_and_revoke(conn: sqlite3.Connection, user_id: int, new_password: str) -> None:
    conn.execute(
        "UPDATE users SET password_hash = ? WHERE id = ?",
        (_hash_password(new_password), int(user_id)),
    )
    conn.execute("DELETE FROM user_sessions WHERE user_id = ?", (int(user_id),))
    conn.execute(
        "DELETE FROM password_reset_tokens WHERE user_id = ? AND used_at IS NULL",
        (int(user_id),),
    )


def reset_password_with_recovery_code(
    username: str, recovery_code: str, new_password: str
) -> Tuple[bool, str]:
    """Reset a password using one single-use recovery code."""
    init_db()
    if len(new_password) < 6:
        return False, "Password must be at least 6 characters."
    clean_user = (username or "").strip().lower()
    code_hash = _hash_recovery_code(recovery_code)
    now_iso = datetime.now().isoformat(timespec="seconds")
    with _get_conn() as conn:
        row = conn.execute(
            """
            SELECT u.id AS user_id
            FROM users u
            JOIN recovery_codes r ON r.user_id = u.id
            WHERE u.username = ? AND u.is_guest = 0
              AND r.code_hash = ? AND r.used_at IS NULL
            """,
            (clean_user, code_hash),
        ).fetchone()
        if not row:
            return False, "Username or recovery code is invalid."
        user_id = int(row["user_id"])
        conn.execute(
            "UPDATE recovery_codes SET used_at = ? WHERE code_hash = ?",
            (now_iso, code_hash),
        )
        _set_password_and_revoke(conn, user_id, new_password)
    return True, "Password reset successfully. Sign in with your new password."


def list_users_for_admin(admin_user_id: int) -> List[Dict[str, Any]]:
    """List non-guest users, but only for an admin account."""
    init_db()
    with _get_conn() as conn:
        admin = conn.execute(
            "SELECT is_admin FROM users WHERE id = ? AND is_guest = 0",
            (int(admin_user_id),),
        ).fetchone()
        if not admin or not admin["is_admin"]:
            return []
        rows = conn.execute(
            """
            SELECT id, username, display_name, email, is_admin, created_at
            FROM users WHERE is_guest = 0 ORDER BY username
            """
        ).fetchall()
    return [dict(row) for row in rows]


def admin_reset_password(
    admin_user_id: int, target_username: str, new_password: str
) -> Tuple[bool, str]:
    """Reset another user's password; caller must be an admin."""
    init_db()
    if len(new_password) < 6:
        return False, "Password must be at least 6 characters."
    clean_user = (target_username or "").strip().lower()
    with _get_conn() as conn:
        admin = conn.execute(
            "SELECT is_admin FROM users WHERE id = ? AND is_guest = 0",
            (int(admin_user_id),),
        ).fetchone()
        if not admin or not admin["is_admin"]:
            return False, "Admin access required."
        target = conn.execute(
            "SELECT id FROM users WHERE username = ? AND is_guest = 0",
            (clean_user,),
        ).fetchone()
        if not target:
            return False, "User not found."
        _set_password_and_revoke(conn, int(target["id"]), new_password)
    return True, f"Password reset for {clean_user}. Existing sessions were revoked."


def server_admin_reset_password(target_username: str, new_password: str) -> Tuple[bool, str]:
    """Reset a password from the server CLI, where shell access is the authority."""
    init_db()
    if len(new_password) < 6:
        return False, "Password must be at least 6 characters."
    clean_user = (target_username or "").strip().lower()
    with _get_conn() as conn:
        target = conn.execute(
            "SELECT id FROM users WHERE username = ? AND is_guest = 0",
            (clean_user,),
        ).fetchone()
        if not target:
            return False, "User not found."
        _set_password_and_revoke(conn, int(target["id"]), new_password)
    return True, f"Password reset for {clean_user}. Existing sessions were revoked."


def reset_admin_password_with_bootstrap_token(
    username: str, bootstrap_token: str, new_password: str
) -> Tuple[bool, str]:
    """Reset ADMIN_USERNAME using ADMIN_RESET_TOKEN from deployment secrets.

    This is for a locked-out admin on hosts without shell access. The token
    should be long/random and removed or rotated immediately after use.
    """
    init_db()
    if len(new_password) < 6:
        return False, "Password must be at least 6 characters."
    admin_username = os.getenv("ADMIN_USERNAME", "").strip().lower()
    expected_token = os.getenv("ADMIN_RESET_TOKEN", "").strip()
    clean_user = (username or "").strip().lower()
    supplied_token = (bootstrap_token or "").strip()
    if (
        not admin_username
        or len(expected_token) < 16
        or clean_user != admin_username
        or not hmac.compare_digest(supplied_token, expected_token)
    ):
        return False, "Admin reset token is invalid or not configured."
    with _get_conn() as conn:
        target = conn.execute(
            "SELECT id FROM users WHERE username = ? AND is_guest = 0",
            (clean_user,),
        ).fetchone()
        if not target:
            return False, "Admin user not found."
        conn.execute("UPDATE users SET is_admin = 1 WHERE id = ?", (int(target["id"]),))
        _set_password_and_revoke(conn, int(target["id"]), new_password)
    return True, (
        "Admin password reset successfully. Remove or rotate ADMIN_RESET_TOKEN now."
    )


def load_profile(user_id: int = 1) -> UserProfile:
    init_db()
    with _get_conn() as conn:
        row = conn.execute("SELECT * FROM user_profile WHERE user_id = ?", (int(user_id),)).fetchone()
    if not row:
        return UserProfile()
    try:
        sectors = json.loads(row["preferred_sectors_json"] or "[]")
    except json.JSONDecodeError:
        sectors = []
    return UserProfile(
        risk_tolerance=row["risk_tolerance"],
        holding_horizon=row["holding_horizon"],
        style_preference=row["style_preference"],
        capital_inr=float(row["capital_inr"]),
        risk_per_trade_pct=float(row["risk_per_trade_pct"]),
        max_atr_pct=float(row["max_atr_pct"]),
        max_position_pct=float(row["max_position_pct"] or 20.0),
        preferred_sectors=sectors,
    )


def save_profile(profile: UserProfile, user_id: int = 1) -> None:
    init_db()
    now = datetime.now().isoformat(timespec="seconds")
    with _get_conn() as conn:
        conn.execute(
            """
            INSERT INTO user_profile (
                user_id, risk_tolerance, holding_horizon, style_preference,
                capital_inr, risk_per_trade_pct, max_atr_pct, max_position_pct,
                preferred_sectors_json, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                risk_tolerance = excluded.risk_tolerance,
                holding_horizon = excluded.holding_horizon,
                style_preference = excluded.style_preference,
                capital_inr = excluded.capital_inr,
                risk_per_trade_pct = excluded.risk_per_trade_pct,
                max_atr_pct = excluded.max_atr_pct,
                max_position_pct = excluded.max_position_pct,
                preferred_sectors_json = excluded.preferred_sectors_json,
                updated_at = excluded.updated_at
            """,
            (
                int(user_id),
                profile.risk_tolerance,
                profile.holding_horizon,
                profile.style_preference,
                profile.capital_inr,
                profile.risk_per_trade_pct,
                profile.max_atr_pct,
                profile.max_position_pct,
                json.dumps(profile.preferred_sectors),
                now,
            ),
        )


def list_tracked_stocks(
    status: Optional[str] = None,
    trade_mode: Optional[str] = None,
    user_id: int = 1,
) -> List[Dict[str, Any]]:
    init_db()
    clauses = ["user_id = ?"]
    params: List[Any] = [int(user_id)]
    if status and status != "All":
        clauses.append("status = ?")
        params.append(status)
    if trade_mode and trade_mode != "All":
        clauses.append("trade_mode = ?")
        params.append(trade_mode)

    where = f"WHERE {' AND '.join(clauses)}"
    with _get_conn() as conn:
        rows = conn.execute(f"SELECT * FROM tracked_stocks {where} ORDER BY updated_at DESC", params).fetchall()
    return [dict(r) for r in rows]


def upsert_tracked_stock(
    symbol: str,
    name: str = "",
    sector: str = "",
    status: str = "Watching",
    setup_type: str = "",
    entry_price: float = 0.0,
    stop_loss: float = 0.0,
    target_price: float = 0.0,
    quantity: int = 0,
    source: str = "Manual",
    notes: str = "",
    trade_mode: str = "Live",
    user_id: int = 1,
) -> None:
    init_db()
    clean_symbol = strip_exchange_suffix(symbol)
    now = datetime.now().isoformat(timespec="seconds")
    with _get_conn() as conn:
        conn.execute(
            """
            INSERT INTO tracked_stocks (
                user_id, symbol, name, sector, status, trade_mode, setup_type, entry_price, stop_loss,
                target_price, quantity, source, notes, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id, symbol) DO UPDATE SET
                name = CASE WHEN excluded.name != '' THEN excluded.name ELSE tracked_stocks.name END,
                sector = CASE WHEN excluded.sector != '' THEN excluded.sector ELSE tracked_stocks.sector END,
                status = excluded.status,
                trade_mode = excluded.trade_mode,
                setup_type = CASE WHEN excluded.setup_type != '' THEN excluded.setup_type ELSE tracked_stocks.setup_type END,
                entry_price = excluded.entry_price,
                stop_loss = excluded.stop_loss,
                target_price = excluded.target_price,
                quantity = excluded.quantity,
                source = excluded.source,
                notes = excluded.notes,
                updated_at = excluded.updated_at
            """,
            (
                int(user_id),
                clean_symbol,
                name,
                sector,
                status,
                trade_mode,
                setup_type,
                float(entry_price),
                float(stop_loss),
                float(target_price),
                int(quantity),
                source,
                notes,
                now,
                now,
            ),
        )


def close_tracked_stock(
    symbol: str,
    exit_price: float,
    notes: str = "",
    user_id: int = 1,
) -> Optional[Dict[str, Any]]:
    """Close a tracked/paper trade, compute net P&L after Groww delivery charges, and store realized R."""
    init_db()
    clean_symbol = strip_exchange_suffix(symbol)
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM tracked_stocks WHERE user_id = ? AND symbol = ?",
            (int(user_id), clean_symbol),
        ).fetchone()
        if not row:
            return None

        entry = float(row["entry_price"] or 0.0)
        sl = float(row["stop_loss"] or 0.0)
        qty = max(1, int(row["quantity"] or 1))
        costs = calculate_groww_delivery_charges(entry, float(exit_price), qty) if entry > 0 else None
        net_pnl = costs.net_pnl if costs else 0.0
        risk_per_share = (entry - sl) if (entry > 0 and sl > 0 and entry > sl) else max(entry * 0.02, 1.0)
        realized_r = ((float(exit_price) - entry) / risk_per_share) if entry > 0 else 0.0

        now = datetime.now().isoformat(timespec="seconds")
        merged_notes = notes.strip() or (row["notes"] or "")
        conn.execute(
            """
            UPDATE tracked_stocks
            SET status = 'Closed',
                exit_price = ?,
                closed_at = ?,
                realized_pnl = ?,
                realized_r = ?,
                notes = ?,
                updated_at = ?
            WHERE user_id = ? AND symbol = ?
            """,
            (float(exit_price), now, round(net_pnl, 2), round(realized_r, 2), merged_notes, now, int(user_id), clean_symbol),
        )
        updated = conn.execute(
            "SELECT * FROM tracked_stocks WHERE user_id = ? AND symbol = ?",
            (int(user_id), clean_symbol),
        ).fetchone()
    return dict(updated) if updated else None


def get_performance_stats(trade_mode: Optional[str] = None, user_id: int = 1) -> Dict[str, Any]:
    """Compute realized journal stats and cumulative P&L equity curve for closed trades."""
    closed = list_tracked_stocks(status="Closed", trade_mode=trade_mode, user_id=user_id)
    closed_sorted = sorted(closed, key=lambda r: r.get("closed_at") or r.get("updated_at") or "")
    if not closed_sorted:
        return {
            "closed_trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate_pct": 0.0,
            "total_net_pnl": 0.0,
            "avg_r": 0.0,
            "equity_curve": [],
        }

    wins = sum(1 for r in closed_sorted if float(r.get("realized_pnl") or 0.0) > 0)
    losses = len(closed_sorted) - wins
    total_pnl = sum(float(r.get("realized_pnl") or 0.0) for r in closed_sorted)
    avg_r = sum(float(r.get("realized_r") or 0.0) for r in closed_sorted) / len(closed_sorted)

    cum_pnl = 0.0
    curve: List[Dict[str, Any]] = []
    for idx, r in enumerate(closed_sorted, start=1):
        cum_pnl += float(r.get("realized_pnl") or 0.0)
        curve.append(
            {
                "Trade #": idx,
                "Symbol": r["symbol"],
                "Mode": r.get("trade_mode", "Live"),
                "Net P&L (₹)": round(float(r.get("realized_pnl") or 0.0), 2),
                "Cumulative P&L (₹)": round(cum_pnl, 2),
                "R": round(float(r.get("realized_r") or 0.0), 2),
                "Closed At": r.get("closed_at") or r.get("updated_at"),
            }
        )

    return {
        "closed_trades": len(closed_sorted),
        "wins": wins,
        "losses": losses,
        "win_rate_pct": round((wins / len(closed_sorted)) * 100.0, 1),
        "total_net_pnl": round(total_pnl, 2),
        "avg_r": round(avg_r, 2),
        "equity_curve": curve,
    }


def delete_tracked_stock(symbol: str, user_id: int = 1) -> None:
    init_db()
    clean_symbol = strip_exchange_suffix(symbol)
    with _get_conn() as conn:
        conn.execute("DELETE FROM tracked_stocks WHERE user_id = ? AND symbol = ?", (int(user_id), clean_symbol))
