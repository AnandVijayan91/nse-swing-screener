"""Daily digest builder and multi-channel alert dispatcher (File, Windows Toast, Telegram, Email)."""

from __future__ import annotations

import os
import smtplib
import subprocess
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Dict, List, Tuple

import requests

from src.profiler import select_diversified_top
from src.screener import MarketRegime, ScreenedStock

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DIGEST_FILE = DATA_DIR / "latest_digest.txt"


def build_daily_digest(
    stocks: List[ScreenedStock],
    tracked_rows: List[Dict[str, Any]],
    regime: MarketRegime,
) -> Tuple[str, List[str]]:
    """Build a concise daily swing digest and return (digest_text, urgent_alerts)."""
    stocks_by_sym = {s.symbol: s for s in stocks}
    urgent: List[str] = []

    for r in tracked_rows:
        if r.get("status") not in ("Open", "Watching"):
            continue
        sym = r["symbol"]
        live = stocks_by_sym.get(sym)
        if not live:
            continue
        sl = float(r.get("stop_loss") or 0.0)
        tgt = float(r.get("target_price") or 0.0)
        mode = r.get("trade_mode", "Live")
        if sl > 0 and live.close <= sl:
            urgent.append(f"[{mode}] {sym}: STOP LOSS HIT (CMP ₹{live.close:,.2f} <= SL ₹{sl:,.2f})")
        elif tgt > 0 and live.close >= tgt:
            urgent.append(f"[{mode}] {sym}: TARGET HIT (CMP ₹{live.close:,.2f} >= T1 ₹{tgt:,.2f})")
        elif live.rsi_14 >= 72.0:
            urgent.append(f"[{mode}] {sym}: Overbought RSI {live.rsi_14:.1f} (CMP ₹{live.close:,.2f})")

    affordable_active = [s for s in stocks if s.affordable and s.action_signal == "ENTER NOW"]
    if not affordable_active:
        affordable_active = [s for s in stocks if s.affordable]
    top_picks = select_diversified_top(affordable_active or stocks, limit=3, max_per_sector=2)

    lines = [
        f"NSE Swing Digest — {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Market: {regime.regime_label} | Nifty 50: {regime.nifty_close:,.2f} | RSI: {regime.nifty_rsi14:.1f}",
        "",
    ]
    if urgent:
        lines.append("URGENT TRACKER ALERTS:")
        lines.extend(f"- {u}" for u in urgent)
        lines.append("")
    else:
        lines.append("Tracker Alerts: None triggered.")
        lines.append("")

    lines.append("TOP 3 DIVERSIFIED SWING SETUPS:")
    for s in top_picks:
        lines.append(
            f"#{s.rank} {s.symbol} ({s.action_signal} | {s.best_setup} | Score {s.overall_rank_score}) — "
            f"Enter ₹{s.entry_zone_low:,.2f}-{s.entry_zone_high:,.2f} | Qty {s.suggested_qty} | "
            f"SL ₹{s.stop_loss:,.2f} | T1 ₹{s.target_1:,.2f} (Net +₹{s.net_profit_t1:,.0f})"
        )

    return "\n".join(lines), urgent


def send_telegram_alert(message: str, bot_token: str, chat_id: str, timeout: int = 10) -> Tuple[bool, str]:
    if not bot_token.strip() or not chat_id.strip():
        return False, "Telegram credentials not configured."
    url = f"https://api.telegram.org/bot{bot_token.strip()}/sendMessage"
    resp = requests.post(url, json={"chat_id": chat_id.strip(), "text": message}, timeout=timeout)
    if resp.status_code == 200:
        return True, "Telegram digest sent."
    return False, f"Telegram error ({resp.status_code}): {resp.text[:200]}"


def send_email_alert(
    subject: str,
    message: str,
    smtp_host: str,
    smtp_port: int,
    smtp_user: str,
    smtp_pass: str,
    to_email: str,
) -> Tuple[bool, str]:
    if not (smtp_host and smtp_user and smtp_pass and to_email):
        return False, "Email SMTP settings not configured."
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = smtp_user
    msg["To"] = to_email
    msg.set_content(message)

    with smtplib.SMTP(smtp_host, smtp_port, timeout=15) as server:
        server.starttls()
        server.login(smtp_user, smtp_pass)
        server.send_message(msg)
    return True, f"Email digest sent to {to_email}."


def send_password_reset_email(to_email: str, raw_token: str) -> Tuple[bool, str]:
    """Send a password-reset token using SMTP_* environment settings."""
    smtp_host = os.getenv("SMTP_HOST", "").strip()
    smtp_port = int(os.getenv("SMTP_PORT", "587") or 587)
    smtp_user = os.getenv("SMTP_USER", "").strip()
    smtp_pass = os.getenv("SMTP_PASS", "").strip()
    if not (smtp_host and smtp_user and smtp_pass and to_email):
        return False, "Password-reset email is not configured."
    base_url = os.getenv("APP_BASE_URL", "").strip().rstrip("/")
    if base_url:
        reset_instruction = f"Open this link and use the Forgot Password tab:\n{base_url}/?reset_token={raw_token}"
    else:
        reset_instruction = (
            "Open the app, choose Forgot Password, and enter this reset token:\n"
            f"{raw_token}"
        )
    message = (
        "A password reset was requested for your NSE Swing Screener account.\n\n"
        f"{reset_instruction}\n\n"
        "The token expires in 30 minutes and can be used once. "
        "If you did not request this, ignore this email."
    )
    return send_email_alert(
        "Reset your NSE Swing Screener password",
        message,
        smtp_host,
        smtp_port,
        smtp_user,
        smtp_pass,
        to_email,
    )


def send_windows_toast(title: str, body: str) -> Tuple[bool, str]:
    """Show a lightweight Windows notification balloon/toast without extra packages."""
    if os.name != "nt":
        return False, "Desktop toast only supported on Windows."
    safe_title = title.replace("'", "''")[:80]
    safe_body = body.replace("'", "''").replace("\n", " | ")[:220]
    ps_script = (
        "Add-Type -AssemblyName System.Windows.Forms; "
        "$n = New-Object System.Windows.Forms.NotifyIcon; "
        "$n.Icon = [System.Drawing.SystemIcons]::Information; "
        "$n.Visible = $true; "
        f"$n.ShowBalloonTip(5000, '{safe_title}', '{safe_body}', [System.Windows.Forms.ToolTipIcon]::Info); "
        "Start-Sleep -Milliseconds 500; $n.Dispose()"
    )
    try:
        subprocess.run(["powershell", "-NoProfile", "-Command", ps_script], check=True, timeout=10, capture_output=True)
        return True, "Windows notification shown."
    except Exception as exc:
        return False, f"Toast skipped: {exc}"


def dispatch_digest(
    stocks: List[ScreenedStock],
    tracked_rows: List[Dict[str, Any]],
    regime: MarketRegime,
    show_toast: bool = True,
) -> Tuple[str, List[str]]:
    """Save digest to disk and dispatch to any configured alert channels."""
    digest_text, urgent = build_daily_digest(stocks, tracked_rows, regime)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    DIGEST_FILE.write_text(digest_text, encoding="utf-8")
    statuses = [f"Saved digest to {DIGEST_FILE.name}"]

    tg_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    tg_chat = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if tg_token and tg_chat:
        try:
            _, tg_msg = send_telegram_alert(digest_text, tg_token, tg_chat)
            statuses.append(tg_msg)
        except Exception as exc:
            statuses.append(f"Telegram failed: {exc}")

    smtp_host = os.getenv("SMTP_HOST", "").strip()
    smtp_port = int(os.getenv("SMTP_PORT", "587") or 587)
    smtp_user = os.getenv("SMTP_USER", "").strip()
    smtp_pass = os.getenv("SMTP_PASS", "").strip()
    to_email = os.getenv("ALERT_EMAIL_TO", "").strip()
    if smtp_host and smtp_user and smtp_pass and to_email:
        try:
            subject = (
                f"URGENT NSE Swing Alert ({len(urgent)})"
                if urgent
                else f"NSE Swing Daily Digest ({datetime.now().strftime('%d %b')})"
            )
            _, em_msg = send_email_alert(subject, digest_text, smtp_host, smtp_port, smtp_user, smtp_pass, to_email)
            statuses.append(em_msg)
        except Exception as exc:
            statuses.append(f"Email failed: {exc}")

    if show_toast and os.name == "nt":
        headline = f"{len(urgent)} Urgent NSE Alert(s)" if urgent else "NSE Swing Digest Ready"
        _, t_msg = send_windows_toast(headline, digest_text)
        statuses.append(t_msg)

    return digest_text, statuses
