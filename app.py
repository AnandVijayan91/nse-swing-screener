"""Interactive NSE Swing Trading Screener & Groww Portfolio Tracker."""

from __future__ import annotations

import html
import os
from dataclasses import fields as dataclass_fields
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import plotly.graph_objects as go
from dotenv import load_dotenv
from plotly.subplots import make_subplots
import streamlit as st

from src.alerts import dispatch_digest
from src.backtester import backtest_stock, backtest_universe, summarize_r_trades
from src.charges import calculate_groww_delivery_charges
from src.events import fetch_events
from src.fundamentals import build_decision_card, fetch_fundamentals
from src.groww_client import GrowwAuthError, GrowwClient, GrowwHolding, GrowwMargin, generate_access_token
from src.indicators import compute_indicators
from src.research_v4 import annotate_research_context
from src.research_v5 import annotate_early_entry
from src.portfolio_backtest import PortfolioBacktestConfig, run_portfolio_backtest, summarize_trades
from src.portfolio import PortfolioPosition, assess_candidate, average_correlation, parse_manual_holdings, summarize_portfolio
from src.nse_universe import ALL_NSE_EQUITY, StockMeta, build_sector_lookup, get_universe, strip_exchange_suffix, to_yf_ticker
from src.profiler import (
    UserProfile,
    apply_personal_fit_scores,
    calculate_position_size,
    inspect_personal_interest,
    refresh_copy_cards,
    select_diversified_top,
)
from src.screener import (
    ScreenedStock,
    attach_earnings_warnings,
    download_ohlcv_batch,
    evaluate_stock,
    run_screener,
)
from src.trade_manager import (
    MAX_HOLDING_OPTIONS,
    PREFERRED_HORIZONS,
    annualised_return_pct,
    assess_open_trade,
    benchmark_summary,
    checkpoint_dates,
    estimate_holding_plan,
)
from src.tracker_db import (
    authenticate_user,
    close_tracked_stock,
    create_guest_user,
    create_session_token,
    delete_tracked_stock,
    get_performance_stats,
    get_user_by_session_token,
    init_db,
    list_tracked_stocks,
    load_profile,
    register_user,
    revoke_session_token,
    save_profile,
    upsert_tracked_stock,
)

load_dotenv()
init_db()

st.set_page_config(
    page_title="Swing Helper",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .block-container { max-width: 1080px; padding-top: 1.2rem; }
    .stButton > button { min-height: 2.8rem; border-radius: 0.8rem; font-weight: 650; }
    div[data-testid="stRadio"] label { font-size: 1rem; }
    .simple-card { border: 1px solid rgba(148,163,184,.28); border-radius: 1rem; padding: 1rem; margin: .7rem 0; background: rgba(30,41,59,.35); }
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
        gap: 0.55rem;
        margin: 0.45rem 0 0.75rem 0;
    }
    .kpi-card {
        background: rgba(30, 41, 59, 0.58);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 0.65rem;
        padding: 0.6rem 0.75rem;
    }
    .kpi-label {
        font-size: 0.74rem;
        color: #94a3b8;
        margin-bottom: 0.15rem;
        line-height: 1.2;
    }
    .kpi-value {
        font-size: 1.08rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.25;
        word-break: break-word;
    }
    .kpi-sub {
        font-size: 0.74rem;
        color: #38bdf8;
        margin-top: 0.15rem;
        line-height: 1.2;
    }
    .kpi-sub.pos { color: #34d399; }
    .kpi-sub.neg { color: #f87171; }
    @media (max-width: 768px) {
        .block-container {
            padding: 0.75rem 0.75rem 2.5rem 0.75rem !important;
        }
        h1 { font-size: 1.4rem !important; line-height: 1.25 !important; }
        h2 { font-size: 1.15rem !important; }
        h3 { font-size: 1.02rem !important; }
        .kpi-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.45rem;
        }
        .kpi-value { font-size: 1.0rem; }
        [data-baseweb="tab-list"] {
            overflow-x: auto !important;
            scrollbar-width: none !important;
            gap: 0.25rem !important;
        }
        [data-baseweb="tab"] {
            white-space: nowrap !important;
            padding: 0.45rem 0.7rem !important;
            font-size: 0.85rem !important;
        }
        [data-testid="stCode"] pre, pre {
            font-size: 0.76rem !important;
            white-space: pre-wrap !important;
            word-break: break-word !important;
            overflow-x: auto !important;
        }
        .stButton > button, .stFormSubmitButton > button {
            min-height: 2.65rem !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _render_kpi_grid(items: List[Tuple[str, str, str, str]]) -> None:
    """Render responsive metric cards (`(label, value, sub, tone)` where tone is '', 'pos', or 'neg')."""
    cards_html = []
    for label, value, sub, tone in items:
        sub_cls = f"kpi-sub {tone}".strip()
        sub_html = f'<div class="{sub_cls}">{html.escape(sub)}</div>' if sub else ""
        cards_html.append(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">{html.escape(label)}</div>'
            f'<div class="kpi-value">{html.escape(value)}</div>'
            f'{sub_html}'
            f'</div>'
        )
    st.markdown(f'<div class="kpi-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)

ENV_FILE = Path(__file__).resolve().parent / ".env"


def _clear_user_session() -> None:
    """Clear user-specific authentication, persistent session token, and Groww state on logout."""
    sid = st.query_params.get("sid")
    if isinstance(sid, list):
        sid = sid[0] if sid else ""
    if sid:
        revoke_session_token(str(sid))
        st.query_params.pop("sid", None)
    for key in (
        "auth_user",
        "groww_token",
        "groww_holdings",
        "groww_margin",
        "groww_connected",
        "groww_sync_time",
        "groww_warning",
        "groww_error",
        "groww_auto_attempted",
    ):
        st.session_state.pop(key, None)


def _complete_login(user: Dict[str, Any]) -> None:
    """Persist login across browser refreshes using an opaque SQLite-backed session token."""
    st.session_state["auth_user"] = user
    st.query_params["sid"] = create_session_token(int(user["id"]))


def _render_auth_gate() -> Dict[str, Any]:
    """Require login, account creation, or isolated guest session before loading user data."""
    auth_user = st.session_state.get("auth_user")
    if auth_user:
        return auth_user

    sid = st.query_params.get("sid")
    if isinstance(sid, list):
        sid = sid[0] if sid else ""
    if sid:
        restored = get_user_by_session_token(str(sid))
        if restored:
            st.session_state["auth_user"] = restored
            return restored
        st.query_params.pop("sid", None)

    st.markdown(
        """
        <style>
        .block-container {
            max-width: 480px !important;
            padding-top: 1.5rem !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("📈 NSE Swing Screener")
    st.caption("Live NSE swing setups, personal strategy fit, paper trading & Groww sync.")

    with st.container(border=True):
        login_tab, signup_tab = st.tabs(["🔐 Sign In", "🆕 Create Account"])

        with login_tab:
            with st.form("login_form"):
                u_in = st.text_input("Username", placeholder="e.g. anand")
                p_in = st.text_input("Password", type="password", placeholder="Enter your password")
                if st.form_submit_button("Sign In", type="primary", width="stretch"):
                    user = authenticate_user(u_in, p_in)
                    if user:
                        _complete_login(user)
                        st.rerun()
                    else:
                        st.error("Invalid username or password.")

        with signup_tab:
            with st.form("signup_form"):
                new_user = st.text_input("Choose Username", placeholder="min 3 letters/numbers")
                new_name = st.text_input("Display Name (optional)", placeholder="e.g. Anand")
                new_pw = st.text_input("Password (min 6 chars)", type="password")
                new_pw2 = st.text_input("Confirm Password", type="password")
                if st.form_submit_button("Create Account & Enter", type="primary", width="stretch"):
                    if new_pw != new_pw2:
                        st.error("Passwords do not match.")
                    else:
                        ok, msg, created = register_user(new_user, new_pw, new_name)
                        if ok and created:
                            _complete_login(created)
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(msg)

    st.caption("Want to try right away without creating an account?")
    if st.button("🚀 Continue as Guest (Isolated Workspace)", type="secondary", width="stretch"):
        _complete_login(create_guest_user())
        st.rerun()

    st.stop()
    return {}


auth_user = _render_auth_gate()
CURRENT_USER_ID = int(auth_user["id"])


def _save_groww_env(access_token: str = "", api_key: str = "", api_secret: str = "") -> None:
    """Persist Groww credentials to local .env (only for local primary user)."""
    lines = [
        f"GROWW_ACCESS_TOKEN={access_token.strip()}",
        f"GROWW_API_KEY={api_key.strip()}",
        f"GROWW_API_SECRET={api_secret.strip()}",
    ]
    ENV_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _try_auto_sync_groww(user_id: int) -> None:
    """Auto-connect Groww from .env only for local primary user (id=1)."""
    if user_id != 1 or st.session_state.get("groww_auto_attempted"):
        return
    st.session_state["groww_auto_attempted"] = True

    api_key = os.getenv("GROWW_API_KEY", "").strip()
    api_secret = os.getenv("GROWW_API_SECRET", "").strip()
    token = os.getenv("GROWW_ACCESS_TOKEN", "").strip()
    if not token and not (api_key and api_secret):
        return

    try:
        if api_key and api_secret:
            token = generate_access_token(api_key, api_secret)
        client = GrowwClient(token)
        holdings, margin, warn = client.sync_account()
        st.session_state["groww_token"] = token
        st.session_state["groww_holdings"] = holdings
        st.session_state["groww_margin"] = margin
        st.session_state["groww_connected"] = True
        st.session_state["groww_sync_time"] = datetime.now().strftime("%H:%M:%S")
        if warn:
            st.session_state["groww_warning"] = warn
    except Exception as exc:
        st.session_state["groww_connected"] = False
        st.session_state["groww_error"] = str(exc)


_try_auto_sync_groww(CURRENT_USER_ID)


PROFILE_DEFAULTS = {
    "risk_tolerance": "Moderate",
    "holding_horizon": "1-3 Weeks",
    "style_preference": "High Win-Rate",
    "capital_inr": 200000.0,
    "risk_per_trade_pct": 1.5,
    "max_atr_pct": 4.5,
    "max_position_pct": 20.0,
    "max_holding_days": 180,
    "allow_holding_extension": True,
    "annual_target_pct": 11.0,
    "inflation_pct": 6.17,
    "fd_rate_pct": 6.25,
    "tax_rate_pct": 20.0,
    "preferred_sectors": [],
}


def _profile_value(profile, name):
    """Read profile fields safely during Streamlit hot-reload transitions.

    Streamlit Cloud can briefly run new app.py code with an older cached
    UserProfile class/object.  Defaults keep Phase 4 settings usable until
    the app is rebooted and all modules reload together.
    """
    value = getattr(profile, name, PROFILE_DEFAULTS.get(name))
    return PROFILE_DEFAULTS.get(name) if value is None else value


def _make_profile(**values):
    """Create UserProfile using only fields supported by the loaded class."""
    try:
        supported = {field.name for field in dataclass_fields(UserProfile)}
    except Exception:
        supported = set(values)
    profile = UserProfile(**{key: value for key, value in values.items() if key in supported})
    # Attach newer fields even if an older cached dataclass does not declare
    # them, so the rest of this run can use one consistent profile object.
    for key, value in values.items():
        if key not in supported:
            try:
                setattr(profile, key, value)
            except Exception:
                pass
    return profile


def _parse_trade_date(value: str) -> date:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).date()
    except Exception:
        return date.today()


def _holding_plan_for_stock(stock: ScreenedStock, profile: UserProfile, regime_label: str = ""):
    return estimate_holding_plan(
        entry_price=max(stock.entry_price, stock.entry_zone_high),
        target_1=stock.target_1,
        target_2=stock.target_2,
        atr_pct=stock.atr_pct,
        setup_type=stock.best_setup,
        setup_score=stock.best_setup_score,
        rs_60d_pct=stock.rs_60d_pct,
        above_sma50=stock.above_sma50,
        above_sma200=stock.above_sma200,
        regime_label=regime_label,
        preferred_horizon=_profile_value(profile, "holding_horizon"),
        max_holding_days=_profile_value(profile, "max_holding_days"),
        allow_extension=_profile_value(profile, "allow_holding_extension"),
    )


def _render_benchmark(summary) -> None:
    st.subheader("Are you beating inflation and FD?")
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Net profit so far", f"₹{summary.net_pnl:,.0f}", f"{summary.net_return_pct:+.2f}% of capital")
    b2.metric("Inflation hurdle / year", f"₹{summary.inflation_amount:,.0f}")
    b3.metric("FD hurdle / year", f"₹{summary.fd_amount:,.0f}")
    b4.metric("Your annual target", f"₹{summary.target_amount:,.0f}")
    pace = f" Annualised pace: {summary.annualised_return_pct:+.2f}%." if summary.annualised_return_pct is not None else ""
    st.info(f"**{summary.verdict}.**{pace} Estimated tax included: ₹{summary.estimated_tax:,.0f}.")
    st.caption("Benchmark uses realised profit plus open-position profit after estimated selling charges, then estimated tax. Short periods are not judged as a full year.")


def _render_trade_assessments(assessments: List[dict], title: str = "Trade Manager — what to do with open trades") -> None:
    st.subheader(title)
    if not assessments:
        st.caption("No open tracked trades yet. Add a holding in My Trades and Swing Helper will show Hold / Reduce / Exit actions here.")
        return
    for item in assessments:
        assessment = item["assessment"]
        icon = {
            "Exit": "🔴", "Review urgently": "🟠", "Reduce": "🟡",
            "Book partial profit": "🟢", "Move stop loss": "🟢", "Hold": "🔵",
        }.get(assessment.action, "⚪")
        r_text = f"{assessment.r_multiple:+.2f}R" if assessment.r_multiple is not None else "R unknown"
        st.markdown(
            f"### {icon} {item['symbol']} — {assessment.action}"
        )
        st.write(
            f"**Status:** {assessment.status} • **Held:** {assessment.days_held} days • "
            f"**Net P&L:** ₹{assessment.net_pnl:,.0f} ({assessment.pnl_pct:+.2f}%, {r_text}) • "
            f"**Current:** ₹{item['current_price']:,.2f}"
        )
        details = []
        if assessment.distance_to_stop_pct is not None:
            details.append(f"Stop loss is {assessment.distance_to_stop_pct:.1f}% below current price")
        if assessment.distance_to_target_pct is not None:
            details.append(f"Target is {assessment.distance_to_target_pct:.1f}% above current price")
        if assessment.trailing_stop:
            details.append(f"Suggested trailing stop: ₹{assessment.trailing_stop:,.2f}")
        if details:
            st.caption(" • ".join(details))
        for reason in assessment.reasons:
            st.markdown(f"- {reason}")


def _stocks_to_df(stocks: List[ScreenedStock]) -> pd.DataFrame:
    if not stocks:
        return pd.DataFrame()
    return pd.DataFrame(
        [
            {
                "Rank": s.rank,
                "Symbol": s.symbol,
                "Action": s.action_signal,
                "Overall Score": s.overall_rank_score,
                "Personal Fit": s.personal_fit_score,
                "Strategy": s.best_setup,
                "Setup Score": s.best_setup_score,
                "Close (₹)": s.close,
                "1D %": s.change_1d_pct,
                "Weekly": s.weekly_trend,
                "Affordable": "Yes" if s.affordable else "Over Budget",
                "Entry Zone (₹)": f"{s.entry_zone_low:,.2f} - {s.entry_zone_high:,.2f}",
                "Stop Loss (₹)": s.stop_loss,
                "Target 1 (₹)": s.target_1,
                "Target 2 (₹)": s.target_2,
                "Qty": s.suggested_qty,
                "Capital (₹)": s.capital_required,
                "Est. Charges (₹)": s.est_charges_t1,
                "Net T1 (₹)": s.net_profit_t1,
                "Breakeven (₹)": s.breakeven_price,
                "Risk %": s.risk_pct,
                "R:R": s.reward_risk,
                "Hold": s.holding_window,
                "Order Type": s.order_type,
                "6M Resist (₹)": s.resistance_6m,
                "Alerts": " | ".join(x for x in (s.earnings_warning, s.dividend_warning, s.resistance_warning) if x),
                "RSI (14)": s.rsi_14,
                "ADX (14)": s.adx_14,
                "Rel Vol": s.rel_volume,
                "ATR %": s.atr_pct,
                "20 EMA": s.ema_20,
                "50 SMA": s.sma_50,
                "200 SMA": s.sma_200,
                "RS 20D %": s.rs_20d_pct,
                "RS 60D %": s.rs_60d_pct,
                "From 52W High %": s.pct_from_52w_high,
                "Near 52W Preset": "Yes" if s.near_52w_preset else "No",
                "Weekly RSI": s.weekly_rsi_14,
                "Weekly Higher High": "Yes" if s.weekly_higher_high else "No",
                "Prev Day Volume": s.prev_day_volume,
                "Prev Week Volume": s.prev_week_volume,
                "Turnover (Cr)": s.turnover_cr,
                "When To Enter": s.when_to_enter,
                "When To Exit": s.when_to_exit,
                "Trailing Rule": s.trailing_stop_rule,
                "Sector": s.sector,
            }
            for s in stocks
        ]
    )


def _stocks_to_compact_df(stocks: List[ScreenedStock]) -> pd.DataFrame:
    """Compact mobile-friendly summary table."""
    if not stocks:
        return pd.DataFrame()
    return pd.DataFrame(
        [
            {
                "Rk": s.rank,
                "Symbol": s.symbol,
                "Signal": s.action_signal,
                "Close": s.close,
                "Score": s.overall_rank_score,
                "Setup": s.best_setup,
                "Qty": s.suggested_qty,
                "SL": s.stop_loss,
                "T1": s.target_1,
                "R:R": s.reward_risk,
            }
            for s in stocks
        ]
    )


def _render_trade_card(s: ScreenedStock, key_prefix: str, user_id: int, expanded: bool = False) -> None:
    """Render an actionable, copy-ready swing trade card for one stock."""
    badge = {
        "ENTER NOW": "🟢 ENTER NOW",
        "BUY ON DIP": "🟡 BUY ON DIP",
        "WAIT FOR BREAKOUT": "🟠 WAIT FOR BREAKOUT",
    }.get(s.action_signal, "⚪ WATCHLIST")

    header = f"#{s.rank} {s.symbol} • {badge} • {s.overall_rank_score}/100"
    with st.expander(header, expanded=expanded):
        st.caption(f"**{s.best_setup}** • {s.sector} • Weekly: **{s.weekly_trend}** • Hold: {s.holding_window}")
        if s.earnings_warning:
            st.warning(f"⚠️ Earnings Alert: {s.earnings_warning} — consider waiting until after results to avoid gap risk.")
        if s.dividend_warning:
            st.info(f"ℹ️ Corporate Action: {s.dividend_warning}")
        if s.resistance_warning:
            st.warning(f"⚠️ Overhead Resistance: {s.resistance_warning}")
        if not s.affordable:
            st.warning(f"⚠️ Share price (₹{s.entry_price:,.2f}) exceeds your Swing Capital. Increase capital or focus on affordable picks.")

        qty_display = f"{s.suggested_qty} sh" if s.affordable else "Over Budget"
        _render_kpi_grid(
            [
                ("Entry Zone", f"₹{s.entry_zone_low:,.2f}–{s.entry_zone_high:,.2f}", s.order_type, ""),
                ("Stop Loss (GTT)", f"₹{s.stop_loss:,.2f}", f"-{s.risk_pct:.2f}% | Max -₹{s.max_risk_inr:,.0f}", "neg"),
                ("Target 1 (Net)", f"₹{s.target_1:,.2f}", f"+{s.target_1_pct:.1f}% (Net +₹{s.net_profit_t1:,.0f})", "pos"),
                ("Target 2 (Net)", f"₹{s.target_2:,.2f}", f"+{s.target_2_pct:.1f}% (Net +₹{s.net_profit_t2:,.0f})", "pos"),
                ("Qty & Breakeven", qty_display, f"Cap ₹{s.capital_required:,.0f} | BE ₹{s.breakeven_price:,.2f}", ""),
            ]
        )

        st.markdown(f"**When to Enter:** {s.when_to_enter}")
        st.markdown(f"**When to Exit:** {s.when_to_exit}")
        st.markdown(f"**Trailing & Fees:** {s.trailing_stop_rule} Est. Groww fees: ₹{s.est_charges_t1:,.2f}. {s.invalidation_rule}")
        st.markdown(f"**Why This Setup:** {' • '.join(s.reasons)}")

        st.code(s.copy_card_text, language="text")
        b_col1, b_col2 = st.columns(2)
        with b_col1:
            if st.button("📝 Paper Trade", key=f"{key_prefix}_paper_{s.symbol}", width="stretch"):
                upsert_tracked_stock(
                    symbol=s.symbol,
                    name=s.name,
                    sector=s.sector,
                    status="Open",
                    trade_mode="Paper",
                    setup_type=s.best_setup,
                    entry_price=s.entry_price,
                    stop_loss=s.stop_loss,
                    target_price=s.target_1,
                    quantity=max(1, s.suggested_qty),
                    source="Paper",
                    notes=f"Paper {s.action_signal} | {s.when_to_enter}",
                    user_id=user_id,
                )
                st.success(f"Opened Paper Trade for {s.symbol}!")
        with b_col2:
            if st.button("📌 Live Watchlist", key=f"{key_prefix}_trk_{s.symbol}", width="stretch"):
                upsert_tracked_stock(
                    symbol=s.symbol,
                    name=s.name,
                    sector=s.sector,
                    status="Watching",
                    trade_mode="Live",
                    setup_type=s.best_setup,
                    entry_price=s.entry_price,
                    stop_loss=s.stop_loss,
                    target_price=s.target_1,
                    quantity=s.suggested_qty,
                    source="Screener",
                    notes=f"{s.action_signal} | {s.when_to_enter}",
                    user_id=user_id,
                )
                st.success(f"Added {s.symbol} to Live Watchlist!")


def _plot_stock_chart(symbol: str, df: pd.DataFrame, stop_loss: float = 0.0, target_1: float = 0.0) -> go.Figure:
    plot_df = df.tail(140).copy()
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.6, 0.18, 0.22],
        subplot_titles=(f"{symbol} (NSE Daily)", "Volume", "RSI (14) & MACD"),
    )

    fig.add_trace(
        go.Candlestick(
            x=plot_df.index,
            open=plot_df["Open"],
            high=plot_df["High"],
            low=plot_df["Low"],
            close=plot_df["Close"],
            name="Price",
        ),
        row=1,
        col=1,
    )
    for col_name, color, label in [
        ("EMA_20", "#f59e0b", "20 EMA"),
        ("SMA_50", "#3b82f6", "50 SMA"),
        ("SMA_200", "#a855f7", "200 SMA"),
    ]:
        if col_name in plot_df.columns:
            fig.add_trace(
                go.Scatter(x=plot_df.index, y=plot_df[col_name], mode="lines", name=label, line=dict(color=color, width=1.5)),
                row=1,
                col=1,
            )

    if "BB_Upper" in plot_df.columns and "BB_Lower" in plot_df.columns:
        fig.add_trace(
            go.Scatter(
                x=plot_df.index,
                y=plot_df["BB_Upper"],
                mode="lines",
                name="BB Upper",
                line=dict(color="rgba(148,163,184,0.45)", width=1, dash="dot"),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=plot_df.index,
                y=plot_df["BB_Lower"],
                mode="lines",
                name="BB Lower",
                line=dict(color="rgba(148,163,184,0.45)", width=1, dash="dot"),
                fill="tonexty",
                fillcolor="rgba(148,163,184,0.06)",
            ),
            row=1,
            col=1,
        )

    if stop_loss > 0:
        fig.add_hline(y=stop_loss, line_dash="dash", line_color="#ef4444", annotation_text=f"SL ₹{stop_loss:.2f}", row=1, col=1)
    if target_1 > 0:
        fig.add_hline(y=target_1, line_dash="dash", line_color="#10b981", annotation_text=f"T1 ₹{target_1:.2f}", row=1, col=1)

    vol_colors = [
        "#10b981" if c >= o else "#ef4444"
        for c, o in zip(plot_df["Close"], plot_df["Open"])
    ]
    fig.add_trace(go.Bar(x=plot_df.index, y=plot_df["Volume"], marker_color=vol_colors, name="Volume"), row=2, col=1)

    if "RSI_14" in plot_df.columns:
        fig.add_trace(
            go.Scatter(x=plot_df.index, y=plot_df["RSI_14"], mode="lines", name="RSI 14", line=dict(color="#38bdf8", width=1.8)),
            row=3,
            col=1,
        )
        fig.add_hline(y=70, line_dash="dot", line_color="#ef4444", row=3, col=1)
        fig.add_hline(y=30, line_dash="dot", line_color="#10b981", row=3, col=1)

    fig.update_layout(
        height=560,
        dragmode=False,
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
        margin=dict(l=8, r=8, t=34, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def _build_scan_universe(universe_choice: str, custom_raw: str, tracked_rows: List[dict], groww_holdings: List[GrowwHolding]) -> List[StockMeta]:
    sector_lookup = build_sector_lookup()
    stocks: List[StockMeta] = []
    seen = set()

    if universe_choice != "Tracked & Custom Only":
        for item in get_universe(universe_choice):
            if item.symbol not in seen:
                seen.add(item.symbol)
                stocks.append(item)

    extra_symbols: List[str] = []
    if custom_raw.strip():
        extra_symbols.extend([s.strip().upper() for s in custom_raw.split(",") if s.strip()])
    extra_symbols.extend([r["symbol"] for r in tracked_rows])
    extra_symbols.extend([h.symbol for h in groww_holdings])

    for sym in extra_symbols:
        clean = strip_exchange_suffix(sym)
        if clean and clean not in seen:
            seen.add(clean)
            stocks.append(
                StockMeta(
                    symbol=clean,
                    yf_ticker=to_yf_ticker(clean),
                    name=clean,
                    sector=sector_lookup.get(clean, "Other"),
                )
            )
    return stocks


def _perform_scan(universe_choice: str, custom_raw: str, user_id: int, force_refresh: bool = False) -> None:
    tracked_rows = list_tracked_stocks(user_id=user_id)
    groww_holdings: List[GrowwHolding] = st.session_state.get("groww_holdings", [])
    universe = _build_scan_universe(universe_choice, custom_raw, tracked_rows, groww_holdings)
    if not universe:
        st.warning("No tickers selected to scan. Choose an NSE index or add custom NSE symbols.")
        return

    progress_bar = st.progress(0.0, text="Starting NSE swing scan...")

    def _cb(pct: float, msg: str) -> None:
        progress_bar.progress(min(1.0, max(0.0, pct)), text=msg)

    results, indicator_frames, regime = run_screener(universe, progress_cb=_cb, force_refresh=force_refresh)
    progress_bar.empty()

    st.session_state["screened_stocks"] = results
    st.session_state["indicator_frames"] = indicator_frames
    st.session_state["market_regime"] = regime
    st.session_state["last_scan_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.session_state["scan_universe_count"] = len(universe)
    st.session_state["scan_result_count"] = len(results)
    result_symbols = {stock.symbol for stock in results}
    st.session_state["scan_missing_symbols"] = [item.symbol for item in universe if item.symbol not in result_symbols]


# --- SIDEBAR: USER + UNIVERSE + PERSONAL PROFILE ---
saved_profile = load_profile(user_id=CURRENT_USER_ID)

with st.sidebar:
    u_col1, u_col2 = st.columns([2, 1])
    u_col1.markdown(f"👤 **{auth_user['display_name']}**")
    if u_col2.button("Logout", width="stretch"):
        _clear_user_session()
        st.rerun()
    st.divider()
    st.title("⚙️ Settings")
    st.caption("Most people only need the money and risk settings below.")

    universe_choice = st.selectbox(
        "Which stocks should I scan?",
        ["Nifty 50", "Nifty 100", "Nifty 500", "All NSE Equity", "Tracked & Custom Only"],
        index=0,
        help=(
            "All NSE Equity scans regular EQ-series mainboard shares (usually 2,000+). "
            "It is much slower and includes illiquid small-cap stocks."
        ),
    )
    custom_tickers = st.text_input(
        "Add specific stocks (optional)",
        placeholder="e.g. HAL, BEL, SUZLON, IREDA",
    )

    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        scan_clicked = st.button("🔄 Refresh stocks", type="primary", width="stretch")
    with col_btn2:
        auto_refresh = st.checkbox("Auto-refresh", value=False, help="Re-check market data when older than 15 min on interaction")

    if st.session_state.get("last_scan_time"):
        st.caption(f"Last updated: {st.session_state['last_scan_time']}")
        if st.session_state.get("scan_universe_count"):
            st.caption(
                f"Universe: {st.session_state['scan_universe_count']:,} symbols | "
                f"Scored: {st.session_state.get('scan_result_count', 0):,}"
            )

    st.divider()
    st.subheader("Your money and risk")
    risk_tolerance = st.select_slider(
        "How much risk feels comfortable?",
        options=["Conservative", "Moderate", "Aggressive"],
        value=saved_profile.risk_tolerance,
    )
    holding_horizon = st.selectbox(
        "How long do you prefer to hold?",
        PREFERRED_HORIZONS,
        index=PREFERRED_HORIZONS.index(_profile_value(saved_profile, "holding_horizon")) if _profile_value(saved_profile, "holding_horizon") in PREFERRED_HORIZONS else 1,
    )
    max_holding_label = st.selectbox(
        "Maximum time you are willing to hold one stock",
        list(MAX_HOLDING_OPTIONS.keys()),
        index=list(MAX_HOLDING_OPTIONS.values()).index(_profile_value(saved_profile, "max_holding_days")) if _profile_value(saved_profile, "max_holding_days") in MAX_HOLDING_OPTIONS.values() else 2,
        help="If a stock realistically needs longer than this to reach Target 1, Swing Helper will mark it unsuitable for your profile.",
    )
    allow_holding_extension = st.checkbox(
        "Allow extension after review",
        value=bool(_profile_value(saved_profile, "allow_holding_extension")),
        help="Extension is never automatic. It requires a fresh review of trend, fundamentals, events, and remaining return.",
    )
    style_preference = st.selectbox(
        "What style suits you?",
        ["High Win-Rate", "Balanced", "Big Winners (Higher R:R)"],
        index=["High Win-Rate", "Balanced", "Big Winners (Higher R:R)"].index(saved_profile.style_preference),
    )
    capital_inr = st.number_input(
        "Money available for swing trades (₹)",
        min_value=100.0,
        step=1000.0,
        value=max(100.0, float(saved_profile.capital_inr)),
    )
    risk_per_trade_pct = st.slider("Maximum risk on one trade (%)", min_value=0.5, max_value=5.0, step=0.25, value=float(saved_profile.risk_per_trade_pct))
    max_atr_pct = st.slider("Avoid very jumpy stocks above (%)", min_value=1.5, max_value=8.0, step=0.5, value=float(saved_profile.max_atr_pct))
    max_position_pct = st.slider(
        "Maximum money in one stock (%)",
        min_value=5.0,
        max_value=100.0,
        step=5.0,
        value=float(saved_profile.max_position_pct),
        help="Caps quantity so one stock cannot use the entire Swing Capital.",
    )

    st.subheader("Annual goal")
    annual_target_pct = st.slider("Annual return target after charges/tax (%)", 6.0, 20.0, float(_profile_value(saved_profile, "annual_target_pct")), 0.5)
    inflation_pct = st.number_input("Inflation benchmark (%)", min_value=0.0, max_value=20.0, value=float(_profile_value(saved_profile, "inflation_pct")), step=0.01)
    fd_rate_pct = st.number_input("Bank FD benchmark (%)", min_value=0.0, max_value=20.0, value=float(_profile_value(saved_profile, "fd_rate_pct")), step=0.01)
    tax_rate_pct = st.number_input("Estimated tax on profit (%)", min_value=0.0, max_value=60.0, value=float(_profile_value(saved_profile, "tax_rate_pct")), step=1.0, help="Estimate only. Set this for your account/residency situation; it is not tax advice.")

    all_known_sectors = sorted({s.sector for s in get_universe("Nifty 100") if s.sector})
    valid_defaults = [sec for sec in saved_profile.preferred_sectors if sec in all_known_sectors]
    preferred_sectors = st.multiselect("Favourite sectors (optional)", options=all_known_sectors, default=valid_defaults)

    current_profile = _make_profile(
        risk_tolerance=risk_tolerance,
        holding_horizon=holding_horizon,
        style_preference=style_preference,
        capital_inr=capital_inr,
        risk_per_trade_pct=risk_per_trade_pct,
        max_atr_pct=max_atr_pct,
        max_position_pct=max_position_pct,
        max_holding_days=MAX_HOLDING_OPTIONS[max_holding_label],
        allow_holding_extension=allow_holding_extension,
        annual_target_pct=annual_target_pct,
        inflation_pct=inflation_pct,
        fd_rate_pct=fd_rate_pct,
        tax_rate_pct=tax_rate_pct,
        preferred_sectors=preferred_sectors,
    )
    if st.button("💾 Save settings", width="stretch"):
        save_profile(current_profile, user_id=CURRENT_USER_ID)
        st.success("Profile saved!")


# Trigger initial scan automatically on first load or manual refresh
should_auto_scan = False
if "screened_stocks" not in st.session_state:
    should_auto_scan = True
elif auto_refresh and st.session_state.get("market_regime"):
    age_sec = datetime.now().timestamp() - st.session_state["market_regime"].updated_at
    if age_sec > 900:
        should_auto_scan = True

DATA_SCHEMA_VERSION = "strategy-v3-research-v4-preview"
if st.session_state.get("data_schema_version") != DATA_SCHEMA_VERSION:
    should_auto_scan = True
    st.session_state["data_schema_version"] = DATA_SCHEMA_VERSION
if scan_clicked or should_auto_scan:
    _perform_scan(universe_choice, custom_tickers, user_id=CURRENT_USER_ID, force_refresh=scan_clicked)

stocks: List[ScreenedStock] = st.session_state.get("screened_stocks", [])
if stocks and any(not getattr(stock, "price_date", "") for stock in stocks):
    if not st.session_state.get("stale_schema_rescan_done"):
        st.session_state["stale_schema_rescan_done"] = True
        st.session_state.pop("screened_stocks", None)
        st.session_state.pop("indicator_frames", None)
        st.rerun()
    st.error("Old cached price data detected. Please reboot the app from Manage app → Reboot app, then refresh stocks.")
indicator_frames: Dict[str, pd.DataFrame] = st.session_state.get("indicator_frames", {})
regime = st.session_state.get("market_regime")

tracked_rows = list_tracked_stocks(user_id=CURRENT_USER_ID)
groww_holdings: List[GrowwHolding] = st.session_state.get("groww_holdings", [])
held_symbols = list({r["symbol"] for r in tracked_rows} | {h.symbol for h in groww_holdings})

recommendation = inspect_personal_interest(
    profile=current_profile,
    screened_stocks=stocks,
    held_symbols=held_symbols,
    regime=regime,
)
stocks = apply_personal_fit_scores(stocks, current_profile, recommendation, regime_label=regime.regime_label if regime else "")
attach_earnings_warnings(stocks, max_checks=8)
refresh_copy_cards(stocks, current_profile.capital_inr)
stocks_by_symbol: Dict[str, ScreenedStock] = {s.symbol: s for s in stocks}

# --- PHASE 2: PORTFOLIO RISK ---
portfolio_positions = []
tracked_live_symbols = set()
for row in tracked_rows:
    if row.get("status") == "Open" and row.get("trade_mode", "Live") == "Live" and int(row.get("quantity") or 0) > 0:
        symbol = row["symbol"]
        tracked_live_symbols.add(symbol)
        current = stocks_by_symbol[symbol].close if symbol in stocks_by_symbol else float(row.get("entry_price") or 0)
        portfolio_positions.append(PortfolioPosition(
            symbol=symbol,
            sector=row.get("sector") or (stocks_by_symbol[symbol].sector if symbol in stocks_by_symbol else "Other"),
            quantity=int(row.get("quantity") or 0),
            entry_price=float(row.get("entry_price") or 0),
            current_price=current,
            stop_loss=float(row.get("stop_loss") or 0),
            source="My Trades",
        ))
sector_lookup = build_sector_lookup()
for holding in groww_holdings:
    if holding.symbol in tracked_live_symbols or holding.quantity <= 0:
        continue
    current = stocks_by_symbol[holding.symbol].close if holding.symbol in stocks_by_symbol else holding.average_price
    tracked_stop = next((float(r.get("stop_loss") or 0) for r in tracked_rows if r.get("symbol") == holding.symbol), 0.0)
    portfolio_positions.append(PortfolioPosition(
        symbol=holding.symbol,
        sector=sector_lookup.get(holding.symbol, "Other"),
        quantity=int(holding.quantity),
        entry_price=float(holding.average_price or 0),
        current_price=float(current or 0),
        stop_loss=tracked_stop,
        source="Groww",
    ))
groww_margin = st.session_state.get("groww_margin")
portfolio_summary = summarize_portfolio(
    portfolio_positions,
    capital=current_profile.capital_inr,
    risk_per_trade_pct=current_profile.risk_per_trade_pct,
    cash_available=(groww_margin.cnc_balance_available if groww_margin and groww_margin.cnc_balance_available > 0 else None),
)

# --- PHASE 4: TRADE MANAGER + BENCHMARK ---
realised_pnl = sum(
    float(row.get("realized_pnl") or 0.0)
    for row in tracked_rows
    if row.get("status") == "Closed" and row.get("trade_mode", "Live") == "Live"
)
unrealised_net_pnl = 0.0
for position in portfolio_summary.positions:
    if position.entry_price > 0 and position.current_price > 0 and position.quantity > 0:
        unrealised_net_pnl += calculate_groww_delivery_charges(
            position.entry_price, position.current_price, position.quantity
        ).net_pnl
tracked_dates = [_parse_trade_date(row.get("created_at", "")) for row in tracked_rows if row.get("created_at")]
elapsed_days = (date.today() - min(tracked_dates)).days if tracked_dates else 0
benchmark = benchmark_summary(
    capital=current_profile.capital_inr,
    realised_pnl=realised_pnl,
    unrealised_net_pnl=unrealised_net_pnl,
    inflation_pct=_profile_value(current_profile, "inflation_pct"),
    fd_rate_pct=_profile_value(current_profile, "fd_rate_pct"),
    annual_target_pct=_profile_value(current_profile, "annual_target_pct"),
    tax_rate_pct=_profile_value(current_profile, "tax_rate_pct"),
    elapsed_days=elapsed_days,
)
trade_assessments: List[dict] = []
for row in tracked_rows:
    if row.get("status") != "Open" or int(row.get("quantity") or 0) <= 0:
        continue
    symbol = row["symbol"]
    live_stock = stocks_by_symbol.get(symbol)
    current_price = live_stock.close if live_stock else float(row.get("entry_price") or 0)
    expected_days = 21
    if live_stock:
        expected_days = _holding_plan_for_stock(
            live_stock, current_profile, regime.regime_label if regime else ""
        ).target_1_high_days
    assessment = assess_open_trade(
        entry_price=float(row.get("entry_price") or 0),
        current_price=current_price,
        stop_loss=float(row.get("stop_loss") or 0),
        target_price=float(row.get("target_price") or (live_stock.target_1 if live_stock else 0)),
        quantity=int(row.get("quantity") or 0),
        days_held=(date.today() - _parse_trade_date(row.get("created_at", ""))).days,
        max_holding_days=_profile_value(current_profile, "max_holding_days"),
        expected_target_days=expected_days,
        allow_extension=_profile_value(current_profile, "allow_holding_extension"),
        above_ema20=live_stock.above_ema20 if live_stock else False,
        above_sma50=live_stock.above_sma50 if live_stock else False,
        rsi_14=live_stock.rsi_14 if live_stock else 50.0,
        atr_14=live_stock.atr_14 if live_stock else 0.0,
        ema_20=live_stock.ema_20 if live_stock else 0.0,
    )
    trade_assessments.append({
        "symbol": symbol,
        "mode": row.get("trade_mode", "Live"),
        "current_price": current_price,
        "assessment": assessment,
    })

# --- SIMPLE MAIN NAVIGATION ---
st.title("📈 Swing Helper")
st.caption("Simple stock decisions: what looks good, what to avoid, and how much risk to take.")
# Apply navigation requested by buttons before the menu widget is created.
# Streamlit forbids changing a widget's session-state value after creation.
if "pending_page" in st.session_state:
    st.session_state["page"] = st.session_state.pop("pending_page")
if "page" not in st.session_state:
    st.session_state["page"] = "🏠 Today"
page = st.radio(
    "Menu",
    ["🏠 Today", "🔎 Find Stocks", "📊 Check a Stock", "💼 My Trades", "⚙️ More"],
    horizontal=True,
    label_visibility="collapsed",
    key="page",
)
st.divider()

if page == "🏠 Today":
    st.subheader("What should I do today?")
    if regime:
        market_icon = "🟢" if "Bullish" in regime.regime_label else "🟡" if "Neutral" in regime.regime_label else "🔴"
        st.info(f"{market_icon} **Market: {regime.regime_label}** — {regime.regime_advice}")
        c1, c2, c3 = st.columns(3)
        c1.metric("Nifty 50", f"{regime.nifty_close:,.0f}", f"{regime.nifty_ret_20d:+.1f}% in 20 days")
        c2.metric("Market fear (VIX)", f"{regime.india_vix:.1f}" if regime.india_vix is not None else "N/A")
        c3.metric("Suggested style", recommendation.recommended_strategy)
    search_col, button_col = st.columns([3, 1])
    with search_col:
        quick_symbol = st.text_input("Check any stock", placeholder="Type symbol, e.g. RELIANCE, TCS, HAL", key="quick_symbol")
    with button_col:
        st.write("")
        if st.button("Check →", type="primary", width="stretch", disabled=not quick_symbol.strip()):
            st.session_state["check_symbol"] = strip_exchange_suffix(quick_symbol)
            st.session_state["pending_page"] = "📊 Check a Stock"
            st.rerun()
    st.subheader("Your money safety")
    safety_icon = {"Safe": "🟢", "Be careful": "🟡", "Too risky": "🔴"}.get(portfolio_summary.safety_status, "⚪")
    st.markdown(f"### {safety_icon} {portfolio_summary.safety_status}")
    money1, money2, money3, money4 = st.columns(4)
    money1.metric("Money invested", f"₹{portfolio_summary.invested_value:,.0f}")
    money2.metric("Cash available", f"₹{portfolio_summary.cash_available:,.0f}")
    money3.metric("Total planned loss", f"₹{portfolio_summary.open_risk:,.0f}", f"Safe limit ₹{portfolio_summary.max_total_risk:,.0f}")
    money4.metric("Biggest sector", portfolio_summary.largest_sector or "None", f"{portfolio_summary.largest_sector_pct:.0f}% of swing money")
    if portfolio_summary.position_count == 0:
        st.caption("No live holdings found yet. Add trades in My Trades or connect Groww there, and this safety check will become personal.")
    for warning in portfolio_summary.warnings:
        st.warning(warning)
    _render_trade_assessments([item for item in trade_assessments if item["mode"] == "Live"])
    _render_benchmark(benchmark)
    st.subheader("Upcoming events")
    st.caption("Check results dates and major warnings for your holdings and today's top ideas.")
    if st.button("Check upcoming events", width="stretch"):
        symbols_to_check = []
        for position in portfolio_summary.positions:
            if position.symbol not in symbols_to_check:
                symbols_to_check.append(position.symbol)
        for stock in select_diversified_top([s for s in stocks if s.affordable] or stocks, limit=3, max_per_sector=2):
            if stock.symbol not in symbols_to_check:
                symbols_to_check.append(stock.symbol)
        event_results = {}
        with st.spinner("Checking results dates and news..."):
            for symbol in symbols_to_check[:8]:
                try:
                    event_results[symbol] = fetch_events(symbol)
                except Exception:
                    event_results[symbol] = None
        st.session_state["today_events"] = event_results
    today_events = st.session_state.get("today_events", {})
    for symbol, events in today_events.items():
        if events is None:
            st.warning(f"{symbol}: could not check events")
        elif events.warnings:
            st.warning(f"**{symbol}: {events.risk_status}** — " + " • ".join(events.warnings))
        else:
            next_text = f" Results: {events.next_earnings_date}." if events.next_earnings_date else ""
            st.success(f"{symbol}: no major event found.{next_text}")
    with st.expander("🔬 Research / v4 preview — market breadth & sector strength (does not change Strategy v3)", expanded=False):
        if stocks:
            _research = annotate_research_context(stocks)
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Breadth score", f"{_research['breadth_score']:.0f}/100")
            r2.metric("Above 50-day avg", f"{_research['pct_above_sma50']:.0f}%")
            r3.metric("Above 200-day avg", f"{_research['pct_above_sma200']:.0f}%")
            r4.metric("Positive 20 days", f"{_research['pct_positive_20d']:.0f}%")
            _leaders = ", ".join(f"{x['sector']} ({x['percentile']:.0f}th %ile)" for x in _research["sector_leaders"][:3])
            st.caption(f"Leading sectors by relative strength: {_leaders}. Research context only — Strategy v3 ENTER NOW and paper-trading rules are unchanged. Verify results, exchange announcements, ASM/bulk deals and delivery data before any real order; those feeds are not yet integrated.")
        else:
            st.caption("Refresh stocks to see research breadth and sector strength.")
    with st.expander("🔬 Research / v5 Early Watch — building base, near breakout, extended (does not change ENTER NOW)", expanded=False):
        if stocks:
            annotate_research_context(stocks)
            _early = annotate_early_entry(stocks, indicator_frames)
            _counts = _early["stage_counts"]
            e1, e2, e3 = st.columns(3)
            e1.metric("Building base", _counts.get("Building base", 0))
            e2.metric("Near breakout", _counts.get("Near breakout", 0))
            e3.metric("Extended — do not chase", _counts.get("Extended — do not chase", 0))
            _watch = sorted([s for s in stocks if getattr(s, "research_v5_stage", "")],
                            key=lambda s: getattr(s, "research_v5_score", 0), reverse=True)[:8]
            for s in _watch:
                st.write(f"**{s.symbol} — {s.research_v5_stage}** · early score {s.research_v5_score:.0f}/100 · "
                         f"{s.pct_from_52w_high:.1f}% from 52-week high · {s.research_v5_extension_ema20_pct:+.1f}% vs 20 EMA · "
                         f"base range {s.research_v5_base_range20_pct:.1f}% · pivot ₹{s.research_v5_pivot:,.0f}")
            st.caption("Research watch stage only: it does not change Strategy v3/v4 ENTER NOW or paper trading. "
                       "Building base means prepare and watch; Near breakout means trigger is close; Extended means do not chase. "
                       "Past-data v5 entry variants did not beat v4, so this is watch-only and no v5 paper test is running.")
        else:
            st.caption("Refresh stocks to see the v5 Early Watch stages.")
    st.subheader("Top 3 ideas for you")
    st.caption("Strategy v3 keeps only the top 2 ready entries to avoid overtrading. These are starting points, not orders. Open a stock to see the full decision and risks.")
    today_pool = [s for s in stocks if s.affordable] or stocks
    today_top = select_diversified_top(today_pool, limit=3, max_per_sector=2) if today_pool else []
    if not today_top:
        st.warning("No stocks loaded yet. Open Settings (top-left ☰) and tap Refresh stocks.")
    for stock in today_top:
        action_plain = {
            "ENTER NOW": "🟢 Looks ready",
            "BUY ON DIP": "🟡 Wait for a dip",
            "WAIT FOR BREAKOUT": "🟡 Wait for breakout",
        }.get(stock.action_signal, "⚪ Watch only")
        st.markdown(
            f"<div class='simple-card'><h3>{stock.symbol} — {action_plain}</h3>"
            f"<b>Buy area:</b> ₹{stock.entry_zone_low:,.0f}–₹{stock.entry_zone_high:,.0f} &nbsp; "
            f"<b>Stop loss:</b> ₹{stock.stop_loss:,.0f} &nbsp; <b>Target:</b> ₹{stock.target_1:,.0f}<br>"
            f"<b>Suggested quantity:</b> {stock.suggested_qty} shares &nbsp; <b>Maximum planned loss:</b> ₹{stock.max_risk_inr:,.0f}<br>"
            f"<b>Why:</b> {' • '.join(stock.reasons[:2])}</div>",
            unsafe_allow_html=True,
        )
        if st.button(f"Check {stock.symbol} in detail", key=f"today_check_{stock.symbol}", width="stretch"):
            st.session_state["check_symbol"] = stock.symbol
            st.session_state["pending_page"] = "📊 Check a Stock"
            st.rerun()
    if stocks:
        latest_price_date = max(getattr(stock, "price_date", "") for stock in stocks)
        official_count = sum(getattr(stock, "data_source", "").startswith("NSE bhavcopy") for stock in stocks)
        current_count = sum(getattr(stock, "price_date", "") == latest_price_date for stock in stocks)
        st.caption(f"Price data: {latest_price_date} • {official_count}/{len(stocks)} aligned to official NSE bhavcopy • {current_count}/{len(stocks)} on latest date")
        missing_symbols = st.session_state.get("scan_missing_symbols", [])
        universe_count = st.session_state.get("scan_universe_count", len(stocks))
        if missing_symbols:
            preview = ", ".join(missing_symbols[:12])
            more = f" and {len(missing_symbols) - 12} more" if len(missing_symbols) > 12 else ""
            st.warning(f"Data missing for {len(missing_symbols)} of {universe_count} scanned stocks: {preview}{more}. They were excluded, not scored as zero.")
    st.caption("Settings are in the top-left ☰ menu. You normally do not need to change them every day.")


def _fmt_metric(value, suffix="", decimals=1):
    return "N/A" if value is None else f"{value:,.{decimals}f}{suffix}"


def _render_decision_card(stock: ScreenedStock, regime_label: str = "") -> None:
    """Render the Phase 1 fundamental + technical decision card on demand."""
    st.markdown("### Simple decision")
    cache = st.session_state.setdefault("decision_fundamentals", {})
    if stock.symbol not in cache:
        with st.spinner(f"Checking {stock.symbol}: company quality, growth, debt, price, and risks..."):
            try:
                cache[stock.symbol] = fetch_fundamentals(stock.symbol)
            except Exception as exc:
                st.error(f"Could not check company fundamentals for {stock.symbol}: {exc}")
                return
    fundamental = cache[stock.symbol]

    event_cache = st.session_state.setdefault("decision_events", {})
    if stock.symbol not in event_cache:
        with st.spinner(f"Checking results date, corporate actions, and news for {stock.symbol}..."):
            try:
                event_cache[stock.symbol] = fetch_events(stock.symbol)
            except Exception:
                event_cache[stock.symbol] = None
    events = event_cache.get(stock.symbol)
    event_warning = stock.earnings_warning
    if events and events.days_to_earnings is not None and 0 <= events.days_to_earnings <= 7:
        event_warning = f"Results in {events.days_to_earnings} days ({events.next_earnings_date})"
    technical_score = stock.overall_rank_score or stock.best_setup_score
    card = build_decision_card(
        fundamental,
        technical_score=technical_score,
        action_signal=stock.action_signal,
        avg_turnover_cr=stock.turnover_cr,
        earnings_warning=event_warning,
        market_regime=regime_label,
    )
    action_icon = {
        "BUY CANDIDATE": "🟢",
        "WATCH": "🟡",
        "WAIT": "🟠",
        "AVOID": "🔴",
    }.get(card.action, "⚪")
    plain_action = {
        "BUY CANDIDATE": "Good to consider",
        "WATCH": "Watch for now",
        "WAIT": "Wait",
        "AVOID": "Avoid for now",
    }.get(card.action, card.action)
    st.markdown(f"## {action_icon} {plain_action}")
    st.caption(f"Overall score {card.decision_score}/100 • Data confidence {card.confidence_pct}% • This is decision support, not a guaranteed recommendation.")
    score_rows = [
        ("Price trend", card.technical_score),
        ("Company strength", card.fundamental_score),
        ("Company quality", fundamental.quality_score),
        ("Growth", fundamental.growth_score),
        ("Debt safety", fundamental.safety_score),
        ("Price value", fundamental.valuation_score),
        ("Easy to buy/sell", card.liquidity_score),
    ]
    for label, score in score_rows:
        if label == "Debt safety" and not score:
            st.write(f"**{label}:** Not scored for banks/financial companies yet")
        else:
            st.write(f"**{label}: {score:.0f}/100**")
            st.progress(max(0.0, min(1.0, score / 100.0)))
    st.markdown("#### If you decide to trade")
    plan1, plan2, plan3, plan4 = st.columns(4)
    plan1.metric("Buy area", f"₹{stock.entry_zone_low:,.0f}–₹{stock.entry_zone_high:,.0f}")
    plan2.metric("Stop loss", f"₹{stock.stop_loss:,.0f}")
    plan3.metric("First target", f"₹{stock.target_1:,.0f}")
    plan4.metric("Quantity", f"{stock.suggested_qty} shares")
    st.caption(f"Maximum planned loss: ₹{stock.max_risk_inr:,.0f}. Do not chase above the buy area.")
    correlation = average_correlation(stock.symbol, portfolio_summary.positions, indicator_frames)
    portfolio_fit = assess_candidate(
        portfolio_summary,
        symbol=stock.symbol,
        sector=stock.sector,
        entry_price=max(stock.entry_price, stock.entry_zone_high),
        stop_loss=stock.stop_loss,
        normal_quantity=stock.suggested_qty,
        max_position_pct=current_profile.max_position_pct,
        correlation=correlation,
    )
    st.markdown("#### Does it fit your portfolio?")
    fit_icon = {"Fits your portfolio": "🟢", "Buy fewer shares": "🟡", "Skip for now": "🔴"}.get(portfolio_fit.status, "⚪")
    st.markdown(f"**{fit_icon} {portfolio_fit.status}** — safer quantity: **{portfolio_fit.safer_quantity} shares** (normal: {portfolio_fit.normal_quantity})")
    for reason in portfolio_fit.reasons:
        st.markdown(f"- {reason}")
    if portfolio_summary.position_count == 0:
        st.caption("No live holdings found yet, so this uses only your money and risk settings. Add holdings in My Trades or connect Groww for a personal check.")
    st.markdown("#### Upcoming events and news")
    if events is None:
        st.warning("Could not check events/news right now. Verify results and announcements before buying.")
    else:
        event_icon = {"Wait for results": "🔴", "Be careful": "🟡", "No major event found": "🟢"}.get(events.risk_status, "⚪")
        st.markdown(f"**{event_icon} {events.risk_status}**")
        if events.next_earnings_date:
            st.write(f"Next results: **{events.next_earnings_date}** ({events.days_to_earnings} days)")
        else:
            st.write("Next results date: **Not available**")
        if events.ex_dividend_date and events.days_to_ex_dividend is not None and events.days_to_ex_dividend >= 0:
            st.write(f"Ex-dividend date: **{events.ex_dividend_date}** ({events.days_to_ex_dividend} days)")
        for warning in events.warnings:
            st.warning(warning)
        if events.recent_actions:
            with st.expander("Recent dividend / split actions"):
                for action in events.recent_actions:
                    st.write(f"- {action}")
        if events.news:
            st.markdown("**Latest headlines**")
            for item in events.news:
                tone_icon = {"Positive": "🟢", "Negative": "🔴", "Neutral": "⚪"}.get(item.tone, "⚪")
                title = f"[{item.title}]({item.url})" if item.url else item.title
                st.markdown(f"- {tone_icon} {title}" + (f" — {item.publisher}" if item.publisher else ""))
            st.caption("Headline tone is a simple keyword check, not a full news analysis. Read important headlines before deciding.")
        if st.button("Refresh events and news", key=f"events_refresh_{stock.symbol}"):
            event_cache.pop(stock.symbol, None)
            st.rerun()
    if card.vetoes:
        st.error("**Serious risks:** " + " • ".join(card.vetoes))
    if card.reasons:
        st.markdown("**Why this decision:**")
        for reason in card.reasons:
            st.markdown(f"- {reason}")
    if st.button("Refresh company data", key=f"decision_refresh_{stock.symbol}"):
        cache.pop(stock.symbol, None)
        st.rerun()

    with st.expander("See detailed company numbers"):
        rows = [
            ("Market cap", _fmt_metric(fundamental.market_cap_cr, " Cr", 0)),
            ("PE / Forward PE", f"{_fmt_metric(fundamental.pe)} / {_fmt_metric(fundamental.forward_pe)}"),
            ("PEG", _fmt_metric(fundamental.peg, "", 2)),
            ("Price/Book", _fmt_metric(fundamental.price_to_book, "", 2)),
            ("EV/EBITDA", _fmt_metric(fundamental.ev_ebitda)),
            ("ROE / ROCE", f"{_fmt_metric(fundamental.roe_pct, '%')} / {_fmt_metric(fundamental.roce_pct, '%')}"),
            ("Operating / Net margin", f"{_fmt_metric(fundamental.operating_margin_pct, '%')} / {_fmt_metric(fundamental.net_margin_pct, '%')}"),
            ("Revenue growth / CAGR", f"{_fmt_metric(fundamental.revenue_growth_pct, '%')} / {_fmt_metric(fundamental.revenue_cagr_pct, '%')}"),
            ("Earnings growth / Profit CAGR", f"{_fmt_metric(fundamental.earnings_growth_pct, '%')} / {_fmt_metric(fundamental.profit_cagr_pct, '%')}"),
            ("Debt/Equity", _fmt_metric(fundamental.debt_to_equity, "", 2)),
            ("Current ratio", _fmt_metric(fundamental.current_ratio, "", 2)),
            ("Interest coverage", _fmt_metric(fundamental.interest_coverage, "x", 2)),
            ("Net debt/EBITDA", _fmt_metric(fundamental.net_debt_ebitda, "x", 2)),
            ("OCF / Net income", _fmt_metric(fundamental.ocf_to_net_income, "x", 2)),
            ("Free cash flow", _fmt_metric(fundamental.free_cash_flow_cr, " Cr", 0)),
            ("Insider/promoter holding", _fmt_metric(fundamental.promoter_holding_pct, "%")),
            ("Dividend yield", _fmt_metric(fundamental.dividend_yield_pct, "%", 2)),
        ]
        st.dataframe(pd.DataFrame(rows, columns=["Metric", "Value"]), width="stretch", hide_index=True)
        st.caption(
            f"Source: {fundamental.source} • Fetched: {fundamental.fetched_at or 'cached'} • "
            "Decision support only; verify results, announcements, and corporate actions before trading."
        )

# =====================================================================
# TAB 1: PERSONAL FIT & STRATEGY ADVISOR
# =====================================================================
if page == "⚙️ More":
    left_col, right_col = st.columns([1.2, 1.0])
    with left_col:
        st.subheader(f"Recommended Strategy: {recommendation.recommended_strategy}")
        st.markdown(recommendation.summary)

        st.markdown("**Why this suits you (Profile + Tracked/Groww Inspection):**")
        for ins in recommendation.portfolio_insights:
            st.markdown(f"- {ins}")

        st.markdown("**Your Personal Swing Risk Rules:**")
        for rule in recommendation.suggested_rules:
            st.markdown(f"- {rule}")

    with right_col:
        st.subheader("Strategy Affinity Breakdown")
        aff_df = pd.DataFrame(
            {
                "Strategy": list(recommendation.strategy_affinities.keys()),
                "Match %": list(recommendation.strategy_affinities.values()),
            }
        )
        fig_aff = go.Figure(
            go.Bar(
                x=aff_df["Match %"],
                y=aff_df["Strategy"],
                orientation="h",
                text=[f"{v:.1f}%" for v in aff_df["Match %"]],
                textposition="auto",
                marker_color=["#10b981" if s == recommendation.recommended_strategy else "#3b82f6" for s in aff_df["Strategy"]],
            )
        )
        fig_aff.update_layout(height=230, dragmode=False, template="plotly_dark", margin=dict(l=8, r=8, t=10, b=10), xaxis=dict(range=[0, 100]))
        st.plotly_chart(fig_aff, width="stretch", config={"displayModeBar": False, "scrollZoom": False})

    st.divider()
    st.subheader("More ideas and advanced analysis")
    st.caption(
        "Every metric, entry trigger, GTT stop-loss, partial/final exit target, and position size is calculated automatically. "
        "Use the copy button on any trade sheet below to copy straight into Groww or your notes."
    )
    opt_c1, opt_c2 = st.columns(2)
    with opt_c1:
        only_affordable_top = st.checkbox(
            f"Only show stocks affordable within my ₹{current_profile.capital_inr:,.0f} Swing Capital",
            value=True,
            key="tab1_only_affordable",
        )
    with opt_c2:
        diversify_sectors = st.checkbox(
            "Diversify Top 5 by sector (max 2 per sector)",
            value=True,
            key="tab1_diversify_sectors",
        )
    top_pool = [s for s in stocks if (not only_affordable_top or s.affordable)]
    top_ranked = select_diversified_top(top_pool, limit=5, max_per_sector=2) if diversify_sectors else top_pool[:5]
    if top_ranked:
        for idx, top_stock in enumerate(top_ranked):
            _render_trade_card(top_stock, key_prefix=f"tab1_card_{idx}", user_id=CURRENT_USER_ID, expanded=(idx < 2))

        st.subheader("Top 15 Ranked Summary Table")
        full_cols_tab1 = st.toggle("Show all 35 technical columns", value=False, key="tab1_full_tbl")
        st.dataframe(
            _stocks_to_df(top_pool[:15]) if full_cols_tab1 else _stocks_to_compact_df(top_pool[:15]),
            width="stretch",
            hide_index=True,
        )
    elif stocks:
        st.warning(
            f"No scanned stocks cost ₹{current_profile.capital_inr:,.0f} or less per share. "
            "Uncheck the affordability filter above or increase Swing Capital."
        )
    else:
        st.warning("No stocks loaded yet. Click 'Scan Now' in the sidebar.")

    with st.expander("🧪 Exact-pick portfolio backtest — Strategy v3 (5 years, Nifty 100)", expanded=False):
        st.caption("Strategy v3: confirmation candle, stronger RS/volume/liquidity gates, only top entries; exit variants were tested and the proven 2R partial/breakeven/trailing exit was kept. Tests the app's actual top ENTER NOW picks with next-day entry inside the entry zone, cash/position/sector/total-risk limits, gap-through-stop exits, slippage, Groww charges, and estimated tax. Point-in-time fundamentals/events are excluded to avoid look-ahead bias. This can take a few minutes.")
        if st.button("Run exact-pick portfolio backtest", key="run_exact_portfolio_backtest"):
            with st.spinner("Downloading 5 years of data and simulating daily portfolio decisions..."):
                import yfinance as yf
                from src.screener import _extract_ticker_df
                bt_universe = get_universe("Nifty 100")
                bt_raw, _ = download_ohlcv_batch([m.symbol for m in bt_universe], period="5y")
                bt_bench = _extract_ticker_df(yf.download("^NSEI", period="5y", interval="1d", progress=False, auto_adjust=True), "^NSEI")
                bt_result = run_portfolio_backtest(bt_universe, bt_raw, bt_bench, current_profile, PortfolioBacktestConfig(initial_capital=current_profile.capital_inr, tax_rate_pct=_profile_value(current_profile, "tax_rate_pct")))
                st.session_state["exact_portfolio_backtest"] = bt_result
        bt_result = st.session_state.get("exact_portfolio_backtest")
        if bt_result:
            bt_summary = summarize_trades(bt_result.trades)
            st.write(f"**Period:** {bt_result.start_date} to {bt_result.end_date} • **Final equity after estimated tax:** ₹{bt_result.final_equity:,.0f} • **Return:** {bt_result.total_return_pct:+.2f}% • **CAGR:** {bt_result.cagr_pct:+.2f}% • **Max drawdown:** {bt_result.max_drawdown_pct:.2f}%")
            st.write(f"**Trades:** {bt_summary['trades']} • **Win rate:** {bt_summary['win_rate_pct']}% • **Average R:** {bt_summary['avg_r']:+.3f}R • **Profit factor:** {bt_summary['profit_factor']}")
            st.caption(f"Skipped orders: {bt_result.skipped_orders}")
            st.dataframe(pd.DataFrame([t.__dict__ for t in bt_result.trades]), width="stretch", hide_index=True)

    if indicator_frames:
        with st.expander("📈 Simplified strategy-rule backtest (not exact app picks)", expanded=False):
            # Keep the broad-universe backtest responsive; the full scan results
            # remain available in the screener table.
            backtest_frames = {
                s.yf_ticker: indicator_frames[s.yf_ticker]
                for s in stocks[:300]
                if s.yf_ticker in indicator_frames
            }
            bt_summaries = backtest_universe(backtest_frames)
            bt_df = pd.DataFrame(
                [
                    {
                        "Strategy": b.strategy,
                        "Trades (1Y)": b.trades,
                        "Wins": b.wins,
                        "Losses": b.losses,
                        "Win Rate %": b.win_rate_pct,
                        "Avg R / Trade": b.avg_r,
                        "Total R": b.total_r,
                        "Profit Factor": b.profit_factor,
                        "Max Drawdown (R)": b.max_drawdown_r,
                    }
                    for b in bt_summaries
                ]
            )
            st.dataframe(bt_df, width="stretch", hide_index=True)
            st.caption("Walk-forward 1-year simulation on up to the top 300 ranked stocks: 50% partial exit at 2.0R, breakeven SL + 20 EMA trail on rest, 0.35% round-trip cost/slippage drag.")


# =====================================================================
# TAB 2: SWING SCREENER
# =====================================================================
elif page == "🔎 Find Stocks":
    st.subheader("Find stocks")
    st.caption("Start with the short list. Open Advanced filters only if you want to narrow it further.")
    f1, f2, f3 = st.columns(3)
    with f1:
        setup_filter = st.selectbox("Strategy Filter", ["All", "Trend Pullback", "Momentum Breakout", "Mean Reversion"])
    with f2:
        action_filter = st.selectbox("Entry Timing", ["All", "ENTER NOW", "BUY ON DIP", "WAIT FOR BREAKOUT", "WATCHLIST"])
    with f3:
        search_q = st.text_input("Search Symbol / Name", placeholder="RELIANCE, IT...")

    f4, f5, f6 = st.columns(3)
    with f4:
        min_fit = st.slider("Min Personal Fit", 0, 95, 45)
    with f5:
        min_setup_score = st.slider("Min Setup Score", 0, 95, 40)
    with f6:
        min_turnover = st.number_input("Min Turnover (₹ Cr)", min_value=0.0, value=5.0, step=5.0)

    preset_c1, preset_c2 = st.columns(2)
    with preset_c1:
        near_52w_preset_only = st.checkbox(
            "Near 52W High preset (Chartink-style)",
            value=False,
            help=(
                "Within the selected distance of the 250-day high, close > ₹20 and 20 EMA, "
                "weekly RSI < 85, weekly higher high, previous-day volume > 70,000 and "
                "previous-week volume > 200,000."
            ),
        )
    with preset_c2:
        max_distance_52w = st.slider(
            "Max distance below 250D high (%)",
            min_value=0.0,
            max_value=25.0,
            step=1.0,
            value=25.0,
            disabled=not near_52w_preset_only,
        )

    available_sectors = sorted({s.sector for s in stocks if s.sector})
    f_sec1, f_sec2 = st.columns([3, 1])
    with f_sec1:
        sector_filter = st.multiselect("Filter Sectors", options=available_sectors, default=[])
    with f_sec2:
        only_affordable_tab2 = st.checkbox("Affordable Only (≤ Capital)", value=False, key="tab2_only_affordable")

    filtered = [
        s
        for s in stocks
        if (setup_filter == "All" or s.best_setup == setup_filter)
        and (action_filter == "All" or s.action_signal == action_filter)
        and (not only_affordable_tab2 or s.affordable)
        and s.personal_fit_score >= min_fit
        and s.best_setup_score >= min_setup_score
        and s.turnover_cr >= min_turnover
        and (not sector_filter or s.sector in sector_filter)
        and (not search_q.strip() or search_q.strip().upper() in s.symbol or search_q.strip().upper() in s.name.upper())
        and (not near_52w_preset_only or (s.near_52w_preset and s.pct_from_250d_high >= -max_distance_52w))
    ]

    sort_by = st.radio(
        "Sort By",
        ["Overall Rank", "Personal Fit", "Best Setup Score", "Trend Pullback", "Momentum Breakout", "Mean Reversion", "RS 60D %", "Closest to 52W High"],
        horizontal=True,
    )
    sort_key_map = {
        "Overall Rank": lambda s: s.overall_rank_score,
        "Personal Fit": lambda s: s.personal_fit_score,
        "Best Setup Score": lambda s: s.best_setup_score,
        "Trend Pullback": lambda s: s.trend_pullback_score,
        "Momentum Breakout": lambda s: s.momentum_breakout_score,
        "Mean Reversion": lambda s: s.mean_reversion_score,
        "RS 60D %": lambda s: s.rs_60d_pct,
        "Closest to 52W High": lambda s: s.pct_from_250d_high,
    }
    filtered.sort(key=sort_key_map[sort_by], reverse=True)

    st.caption(f"Showing **{len(filtered)}** of {len(stocks)} scanned NSE stocks.")
    full_cols_tab2 = st.toggle("Show all 35 technical columns", value=False, key="tab2_full_tbl")
    df_filtered = _stocks_to_df(filtered)
    df_display = df_filtered if full_cols_tab2 else _stocks_to_compact_df(filtered)
    st.dataframe(df_display, width="stretch", hide_index=True, height=440)

    if not df_filtered.empty:
        sym_add = st.selectbox("Inspect / Copy / Track Stock", options=[s.symbol for s in filtered], key="tab2_sym_add")
        c_exp, c_trk2 = st.columns(2)
        with c_exp:
            csv_bytes = df_filtered.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Export Full Screener CSV",
                data=csv_bytes,
                file_name=f"nse_swing_screener_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv",
                width="stretch",
            )
        with c_trk2:
            if st.button("➕ Track Selected Stock", key="tab2_track_btn", width="stretch"):
                chosen = stocks_by_symbol[sym_add]
                upsert_tracked_stock(
                    symbol=chosen.symbol,
                    name=chosen.name,
                    sector=chosen.sector,
                    status="Watching",
                    setup_type=chosen.best_setup,
                    entry_price=chosen.entry_price,
                    stop_loss=chosen.stop_loss,
                    target_price=chosen.target_1,
                    quantity=chosen.suggested_qty,
                    source="Screener",
                    notes=f"{chosen.action_signal} | {chosen.when_to_enter}",
                    user_id=CURRENT_USER_ID,
                )
                st.success(f"Added {chosen.symbol} to My Tracker!")
        _render_trade_card(stocks_by_symbol[sym_add], key_prefix="tab2_selected", user_id=CURRENT_USER_ID, expanded=True)


# =====================================================================
# TAB 3: CHART & TRADE PLAN
# =====================================================================
elif page == "📊 Check a Stock":
    st.subheader("Check a stock")
    st.caption("First see the simple decision. Chart and detailed numbers are below it.")
    col_sel, col_custom = st.columns([2, 1])
    scanned_symbols = [s.symbol for s in sorted(stocks, key=lambda x: x.personal_fit_score, reverse=True)]
    holding_symbols = [position.symbol for position in portfolio_summary.positions]
    if "all_nse_symbols" not in st.session_state:
        try:
            st.session_state["all_nse_symbols"] = [meta.symbol for meta in get_universe(ALL_NSE_EQUITY)]
        except Exception:
            st.session_state["all_nse_symbols"] = []
    with col_sel:
        default_symbol = st.session_state.get("check_symbol", "")
        options = []
        for symbol in holding_symbols + scanned_symbols + st.session_state["all_nse_symbols"]:
            if symbol and symbol not in options:
                options.append(symbol)
        options = options or ["RELIANCE"]
        if default_symbol and default_symbol not in options:
            options = [default_symbol] + options
        selected_sym = st.selectbox(
            "Search any NSE stock",
            options=options,
            index=options.index(default_symbol) if default_symbol in options else 0,
            help="Your holdings appear first. You can search all NSE Equity symbols, even if the selected scan universe is smaller.",
        )
    with col_custom:
        on_fly_sym = st.text_input("Or type another NSE symbol", placeholder="e.g. ZOMATO, SUZLON")

    active_sym = strip_exchange_suffix(on_fly_sym) if on_fly_sym.strip() else selected_sym
    active_stock = stocks_by_symbol.get(active_sym)
    active_df = indicator_frames.get(active_sym)

    if active_df is None and active_sym:
        with st.spinner(f"Fetching {active_sym}.NS from Yahoo Finance..."):
            raw_frames, bench_close = download_ohlcv_batch([active_sym], period="2y")
            yf_t = to_yf_ticker(active_sym)
            if yf_t in raw_frames:
                meta = StockMeta(symbol=active_sym, yf_ticker=yf_t, name=active_sym, sector=build_sector_lookup().get(active_sym, "Other"))
                ev = evaluate_stock(meta, raw_frames[yf_t], bench_close=bench_close)
                if ev:
                    active_stock, active_df = ev
                    active_stock = apply_personal_fit_scores([active_stock], current_profile, recommendation, regime_label=regime.regime_label if regime else "")[0]

    if active_stock and active_df is not None:
        chg_tone = "pos" if active_stock.change_1d_pct >= 0 else "neg"
        rs_tone = "pos" if active_stock.rs_60d_pct >= 0 else "neg"
        _render_kpi_grid(
            [
                ("Close", f"₹{active_stock.close:,.2f}", f"{active_stock.change_1d_pct:+.2f}% • {getattr(active_stock, "price_date", "date unavailable")} • {getattr(active_stock, "data_source", "Yahoo Finance")}", chg_tone),
                ("Suitability for you", f"{active_stock.personal_fit_score}/100", f"Rank #{active_stock.rank}", ""),
                ("Current pattern", active_stock.best_setup, f"Score {active_stock.best_setup_score}", ""),
                ("Weekly trend", active_stock.weekly_trend, f"RSI {active_stock.rsi_14}", ""),
                ("Daily movement", f"{active_stock.atr_pct}%", "Typical volatility", ""),
                ("Strength vs Nifty", f"{active_stock.rs_60d_pct:+.1f}%", "Last 60 days", rs_tone),
            ]
        )

        _render_decision_card(active_stock, regime.regime_label if regime else "")

        holding_plan = _holding_plan_for_stock(active_stock, current_profile, regime.regime_label if regime else "")
        st.markdown("### Holding-period plan")
        fit_icon = "🟢" if holding_plan.fits_profile else "🔴"
        st.markdown(f"**{fit_icon} {holding_plan.fit_text}**")
        h1, h2, h3, h4 = st.columns(4)
        h1.metric("Entry zone", f"₹{active_stock.entry_zone_low:,.0f}–₹{active_stock.entry_zone_high:,.0f}")
        h2.metric("Stop loss", f"₹{active_stock.stop_loss:,.0f}")
        h3.metric("Target 1", f"₹{active_stock.target_1:,.0f}", f"Estimated {holding_plan.target_1_text}")
        h4.metric("Target 2", f"₹{active_stock.target_2:,.0f}", f"Estimated {holding_plan.target_2_text}")
        invested_for_plan = max(active_stock.entry_price, active_stock.entry_zone_high) * active_stock.suggested_qty
        annualised_t1 = annualised_return_pct(
            active_stock.net_profit_t1,
            invested_for_plan,
            max(1, (holding_plan.target_1_low_days + holding_plan.target_1_high_days) // 2),
        )
        st.write(
            f"**Quantity:** {active_stock.suggested_qty} shares • **Maximum planned loss:** ₹{active_stock.max_risk_inr:,.0f} • "
            f"**Net profit at Target 1:** ₹{active_stock.net_profit_t1:,.0f} • "
            f"**Annualised estimate:** {annualised_t1:+.1f}% if Target 1 is reached in the estimated period"
            if annualised_t1 is not None else
            f"**Quantity:** {active_stock.suggested_qty} shares • **Maximum planned loss:** ₹{active_stock.max_risk_inr:,.0f}"
        )
        review_dates = checkpoint_dates(date.today(), holding_plan.checkpoint_days)
        st.write("**Review checkpoints:** " + ", ".join(
            f"day {day} ({review_date.isoformat()})"
            for day, review_date in zip(holding_plan.checkpoint_days, review_dates)
        ))
        st.write(f"**Time stop:** review/reduce/exit by day {holding_plan.time_stop_days} if Target 1 progress is not satisfactory.")
        st.write(f"**If target is not achieved:** {holding_plan.action_if_not_achieved}")
        st.caption(f"Holding-period confidence: {holding_plan.confidence}. " + " ".join(holding_plan.reasons))

        st.plotly_chart(
            _plot_stock_chart(active_sym, active_df, stop_loss=active_stock.stop_loss, target_1=active_stock.target_1),
            width="stretch",
            config={"displayModeBar": False, "scrollZoom": False},
        )

        p_col1, p_col2 = st.columns(2)
        with p_col1:
            st.markdown(f"**Action Signal:** `{active_stock.action_signal}` ({active_stock.holding_window})")
            st.markdown(f"**When to Enter:** {active_stock.when_to_enter}")
            st.markdown(f"**When to Exit:** {active_stock.when_to_exit}")
            st.markdown(f"**Trailing Rule:** {active_stock.trailing_stop_rule}")
            st.markdown("**Setup Signals & Fit Notes:**")
            for r in active_stock.reasons:
                st.markdown(f"- {r}")
            for n in active_stock.fit_notes:
                st.markdown(f"- *{n}*")
            st.markdown("**Copy-Ready Trade Plan:**")
            st.code(active_stock.copy_card_text, language="text")
            stock_bt = [
                summarize_r_trades(strat, backtest_stock(active_df, strat))
                for strat in ("Trend Pullback", "Momentum Breakout", "Mean Reversion")
            ]
            st.markdown(f"**How this stock behaved in past tests:**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Strategy": b.strategy,
                            "Trades": b.trades,
                            "Win %": b.win_rate_pct,
                            "Avg R": b.avg_r,
                            "Total R": b.total_r,
                        }
                        for b in stock_bt
                    ]
                ),
                width="stretch",
                hide_index=True,
            )

        with p_col2:
            st.markdown("**Adjust quantity**")
            calc_entry = st.number_input("Entry Price (₹)", value=max(0.1, float(active_stock.entry_price)), min_value=0.1, step=1.0)
            calc_sl = st.number_input("Stop Loss (₹)", value=max(0.1, float(active_stock.stop_loss)), min_value=0.1, step=1.0)
            calc_target = st.number_input("Target Price (₹)", value=max(0.1, float(active_stock.target_1)), min_value=0.1, step=1.0)

            risk_per_share = max(0.01, calc_entry - calc_sl)
            suggested_qty = calculate_position_size(
                current_profile.capital_inr,
                current_profile.risk_per_trade_pct,
                calc_entry,
                calc_sl,
                current_profile.max_position_pct,
            )
            pos_value = suggested_qty * calc_entry
            rr_calc = (calc_target - calc_entry) / risk_per_share

            cost_calc = calculate_groww_delivery_charges(calc_entry, calc_target, suggested_qty)
            st.write(
                f"**Suggested Qty:** `{suggested_qty}` shares | **Position Value:** `₹{pos_value:,.0f}` | "
                f"**Max Risk:** `₹{suggested_qty * risk_per_share:,.0f}` | **R:R:** `{rr_calc:.2f}:1`"
            )
            st.caption(
                f"Est. Groww Delivery Charges: ₹{cost_calc.total_charges:,.2f} (STT ₹{cost_calc.stt:.0f}, "
                f"DP+Brokerage+GST ₹{cost_calc.total_charges - cost_calc.stt - cost_calc.stamp_duty:,.2f}) | "
                f"Breakeven: ₹{cost_calc.breakeven_price:,.2f} | Net Profit at Target: ₹{cost_calc.net_pnl:,.2f}"
            )
            if suggested_qty < 1:
                st.warning("No quantity fits your risk budget and maximum allocation per stock.")
            b_live, b_paper = st.columns(2)
            with b_live:
                if st.button("📌 Save Live Trade", width="stretch", disabled=suggested_qty < 1):
                    upsert_tracked_stock(
                        symbol=active_stock.symbol,
                        name=active_stock.name,
                        sector=active_stock.sector,
                        status="Open",
                        trade_mode="Live",
                        setup_type=active_stock.best_setup,
                        entry_price=calc_entry,
                        stop_loss=calc_sl,
                        target_price=calc_target,
                        quantity=suggested_qty,
                        source="Screener",
                        notes=f"ATR-sized Live trade ({active_stock.best_setup})",
                        user_id=CURRENT_USER_ID,
                    )
                    st.success(f"Saved Live trade for {active_stock.symbol}!")
            with b_paper:
                if st.button("📝 Save Paper Trade", width="stretch", disabled=suggested_qty < 1):
                    upsert_tracked_stock(
                        symbol=active_stock.symbol,
                        name=active_stock.name,
                        sector=active_stock.sector,
                        status="Open",
                        trade_mode="Paper",
                        setup_type=active_stock.best_setup,
                        entry_price=calc_entry,
                        stop_loss=calc_sl,
                        target_price=calc_target,
                        quantity=suggested_qty,
                        source="Paper",
                        notes=f"ATR-sized Paper trade ({active_stock.best_setup})",
                        user_id=CURRENT_USER_ID,
                    )
                    st.success(f"Saved Paper trade for {active_stock.symbol}!")
    else:
        st.warning(f"Could not load data for {active_sym}.")


# =====================================================================
# TAB 4: MY TRACKER & GROWW SYNC
# =====================================================================
elif page == "💼 My Trades":
    st.subheader("My trades")
    st.caption("Your watchlist, paper trades, live trades, and results in one place.")
    _render_trade_assessments(trade_assessments)
    _render_benchmark(benchmark)

    # Add/Update Stock Form
    with st.expander("➕ Add shares I already own", expanded=True):
        st.caption("No Groww sync needed. Add each holding once; the app will use it for money-safety and portfolio-fit checks.")
        with st.form("manual_track_form"):
            fc1, fc2, fc3 = st.columns(3)
            f_sym = fc1.text_input("NSE Symbol", placeholder="RELIANCE")
            f_mode = fc2.selectbox("Type", ["Live", "Paper"])
            f_status = fc3.selectbox("Status", ["Open", "Watching", "Closed"])
            fc4, fc5 = st.columns(2)
            f_setup = fc4.selectbox("Reason / setup", ["Long-term / Other", "Trend Pullback", "Momentum Breakout", "Mean Reversion"])
            f_qty = fc5.number_input("How many shares?", min_value=0, value=10, step=1)

            fc6, fc7, fc8, fc9 = st.columns(4)
            f_entry = fc6.number_input("Average buying price (₹)", min_value=0.0, value=0.0, step=1.0)
            f_sl = fc7.number_input("Stop loss (₹, optional)", min_value=0.0, value=0.0, step=1.0)
            f_tgt = fc8.number_input("Target (₹, optional)", min_value=0.0, value=0.0, step=1.0)
            f_notes = fc9.text_input("Notes", placeholder="Bounce off 20 EMA")

            if st.form_submit_button("Save holding"):
                if f_sym.strip():
                    clean_symbol = strip_exchange_suffix(f_sym)
                    upsert_tracked_stock(
                        symbol=clean_symbol,
                        sector=(stocks_by_symbol[clean_symbol].sector if clean_symbol in stocks_by_symbol else build_sector_lookup().get(clean_symbol, "Other")),
                        status=f_status,
                        trade_mode=f_mode,
                        setup_type=f_setup,
                        entry_price=f_entry,
                        stop_loss=f_sl,
                        target_price=f_tgt,
                        quantity=int(f_qty),
                        source="Paper" if f_mode == "Paper" else "Manual",
                        notes=f_notes,
                        user_id=CURRENT_USER_ID,
                    )
                    st.success(f"Saved {f_sym.strip().upper()} ({f_mode})!")
                    st.rerun()
                else:
                    st.error("Please enter an NSE symbol.")

    with st.expander("➕ Add many holdings by pasting a list", expanded=False):
        st.caption("One holding per line: SYMBOL, QUANTITY, AVERAGE PRICE, STOP LOSS (optional). Example: RELIANCE, 20, 2850, 2600")
        bulk_text = st.text_area("Paste holdings", placeholder="RELIANCE, 20, 2850, 2600\nTCS, 10, 3900\nHDFCBANK, 50, 1650, 1500", height=130)
        if st.button("Save all holdings", type="primary"):
            parsed_holdings = parse_manual_holdings(bulk_text)
            if not parsed_holdings:
                st.error("I could not read any holdings. Please use: SYMBOL, QUANTITY, AVERAGE PRICE")
            else:
                lookup = build_sector_lookup()
                for holding in parsed_holdings:
                    symbol = str(holding["symbol"])
                    upsert_tracked_stock(
                        symbol=symbol,
                        sector=(stocks_by_symbol[symbol].sector if symbol in stocks_by_symbol else lookup.get(symbol, "Other")),
                        status="Open",
                        trade_mode="Live",
                        setup_type="Long-term / Other",
                        entry_price=float(holding["average_price"]),
                        stop_loss=float(holding["stop_loss"]),
                        quantity=int(holding["quantity"]),
                        source="Manual",
                        notes="Existing holding added manually",
                        user_id=CURRENT_USER_ID,
                    )
                st.success(f"Saved {len(parsed_holdings)} holdings. Today-page money safety will now include them.")
                st.rerun()

    tf1, tf2 = st.columns(2)
    mode_filter = tf1.radio("Trade Mode", ["All", "Paper", "Live"], horizontal=True)
    status_filter = tf2.radio("Status Filter", ["All", "Open", "Watching", "Closed"], horizontal=True)

    # Live Tracked Stocks Table
    tracked_now = list_tracked_stocks(status=status_filter, trade_mode=mode_filter, user_id=CURRENT_USER_ID)
    if tracked_now:
        missing_syms = [r["symbol"] for r in tracked_now if r["symbol"] not in indicator_frames]
        live_extra: Dict[str, ScreenedStock] = {}
        if missing_syms:
            raw_extra, bench_close = download_ohlcv_batch(missing_syms, period="1y")
            sec_lookup = build_sector_lookup()
            for yf_t, rdf in raw_extra.items():
                sym = strip_exchange_suffix(yf_t)
                ev = evaluate_stock(StockMeta(sym, yf_t, sym, sec_lookup.get(sym, "Other")), rdf, bench_close=bench_close)
                if ev:
                    live_extra[sym] = ev[0]

        tracker_rows = []
        for r in tracked_now:
            sym = r["symbol"]
            live = stocks_by_symbol.get(sym) or live_extra.get(sym)
            cmp = live.close if live else 0.0
            entry = float(r["entry_price"] or 0.0)
            sl = float(r["stop_loss"] or 0.0)
            tgt = float(r["target_price"] or 0.0)
            qty = int(r["quantity"] or 0)

            if r["status"] == "Closed":
                net_pnl_inr = float(r.get("realized_pnl") or 0.0)
                exit_p = float(r.get("exit_price") or 0.0)
                pnl_pct = ((exit_p - entry) / entry * 100.0) if (exit_p > 0 and entry > 0) else 0.0
                alert = f"Closed @ ₹{exit_p:,.2f} ({r.get('realized_r', 0.0):+.2f}R)"
            else:
                pnl_pct = ((cmp - entry) / entry * 100.0) if (cmp > 0 and entry > 0) else 0.0
                if cmp > 0 and entry > 0 and qty > 0:
                    net_pnl_inr = calculate_groww_delivery_charges(entry, cmp, qty).net_pnl
                else:
                    net_pnl_inr = 0.0
                alert = "No Live Data"
                if live:
                    if sl > 0 and cmp <= sl:
                        alert = "🚨 Stop Loss Hit"
                    elif tgt > 0 and cmp >= tgt:
                        alert = "🎯 Target Reached"
                    elif live.rsi_14 >= 72:
                        alert = "⚠️ Overbought (RSI >= 72)"
                    elif live.above_ema20 and live.above_sma50:
                        alert = "✅ Healthy Uptrend"
                    elif live.rsi_14 <= 35:
                        alert = "🟡 Oversold Zone"
                    else:
                        alert = "👀 Consolidating"

            tracker_rows.append(
                {
                    "Symbol": sym,
                    "Mode": r.get("trade_mode", "Live"),
                    "Status": r["status"],
                    "Setup": r["setup_type"] or (live.best_setup if live else ""),
                    "Qty": qty,
                    "Entry (₹)": round(entry, 2),
                    "Live CMP (₹)": round(cmp, 2),
                    "Net P&L (₹)": round(net_pnl_inr, 2),
                    "Gross %": round(pnl_pct, 2),
                    "Stop Loss (₹)": round(sl, 2),
                    "Target (₹)": round(tgt, 2),
                    "RSI (14)": live.rsi_14 if live else None,
                    "Health / Outcome": alert,
                    "Notes": r["notes"],
                }
            )

        st.dataframe(pd.DataFrame(tracker_rows), width="stretch", hide_index=True)

        open_or_watch = [r for r in tracked_now if r["status"] in ("Open", "Watching")]
        act_c1, act_c2 = st.columns(2)
        with act_c1:
            if open_or_watch:
                with st.expander("✅ Close Trade & Log Net P&L to Journal", expanded=False):
                    close_sym = st.selectbox("Select open/watching trade to close", options=[r["symbol"] for r in open_or_watch], key="close_sym_sel")
                    live_cmp_default = stocks_by_symbol.get(close_sym).close if close_sym in stocks_by_symbol else (live_extra.get(close_sym).close if close_sym in live_extra else 100.0)
                    close_px = st.number_input("Exit Price (₹)", min_value=0.1, value=max(0.1, float(live_cmp_default)), step=1.0, key="close_px")
                    close_note = st.text_input("Exit Note", placeholder="Booked T1 / Trailing SL hit", key="close_note")
                    if st.button("Close & Record Net P&L", width="stretch"):
                        closed_rec = close_tracked_stock(close_sym, close_px, close_note, user_id=CURRENT_USER_ID)
                        if closed_rec:
                            st.success(
                                f"Closed {close_sym} @ ₹{close_px:,.2f} | Net P&L: ₹{closed_rec['realized_pnl']:,.2f} ({closed_rec['realized_r']:+.2f}R)"
                            )
                            st.rerun()
        with act_c2:
            with st.expander("🗑️ Remove Stock from Tracker", expanded=False):
                del_sym = st.selectbox("Select stock to delete", options=[r["symbol"] for r in tracked_now], key="del_trk_sel")
                if st.button("Remove Selected", width="stretch"):
                    delete_tracked_stock(del_sym, user_id=CURRENT_USER_ID)
                    st.success(f"Removed {del_sym}")
                    st.rerun()
    else:
        st.info("No trades match this filter yet. Add stocks from the Screener, Chart tab, Manual form, or sync from Groww below.")

    # Realized Performance Journal & Equity Curve
    perf = get_performance_stats(trade_mode=None if mode_filter == "All" else mode_filter, user_id=CURRENT_USER_ID)
    if perf["closed_trades"] > 0:
        st.divider()
        st.subheader(f"📈 Realized Performance Journal ({mode_filter})")
        pnl_tone = "pos" if perf["total_net_pnl"] >= 0 else "neg"
        r_tone = "pos" if perf["avg_r"] >= 0 else "neg"
        _render_kpi_grid(
            [
                ("Closed Trades", str(perf["closed_trades"]), f"{perf['wins']}W / {perf['losses']}L", ""),
                ("Win Rate", f"{perf['win_rate_pct']}%", "Realized", ""),
                ("Total Net P&L", f"₹{perf['total_net_pnl']:,.2f}", "After Delivery Fees", pnl_tone),
                ("Avg R-Multiple", f"{perf['avg_r']:+.2f}R", "Risk Adjusted", r_tone),
            ]
        )

        eq_df = pd.DataFrame(perf["equity_curve"])
        fig_eq = go.Figure(
            go.Scatter(
                x=eq_df["Trade #"],
                y=eq_df["Cumulative P&L (₹)"],
                mode="lines+markers",
                text=eq_df["Symbol"],
                line=dict(color="#10b981", width=2.5),
            )
        )
        fig_eq.update_layout(height=240, dragmode=False, template="plotly_dark", margin=dict(l=10, r=10, t=20, b=15), xaxis_title="Closed Trade #", yaxis_title="Cumulative Net P&L (₹)")
        st.plotly_chart(fig_eq, width="stretch", config={"displayModeBar": False, "scrollZoom": False})

    st.divider()
    st.subheader("🔔 Automated Daily Alerts & Digest")
    al1, al2 = st.columns([1.2, 1.8])
    with al1:
        if st.button("📣 Generate & Send Daily Digest Now", width="stretch"):
            if stocks and regime:
                digest_text, statuses = dispatch_digest(
                    stocks,
                    list_tracked_stocks(user_id=CURRENT_USER_ID),
                    regime,
                    show_toast=(CURRENT_USER_ID == 1),
                )
                for msg in statuses:
                    st.caption(f"• {msg}")
                st.code(digest_text, language="text")
            else:
                st.warning("Run a scan first before generating the digest.")
    with al2:
        st.markdown("**Schedule automatically at 3:45 PM IST (Mon–Fri) on Windows:**")
        proj_dir = str(Path(__file__).resolve().parent)
        st.code(
            f'schtasks /create /tn "NSE_Swing_Digest" /tr "{proj_dir}\\.venv\\Scripts\\python.exe {proj_dir}\\notify.py" /sc weekly /d MON,TUE,WED,THU,FRI /st 15:45 /f',
            language="powershell",
        )

    st.divider()
    st.subheader("🔗 Connect Groww Account (Holdings, Positions & Equity Balance)")
    st.caption(
        "Connect via Groww Trading API (https://groww.in/trade-api → API Keys). "
        "Note: Groww API returns Demat equity holdings, cash positions, and available cash/margin (not mutual funds)."
    )

    if st.session_state.get("groww_connected"):
        g_margin: GrowwMargin | None = st.session_state.get("groww_margin")
        g_count = len(st.session_state.get("groww_holdings", []))
        sync_at = st.session_state.get("groww_sync_time", "")
        if g_margin:
            _render_kpi_grid(
                [
                    ("Groww Status", "Connected", f"Synced {sync_at}", "pos"),
                    ("Clear Cash", f"₹{g_margin.clear_cash:,.2f}", "Total Cash", ""),
                    ("Equity CNC Avail", f"₹{g_margin.cnc_balance_available:,.2f}", "For Delivery Swings", "pos"),
                    ("Equity Holdings", str(g_count), "Demat + Cash Pos", ""),
                ]
            )
            if g_margin.cnc_balance_available > 0 and st.button("💰 Use Groww CNC Balance as My Swing Capital"):
                updated_prof = _make_profile(
                    risk_tolerance=current_profile.risk_tolerance,
                    holding_horizon=_profile_value(current_profile, "holding_horizon"),
                    style_preference=current_profile.style_preference,
                    capital_inr=float(g_margin.cnc_balance_available),
                    risk_per_trade_pct=current_profile.risk_per_trade_pct,
                    max_atr_pct=current_profile.max_atr_pct,
                    max_position_pct=current_profile.max_position_pct,
                    max_holding_days=_profile_value(current_profile, "max_holding_days"),
                    allow_holding_extension=_profile_value(current_profile, "allow_holding_extension"),
                    annual_target_pct=_profile_value(current_profile, "annual_target_pct"),
                    inflation_pct=_profile_value(current_profile, "inflation_pct"),
                    fd_rate_pct=_profile_value(current_profile, "fd_rate_pct"),
                    tax_rate_pct=_profile_value(current_profile, "tax_rate_pct"),
                    preferred_sectors=current_profile.preferred_sectors,
                )
                save_profile(updated_prof, user_id=CURRENT_USER_ID)
                st.success(f"Updated Swing Capital to ₹{g_margin.cnc_balance_available:,.2f}!")
                st.rerun()
        else:
            st.success(f"Groww Connected ({g_count} equity holdings/positions synced at {sync_at}).")
        if st.session_state.get("groww_warning"):
            st.warning(st.session_state["groww_warning"])
    elif st.session_state.get("groww_error"):
        st.warning(f"Auto-sync from `.env` failed: {st.session_state['groww_error']}")

    auth_mode = st.radio(
        "Groww Connection Method",
        ["API Key + Secret (Auto-Generate Token)", "Access Token (Quick Paste)", "Upload Groww Holdings CSV (No API Key Needed)"],
        horizontal=True,
    )

    if auth_mode == "Access Token (Quick Paste)":
        default_tok = os.getenv("GROWW_ACCESS_TOKEN", "") if CURRENT_USER_ID == 1 else ""
        token_input = st.text_input(
            "Groww Daily Access Token",
            value=st.session_state.get("groww_token", default_tok),
            type="password",
        )
        save_env_tok = st.checkbox("Save token to local .env", value=False, key="save_env_tok") if CURRENT_USER_ID == 1 else False
        if st.button("🔄 Sync Groww Holdings & Balance", type="primary"):
            try:
                client = GrowwClient(token_input)
                holdings, margin, warn = client.sync_account()
                st.session_state["groww_token"] = token_input
                st.session_state["groww_holdings"] = holdings
                st.session_state["groww_margin"] = margin
                st.session_state["groww_connected"] = True
                st.session_state["groww_sync_time"] = datetime.now().strftime("%H:%M:%S")
                st.session_state["groww_warning"] = warn
                st.session_state.pop("groww_error", None)
                if save_env_tok and CURRENT_USER_ID == 1:
                    _save_groww_env(access_token=token_input)
                st.rerun()
            except GrowwAuthError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Could not connect to Groww API: {exc}")

    elif auth_mode == "API Key + Secret (Auto-Generate Token)":
        gk1, gk2 = st.columns(2)
        default_key = os.getenv("GROWW_API_KEY", "") if CURRENT_USER_ID == 1 else ""
        default_sec = os.getenv("GROWW_API_SECRET", "") if CURRENT_USER_ID == 1 else ""
        api_key = gk1.text_input("Groww API Key", value=default_key, type="password")
        api_secret = gk2.text_input("Groww API Secret", value=default_sec, type="password")
        save_env_keys = (
            st.checkbox("Save API Key & Secret to local .env for auto-sync", value=True, key="save_env_keys")
            if CURRENT_USER_ID == 1
            else False
        )
        if st.button("🔑 Generate Token & Sync Groww", type="primary"):
            try:
                token = generate_access_token(api_key, api_secret)
                client = GrowwClient(token)
                holdings, margin, warn = client.sync_account()
                st.session_state["groww_token"] = token
                st.session_state["groww_holdings"] = holdings
                st.session_state["groww_margin"] = margin
                st.session_state["groww_connected"] = True
                st.session_state["groww_sync_time"] = datetime.now().strftime("%H:%M:%S")
                st.session_state["groww_warning"] = warn
                st.session_state.pop("groww_error", None)
                if save_env_keys and CURRENT_USER_ID == 1:
                    _save_groww_env(api_key=api_key, api_secret=api_secret)
                st.rerun()
            except GrowwAuthError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Groww connection failed: {exc}")

    else:
        uploaded_csv = st.file_uploader("Upload Holdings CSV (columns like Symbol/Trading Symbol, Quantity, Avg Price)", type=["csv"])
        if uploaded_csv is not None:
            try:
                csv_df = pd.read_csv(uploaded_csv)
                cols_lower = {c.lower().strip(): c for c in csv_df.columns}
                sym_col = next((cols_lower[k] for k in ("trading_symbol", "symbol", "stock name", "stock", "ticker") if k in cols_lower), None)
                qty_col = next((cols_lower[k] for k in ("quantity", "qty", "shares") if k in cols_lower), None)
                avg_col = next((cols_lower[k] for k in ("average_price", "avg_price", "avg price", "buy price", "price") if k in cols_lower), None)

                if not sym_col:
                    st.error("Could not find a Symbol column in CSV (expected e.g. 'Symbol' or 'Trading Symbol').")
                else:
                    parsed: List[GrowwHolding] = []
                    for _, row in csv_df.iterrows():
                        sym = strip_exchange_suffix(str(row[sym_col]))
                        if not sym or sym == "NAN":
                            continue
                        qty = int(float(row[qty_col])) if qty_col and pd.notna(row[qty_col]) else 0
                        avg = float(row[avg_col]) if avg_col and pd.notna(row[avg_col]) else 0.0
                        parsed.append(
                            GrowwHolding(
                                symbol=sym,
                                isin="",
                                quantity=qty,
                                t1_quantity=0,
                                average_price=round(avg, 2),
                                pledge_quantity=0,
                                source_type="CSV Import",
                            )
                        )
                    st.session_state["groww_holdings"] = parsed
                    st.success(f"Loaded {len(parsed)} holdings from CSV!")
            except Exception as exc:
                st.error(f"Failed to parse CSV: {exc}")

    # Display synced Groww holdings with technical swing health & 1-click import
    synced_holdings: List[GrowwHolding] = st.session_state.get("groww_holdings", [])
    if st.session_state.get("groww_connected") and not synced_holdings:
        st.info(
            "Your Groww account is connected, and currently has **0 equity holdings/positions** "
            "(mutual funds are not included in Groww's Trading API). Any stocks you buy on Groww will appear here automatically on sync."
        )
    if synced_holdings:
        st.markdown(f"**Synced Groww Portfolio ({len(synced_holdings)} stocks):**")
        missing_g = [h.symbol for h in synced_holdings if h.symbol not in stocks_by_symbol]
        g_live_map = dict(stocks_by_symbol)
        if missing_g:
            raw_g, bench_close = download_ohlcv_batch(missing_g, period="1y")
            sec_lookup = build_sector_lookup()
            for yf_t, rdf in raw_g.items():
                sym = strip_exchange_suffix(yf_t)
                ev = evaluate_stock(StockMeta(sym, yf_t, sym, sec_lookup.get(sym, "Other")), rdf, bench_close=bench_close)
                if ev:
                    g_live_map[sym] = apply_personal_fit_scores([ev[0]], current_profile, recommendation, regime_label=regime.regime_label if regime else "")[0]

        g_rows = []
        for h in synced_holdings:
            live = g_live_map.get(h.symbol)
            cmp = live.close if live else 0.0
            pnl_pct = ((cmp - h.average_price) / h.average_price * 100.0) if (cmp > 0 and h.average_price > 0) else 0.0
            g_rows.append(
                {
                    "Symbol": h.symbol,
                    "Type": h.source_type,
                    "Qty": h.quantity,
                    "Avg Buy (₹)": h.average_price,
                    "Live CMP (₹)": cmp,
                    "P&L %": round(pnl_pct, 2),
                    "Personal Fit": live.personal_fit_score if live else None,
                    "Swing Signal": live.best_setup if live else "N/A",
                    "RSI (14)": live.rsi_14 if live else None,
                    "Suggested SL (₹)": live.stop_loss if live else None,
                }
            )
        st.dataframe(pd.DataFrame(g_rows), width="stretch", hide_index=True)

        if st.button("📥 Import All Groww Holdings into My Tracker", width="stretch"):
            sec_lookup = build_sector_lookup()
            for h in synced_holdings:
                live = g_live_map.get(h.symbol)
                upsert_tracked_stock(
                    symbol=h.symbol,
                    name=live.name if live else h.symbol,
                    sector=live.sector if live else sec_lookup.get(h.symbol, "Other"),
                    status="Open",
                    setup_type=live.best_setup if live else "",
                    entry_price=h.average_price,
                    stop_loss=live.stop_loss if live else 0.0,
                    target_price=live.target_1 if live else 0.0,
                    quantity=h.quantity,
                    source="Groww",
                    notes=f"Synced from Groww ({h.source_type})",
                    user_id=CURRENT_USER_ID,
                )
            st.success(f"Imported {len(synced_holdings)} Groww stocks into My Tracker!")
            st.rerun()
