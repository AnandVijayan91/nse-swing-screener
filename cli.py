"""Headless CLI runner for the NSE Swing Trading Screener."""

from __future__ import annotations

import argparse
import getpass
from datetime import datetime

from src.backtester import backtest_universe
from src.nse_universe import get_universe
from src.profiler import apply_personal_fit_scores, inspect_personal_interest, refresh_copy_cards
from src.screener import attach_earnings_warnings, run_screener
from src.tracker_db import list_tracked_stocks, load_profile, server_admin_reset_password


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NSE Swing Trading Screener from the terminal.")
    parser.add_argument(
        "--universe",
        choices=["Nifty 50", "Nifty 100", "Nifty 500", "All NSE Equity"],
        default="Nifty 50",
        help="NSE universe to scan (default: Nifty 50)",
    )
    parser.add_argument(
        "--setup",
        choices=["All", "Trend Pullback", "Momentum Breakout", "Mean Reversion"],
        default="All",
        help="Filter by swing trading setup",
    )
    parser.add_argument("--top", type=int, default=15, help="Number of top picks to display")
    parser.add_argument("--refresh", action="store_true", help="Bypass 20-minute OHLCV disk cache")
    parser.add_argument("--backtest", action="store_true", help="Print 1-year walk-forward strategy backtest")
    parser.add_argument("--csv", type=str, default="", help="Optional path to export full results CSV")
    parser.add_argument(
        "--admin-reset-password",
        metavar="USERNAME",
        default="",
        help="Reset a user's password from the server (prompts securely)",
    )
    args = parser.parse_args()

    if args.admin_reset_password:
        new_password = getpass.getpass("Temporary new password: ")
        confirm = getpass.getpass("Confirm temporary password: ")
        if new_password != confirm:
            print("Passwords do not match.")
            return
        ok, msg = server_admin_reset_password(args.admin_reset_password, new_password)
        print(msg)
        return

    universe = get_universe(args.universe)
    if not universe:
        print(f"Could not load the {args.universe} universe. Check the NSE connection and retry.")
        return
    print(f"Scanning {len(universe)} stocks in {args.universe}...")
    stocks, indicator_frames, regime = run_screener(universe, force_refresh=args.refresh)

    profile = load_profile()
    held_symbols = [r["symbol"] for r in list_tracked_stocks()]
    rec = inspect_personal_interest(profile, stocks, held_symbols=held_symbols, regime=regime)
    stocks = apply_personal_fit_scores(stocks, profile, rec)
    attach_earnings_warnings(stocks, max_checks=8)
    refresh_copy_cards(stocks, profile.capital_inr)

    print(f"\nMarket Regime: {regime.regime_label} | Nifty 50: {regime.nifty_close} | RSI(14): {regime.nifty_rsi14}")
    print(f"Recommended Strategy For You: {rec.recommended_strategy} ({rec.confidence_pct:.0f}% match)")

    filtered = [s for s in stocks if args.setup == "All" or s.best_setup == args.setup]
    filtered.sort(key=lambda s: s.overall_rank_score, reverse=True)

    print(f"\nTop {min(args.top, len(filtered))} Ranked Swing Candidates ({datetime.now().strftime('%Y-%m-%d %H:%M')}):")
    header = (
        f"{'Rk':>2} {'Symbol':<11} {'Action':<17} {'Close':>9} {'Score':>5} "
        f"{'Strategy':<17} {'Qty':>4} {'SL':>9} {'T1':>9} {'T2':>9} {'R:R':>5}"
    )
    print(header)
    print("-" * len(header))
    for s in filtered[: args.top]:
        print(
            f"{s.rank:>2} {s.symbol:<11} {s.action_signal:<17} {s.close:>9.2f} {s.overall_rank_score:>5.1f} "
            f"{s.best_setup:<17} {s.suggested_qty:>4} {s.stop_loss:>9.2f} {s.target_1:>9.2f} "
            f"{s.target_2:>9.2f} {s.reward_risk:>5.2f}"
        )

    if filtered:
        print("\n=== TOP 3 COPY-READY TRADE PLANS ===")
        for s in filtered[:3]:
            print("-" * 60)
            print(s.copy_card_text)

    if args.backtest and indicator_frames:
        print("\n=== 1-YEAR WALK-FORWARD BACKTEST (2R TARGET / ATR SL) ===")
        for b in backtest_universe(indicator_frames):
            print(
                f"{b.strategy:<18} | Trades: {b.trades:>3} | Win%: {b.win_rate_pct:>5.1f}% | "
                f"Avg R: {b.avg_r:>+5.2f} | Total R: {b.total_r:>+6.2f} | PF: {b.profit_factor:>4.2f}"
            )

    if args.csv:
        import pandas as pd

        df = pd.DataFrame([s.__dict__ for s in filtered])
        df.to_csv(args.csv, index=False)
        print(f"\nExported {len(filtered)} rows to {args.csv}")


if __name__ == "__main__":
    main()
