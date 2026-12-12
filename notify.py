"""Scheduled / headless daily alert & digest runner for NSE Swing Screener."""

from __future__ import annotations

import argparse

from dotenv import load_dotenv

from src.alerts import dispatch_digest
from src.nse_universe import StockMeta, build_sector_lookup, get_universe, to_yf_ticker
from src.profiler import apply_personal_fit_scores, inspect_personal_interest, refresh_copy_cards
from src.screener import attach_earnings_warnings, run_screener
from src.tracker_db import list_tracked_stocks, load_profile


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run NSE Swing Digest & Dispatch Alerts.")
    parser.add_argument("--universe", choices=["Nifty 50", "Nifty 100", "Nifty 500"], default="Nifty 50")
    parser.add_argument("--no-toast", action="store_true", help="Disable Windows desktop notification")
    args = parser.parse_args()

    universe = get_universe(args.universe)
    tracked_rows = list_tracked_stocks()
    seen = {m.symbol for m in universe}
    sec_lookup = build_sector_lookup(universe)
    for r in tracked_rows:
        sym = r["symbol"]
        if sym not in seen:
            seen.add(sym)
            universe.append(StockMeta(sym, to_yf_ticker(sym), sym, sec_lookup.get(sym, "Other")))

    stocks, _, regime = run_screener(universe, force_refresh=True)
    profile = load_profile()
    held = [r["symbol"] for r in tracked_rows]
    rec = inspect_personal_interest(profile, stocks, held_symbols=held, regime=regime)
    stocks = apply_personal_fit_scores(stocks, profile, rec)
    attach_earnings_warnings(stocks, max_checks=8)
    refresh_copy_cards(stocks, profile.capital_inr)

    digest_text, statuses = dispatch_digest(stocks, tracked_rows, regime, show_toast=not args.no_toast)
    print(digest_text)
    print("\n--- Dispatch Status ---")
    for st_msg in statuses:
        print(f"* {st_msg}")


if __name__ == "__main__":
    main()
