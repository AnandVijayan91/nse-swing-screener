"""Unit tests for indicators, screener setups, personal profiler, DB tracker, and Groww client."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from src.alerts import build_daily_digest
from src.backtester import backtest_stock, summarize_r_trades
from src.charges import calculate_groww_delivery_charges
from src.groww_client import GrowwAuthError, GrowwClient, generate_access_token
from src.indicators import compute_indicators
from src.nse_universe import StockMeta, get_universe, parse_equity_list_csv, parse_fyers_nse_cm_csv, to_yf_ticker
from src.profiler import UserProfile, apply_personal_fit_scores, calculate_position_size, inspect_personal_interest, select_diversified_top
from src.screener import MarketRegime, evaluate_stock
from src.tracker_db import (
    authenticate_user,
    close_tracked_stock,
    create_guest_user,
    delete_tracked_stock,
    get_performance_stats,
    init_db,
    list_tracked_stocks,
    load_profile,
    register_user,
    save_profile,
    upsert_tracked_stock,
)


def _make_ohlcv(prices: np.ndarray, volumes: np.ndarray | None = None) -> pd.DataFrame:
    n = len(prices)
    dates = pd.date_range("2025-01-01", periods=n, freq="B")
    vols = volumes if volumes is not None else np.full(n, 1_500_000.0)
    return pd.DataFrame(
        {
            "Open": prices * 0.995,
            "High": prices * 1.01,
            "Low": prices * 0.99,
            "Close": prices,
            "Volume": vols,
        },
        index=dates,
    )


class TestScreenerSuite(unittest.TestCase):
    def test_all_nse_equity_parser(self) -> None:
        text = """SYMBOL,NAME OF COMPANY,SERIES,DATE OF LISTING,PAID UP VALUE,MARKET LOT,ISIN NUMBER,FACE VALUE
RELIANCE,Reliance Industries Limited,EQ,29-NOV-1995,10,1,INE002A01018,10
M&M,Mahindra & Mahindra Limited,EQ,03-JAN-1996,5,1,INE101A01026,5
TRADE2TRADE,Example Limited,BE,01-JAN-2020,10,1,INE000A01001,10
EXAMPLEETF,Example ETF,EQ,01-JAN-2020,10,1,INF000A01001,10
RELIANCE,Duplicate Limited,EQ,29-NOV-1995,10,1,INE002A01018,10
"""
        rows = parse_equity_list_csv(text)
        self.assertEqual([r["symbol"] for r in rows], ["RELIANCE", "M&M"])
        fyers = (
            "1,RELIANCE INDUSTRIES LTD,0,1,0.05,INE002A01018,0915-1530,2026-12-11,,"
            "NSE:RELIANCE-EQ,10,10,1,RELIANCE,1,-1,XX,1,None,1,2\n"
            "2,EXAMPLE ETF,0,1,0.01,INF000A01001,0915-1530,2026-12-11,,"
            "NSE:EXAMPLEETF-EQ,10,10,2,EXAMPLEETF,2,-1,XX,2,None,1,2\n"
        )
        self.assertEqual(
            [r["symbol"] for r in parse_fyers_nse_cm_csv(fyers)], ["RELIANCE"]
        )

    def test_universe_fallback_and_normalization(self) -> None:
        self.assertEqual(to_yf_ticker("reliance"), "RELIANCE.NS")
        self.assertEqual(to_yf_ticker("TCS.NS"), "TCS.NS")
        self.assertEqual(to_yf_ticker("zomato"), "ETERNAL.NS")
        self.assertEqual(to_yf_ticker("tatamotors"), "TMPV.NS")
        n50 = get_universe("Nifty 50")
        self.assertGreaterEqual(len(n50), 45)

    def test_trend_pullback_detection(self) -> None:
        # 260 days steady uptrend followed by mild 5-day pullback & curl up
        base = np.linspace(100.0, 200.0, 250)
        pullback = np.array([198.0, 195.0, 193.0, 194.5, 196.0])
        prices = np.concatenate([base, pullback])
        df = _make_ohlcv(prices)
        bench = pd.Series(np.linspace(20000.0, 22000.0, len(prices)), index=df.index)

        meta = StockMeta("TESTTP", "TESTTP.NS", "Test Pullback", "Information Technology")
        res = evaluate_stock(meta, df, bench_close=bench)
        self.assertIsNotNone(res)
        stock, ind_df = res
        self.assertIn("RSI_14", ind_df.columns)
        self.assertGreaterEqual(stock.trend_pullback_score, 60.0)
        self.assertGreater(stock.target_1, stock.entry_price)
        self.assertLess(stock.stop_loss, stock.entry_price)

    def test_oversold_mean_reversion_detection(self) -> None:
        # 240 days steady uptrend then sharp 10-day washout to oversold RSI
        base = np.linspace(100.0, 180.0, 240)
        drop = np.linspace(178.0, 148.0, 10)
        prices = np.concatenate([base, drop])
        df = _make_ohlcv(prices)
        meta = StockMeta("TESTMR", "TESTMR.NS", "Test MeanRev", "Financial Services")
        res = evaluate_stock(meta, df)
        self.assertIsNotNone(res)
        stock, _ = res
        self.assertLess(stock.rsi_14, 35.0)
        self.assertGreaterEqual(stock.mean_reversion_score, 50.0)

    def test_personal_interest_inspector(self) -> None:
        base = np.linspace(100.0, 200.0, 250)
        df = _make_ohlcv(base)
        meta = StockMeta("INFY", "INFY.NS", "Infosys", "Information Technology")
        stock, _ = evaluate_stock(meta, df)  # type: ignore[misc]

        conservative = UserProfile(
            risk_tolerance="Conservative",
            holding_horizon="3-8 Weeks",
            style_preference="High Win-Rate",
            preferred_sectors=["Information Technology"],
        )
        rec = inspect_personal_interest(conservative, [stock], held_symbols=["INFY"])
        self.assertEqual(rec.recommended_strategy, "Trend Pullback")
        scored = apply_personal_fit_scores([stock], conservative, rec)
        self.assertGreater(scored[0].personal_fit_score, 50.0)
        self.assertEqual(scored[0].rank, 1)
        self.assertGreaterEqual(scored[0].suggested_qty, 1)
        self.assertTrue(scored[0].when_to_enter)
        self.assertTrue(scored[0].when_to_exit)
        self.assertIn("STOP LOSS", scored[0].copy_card_text)

    def test_small_capital_affordability_flag(self) -> None:
        base = np.linspace(1000.0, 2000.0, 250)
        df = _make_ohlcv(base)
        meta = StockMeta("BIGTICK", "BIGTICK.NS", "Big Ticket", "Automobile and Auto Components")
        stock, _ = evaluate_stock(meta, df)  # type: ignore[misc]

        small_cap = UserProfile(capital_inr=500.0, risk_per_trade_pct=2.0)
        rec = inspect_personal_interest(small_cap, [stock])
        scored = apply_personal_fit_scores([stock], small_cap, rec)
        self.assertFalse(scored[0].affordable)
        self.assertEqual(scored[0].suggested_qty, 0)
        self.assertIn("NO QTY FITS RISK / ALLOCATION LIMITS", scored[0].copy_card_text)

    def test_weekly_indicators_and_backtester(self) -> None:
        base = np.linspace(100.0, 220.0, 260)
        wave = np.sin(np.linspace(0, 12 * np.pi, 260)) * 4.0
        df = _make_ohlcv(base + wave)
        ind = compute_indicators(df)
        self.assertIn("Weekly_Uptrend", ind.columns)
        trades_r = backtest_stock(ind, "Trend Pullback")
        summary = summarize_r_trades("Trend Pullback", trades_r)
        self.assertEqual(summary.strategy, "Trend Pullback")
        self.assertGreaterEqual(summary.trades, 0)

    def test_near_52w_preset_and_position_sizing(self) -> None:
        prices = np.linspace(100.0, 180.0, 300) + np.sin(np.linspace(0, 20 * np.pi, 300)) * 3.0
        df = _make_ohlcv(prices)
        meta = StockMeta("NEAR52", "NEAR52.NS", "Near High", "Information Technology")
        stock, ind = evaluate_stock(meta, df)  # type: ignore[misc]
        self.assertIn("Weekly_RSI_14", ind.columns)
        self.assertGreaterEqual(stock.history_bars, 250)
        self.assertGreater(stock.prev_day_volume, 70_000)
        self.assertGreater(stock.prev_week_volume, 200_000)
        self.assertTrue(stock.weekly_higher_high)
        self.assertLess(stock.weekly_rsi_14, 85.0)
        self.assertTrue(stock.near_52w_preset)

        # Risk alone would allow 3,000 shares; 20% allocation caps it at 400.
        self.assertEqual(calculate_position_size(200_000, 1.5, 100, 99, 20), 400)
        # Never force one share when its risk exceeds the budget.
        self.assertEqual(calculate_position_size(10_000, 1.0, 1_000, 800, 20), 0)

    def test_groww_delivery_charges(self) -> None:
        res = calculate_groww_delivery_charges(entry_price=1000.0, exit_price=1100.0, quantity=10)
        self.assertEqual(res.buy_value, 10000.0)
        self.assertEqual(res.sell_value, 11000.0)
        self.assertEqual(res.brokerage, 21.0)  # ₹10 buy + ₹11 sell
        self.assertEqual(res.dp_charge, 20.0)
        self.assertEqual(res.stt, 21.0)  # ₹10 + ₹11
        self.assertGreater(res.breakeven_price, 1000.0)
        self.assertLess(res.net_pnl, 1000.0)

    def test_paper_trading_journal_and_digest(self) -> None:
        import src.tracker_db as tdb

        with tempfile.TemporaryDirectory() as tmpdir:
            orig_dir, orig_db = tdb.DATA_DIR, tdb.DB_PATH
            tdb.DATA_DIR = Path(tmpdir)
            tdb.DB_PATH = Path(tmpdir) / "paper.db"
            try:
                upsert_tracked_stock(
                    "INFY",
                    status="Open",
                    trade_mode="Paper",
                    entry_price=1500.0,
                    stop_loss=1450.0,
                    target_price=1600.0,
                    quantity=10,
                    source="Paper",
                )
                closed = close_tracked_stock("INFY", exit_price=1600.0, notes="Target hit")
                self.assertIsNotNone(closed)
                self.assertEqual(closed["status"], "Closed")
                self.assertGreater(closed["realized_pnl"], 900.0)
                self.assertEqual(closed["realized_r"], 2.0)

                perf = get_performance_stats(trade_mode="Paper")
                self.assertEqual(perf["closed_trades"], 1)
                self.assertEqual(perf["win_rate_pct"], 100.0)
                self.assertEqual(len(perf["equity_curve"]), 1)
            finally:
                tdb.DATA_DIR, tdb.DB_PATH = orig_dir, orig_db

    def test_sector_diversification_and_digest(self) -> None:
        base = np.linspace(100.0, 200.0, 250)
        df = _make_ohlcv(base)
        candidates = []
        for idx, (sym, sec) in enumerate(
            [("B1", "Financial Services"), ("B2", "Financial Services"), ("B3", "Financial Services"), ("IT1", "Information Technology")]
        ):
            st_obj, _ = evaluate_stock(StockMeta(sym, f"{sym}.NS", sym, sec), df)  # type: ignore[misc]
            st_obj.overall_rank_score = 95.0 - idx
            st_obj.affordable = True
            st_obj.action_signal = "ENTER NOW"
            candidates.append(st_obj)

        top3 = select_diversified_top(candidates, limit=3, max_per_sector=2)
        self.assertEqual([s.symbol for s in top3], ["B1", "B2", "IT1"])

        regime = MarketRegime(25000.0, 24500.0, 23500.0, 60.0, 3.0, 14.0, "Bullish Uptrend", "Stay long", 0.0)
        tracked = [{"symbol": "B1", "status": "Open", "trade_mode": "Paper", "stop_loss": 250.0, "target_price": 300.0}]
        digest, urgent = build_daily_digest(candidates, tracked, regime)
        self.assertEqual(len(urgent), 1)
        self.assertIn("STOP LOSS HIT", urgent[0])
        self.assertIn("TOP 3 DIVERSIFIED SWING SETUPS", digest)

    def test_multi_user_auth_and_isolation(self) -> None:
        import sqlite3
        import src.tracker_db as tdb

        with tempfile.TemporaryDirectory() as tmpdir:
            orig_dir, orig_db = tdb.DATA_DIR, tdb.DB_PATH
            tdb.DATA_DIR = Path(tmpdir)
            tdb.DB_PATH = Path(tmpdir) / "auth.db"
            try:
                # Seed a legacy single-user DB and ensure init_db migrates cleanly
                conn = sqlite3.connect(tdb.DB_PATH)
                conn.execute(
                    """
                    CREATE TABLE tracked_stocks (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        symbol TEXT NOT NULL UNIQUE,
                        name TEXT DEFAULT '',
                        sector TEXT DEFAULT '',
                        status TEXT NOT NULL DEFAULT 'Watching',
                        setup_type TEXT DEFAULT '',
                        entry_price REAL DEFAULT 0.0,
                        stop_loss REAL DEFAULT 0.0,
                        target_price REAL DEFAULT 0.0,
                        quantity INTEGER DEFAULT 0,
                        source TEXT DEFAULT 'Manual',
                        notes TEXT DEFAULT '',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    "INSERT INTO tracked_stocks (symbol, status, created_at, updated_at) VALUES ('RELIANCE', 'Open', '2026-01-01', '2026-01-01')"
                )
                conn.commit()
                conn.close()

                init_db()
                self.assertEqual(len(list_tracked_stocks(user_id=1)), 1)

                ok1, _, u1 = register_user("tester1", "secret123", "Tester One")
                ok2, _, u2 = register_user("tester2", "secret456", "Tester Two")
                dup_ok, _, _ = register_user("tester1", "otherpass")
                self.assertTrue(ok1)
                self.assertTrue(ok2)
                self.assertFalse(dup_ok)
                self.assertIsNotNone(authenticate_user("tester1", "secret123"))
                self.assertIsNone(authenticate_user("tester1", "wrongpass"))

                upsert_tracked_stock("INFY", status="Open", trade_mode="Paper", user_id=u1["id"])
                save_profile(UserProfile(capital_inr=50000.0), user_id=u1["id"])

                self.assertEqual(len(list_tracked_stocks(user_id=u1["id"])), 1)
                self.assertEqual(len(list_tracked_stocks(user_id=u2["id"])), 0)
                self.assertEqual(load_profile(user_id=u2["id"]).capital_inr, 200000.0)

                guest = create_guest_user()
                self.assertTrue(guest["is_guest"])
                self.assertEqual(len(list_tracked_stocks(user_id=guest["id"])), 0)
            finally:
                tdb.DATA_DIR, tdb.DB_PATH = orig_dir, orig_db

    def test_tracker_db_crud(self) -> None:
        import src.tracker_db as tdb

        with tempfile.TemporaryDirectory() as tmpdir:
            orig_dir, orig_db = tdb.DATA_DIR, tdb.DB_PATH
            tdb.DATA_DIR = Path(tmpdir)
            tdb.DB_PATH = Path(tmpdir) / "test.db"
            try:
                upsert_tracked_stock("TCS.NS", status="Open", entry_price=3800, stop_loss=3650, target_price=4100, quantity=5)
                rows = list_tracked_stocks()
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["symbol"], "TCS")

                prof = UserProfile(risk_tolerance="Aggressive", capital_inr=500000.0, max_position_pct=15.0)
                save_profile(prof)
                loaded = load_profile()
                self.assertEqual(loaded.risk_tolerance, "Aggressive")
                self.assertEqual(loaded.capital_inr, 500000.0)
                self.assertEqual(loaded.max_position_pct, 15.0)

                delete_tracked_stock("TCS")
                self.assertEqual(len(list_tracked_stocks()), 0)
            finally:
                tdb.DATA_DIR, tdb.DB_PATH = orig_dir, orig_db

    @patch("src.groww_client.requests.get")
    @patch("src.groww_client.requests.post")
    def test_groww_client_mocked(self, mock_post: MagicMock, mock_get: MagicMock) -> None:
        post_resp = MagicMock()
        post_resp.status_code = 200
        post_resp.json.return_value = {"status": "SUCCESS", "payload": {"access_token": "tok_123"}}
        mock_post.return_value = post_resp

        token = generate_access_token("key1", "sec1")
        self.assertEqual(token, "tok_123")

        holdings_resp = MagicMock()
        holdings_resp.status_code = 200
        holdings_resp.json.return_value = {
            "status": "SUCCESS",
            "payload": {"holdings": [{"trading_symbol": "RELIANCE", "isin": "INE002A01018", "quantity": 10, "t1_quantity": 2, "average_price": 2850.5}]},
        }
        pos_resp = MagicMock()
        pos_resp.status_code = 200
        pos_resp.json.return_value = {"status": "SUCCESS", "payload": {"positions": []}}
        margin_resp = MagicMock()
        margin_resp.status_code = 200
        margin_resp.json.return_value = {
            "status": "SUCCESS",
            "payload": {
                "clear_cash": 25000.0,
                "net_margin_used": 0.0,
                "collateral_available": 0.0,
                "equity_margin_details": {"cnc_balance_available": 25000.0, "mis_balance_available": 0.0},
            },
        }
        mock_get.side_effect = [holdings_resp, pos_resp, margin_resp]

        client = GrowwClient(token)
        holdings, margin, warn = client.sync_account()
        self.assertIsNone(warn)
        self.assertEqual(len(holdings), 1)
        self.assertEqual(holdings[0].symbol, "RELIANCE")
        self.assertEqual(holdings[0].quantity, 12)
        self.assertIsNotNone(margin)
        self.assertEqual(margin.cnc_balance_available, 25000.0)

        with self.assertRaises(GrowwAuthError):
            GrowwClient("")


if __name__ == "__main__":
    unittest.main()


class ContradictionFixTests(unittest.TestCase):
    def test_profiler_unifies_holding_plan_and_downgrades_resistance_entry(self):
        from src.screener import ScreenedStock
        stock = ScreenedStock(
            symbol="TEST", yf_ticker="TEST.NS", name="Test", sector="Other",
            close=100, price_date="2026-12-16", data_source="test", change_1d_pct=0, ret_5d_pct=0, ret_20d_pct=0, ret_60d_pct=0, rs_20d_pct=0, rsi_14=55, adx_14=25, atr_14=2.5, rel_volume=1, pct_from_52w_high=-5, bb_width_pct=5, contraction_ratio=.8, above_ema20=True,
            best_setup="Trend Pullback", best_setup_score=100,
            trend_pullback_score=100, momentum_breakout_score=80, mean_reversion_score=50,
            entry_price=100, entry_zone_low=105, entry_zone_high=99,
            stop_loss=95, target_1=110, target_2=115, risk_pct=5,
            reward_risk=2, target_1_pct=10, target_2_pct=15,
            atr_pct=2.5, rs_60d_pct=5, above_sma50=True, above_sma200=True,
            action_signal="ENTER NOW", resistance_warning="Resistance before T1",
            turnover_cr=50, weekly_trend="Bullish",
        )
        profile = UserProfile()
        rec = inspect_personal_interest(profile, [stock])
        scored = apply_personal_fit_scores([stock], profile, rec, regime_label="Bullish Uptrend")[0]
        self.assertLess(scored.entry_zone_low, scored.entry_zone_high)
        self.assertEqual(scored.action_signal, "WATCHLIST")
        self.assertTrue(scored.holding_window.startswith("Target 1:"))
        self.assertIn("calendar day", scored.when_to_exit)
        self.assertLessEqual(scored.personal_fit_score, 94)
        scored.action_signal = "ENTER NOW"
        scored.resistance_warning = ""
        scored = apply_personal_fit_scores([scored], profile, rec, regime_label="Cautious / Bearish")[0]
        self.assertEqual(scored.action_signal, "WATCHLIST")
        self.assertTrue(any("Strategy v3" in note for note in scored.fit_notes))

    def test_decision_score_capped_when_vetoed(self):
        from src.fundamentals import FundamentalSnapshot, build_decision_card
        fundamental = FundamentalSnapshot(
            symbol="TEST", fundamental_score=90, confidence_pct=100,
            vetoes=["Operating cash flow is negative relative to profit"],
        )
        card = build_decision_card(fundamental, 95, "ENTER NOW", 50)
        self.assertEqual(card.action, "AVOID")
        self.assertLessEqual(card.decision_score, 49)


class StrategyV3Tests(unittest.TestCase):
    def _stock(self, symbol, score=95.0, confirmed=True):
        from src.screener import ScreenedStock
        return ScreenedStock(
            symbol=symbol, yf_ticker=f"{symbol}.NS", name=symbol, sector="Other",
            close=100, change_1d_pct=1, ret_5d_pct=2, ret_20d_pct=5, ret_60d_pct=10,
            rs_20d_pct=3, rs_60d_pct=5, rsi_14=55, adx_14=25, atr_14=2.5, atr_pct=2.5,
            rel_volume=1.5, turnover_cr=100, pct_from_52w_high=-5, bb_width_pct=5,
            contraction_ratio=.8, above_ema20=True, above_sma50=True, above_sma200=True,
            trend_pullback_score=score, momentum_breakout_score=80, mean_reversion_score=50,
            best_setup="Trend Pullback", best_setup_score=score,
            entry_price=100, entry_zone_low=99, entry_zone_high=100.5,
            stop_loss=95, target_1=110, target_2=115, risk_pct=5,
            reward_risk=2, target_1_pct=10, target_2_pct=15,
            action_signal="ENTER NOW", weekly_trend="Bullish",
            confirmation_candle=confirmed, close_location_pct=80.0,
            close_above_prev_high=confirmed, rsi_rising=True,
            confirmation_reason="Confirmation candle: strong close",
        )

    def test_v3_requires_confirmation_candle(self):
        profile = UserProfile()
        stock = self._stock("NOCONF", confirmed=False)
        rec = inspect_personal_interest(profile, [stock])
        scored = apply_personal_fit_scores([stock], profile, rec, regime_label="Bullish Uptrend")[0]
        self.assertEqual(scored.action_signal, "WATCHLIST")
        self.assertTrue(any("confirmation candle" in note for note in scored.fit_notes))

    def test_v3_keeps_only_top_two_entries(self):
        profile = UserProfile()
        stocks = [self._stock(f"S{i}", score=95 - i) for i in range(4)]
        rec = inspect_personal_interest(profile, stocks)
        scored = apply_personal_fit_scores(stocks, profile, rec, regime_label="Bullish Uptrend")
        self.assertEqual(sum(s.action_signal == "ENTER NOW" for s in scored), 2)

    def test_confirmation_fields_are_causal(self):
        prices = np.linspace(100.0, 200.0, 260)
        df = _make_ohlcv(prices)
        # Final day: strong bullish close above previous high, top of range.
        df.iloc[-1, df.columns.get_loc("Open")] = 199.0
        df.iloc[-1, df.columns.get_loc("Low")] = 198.5
        df.iloc[-1, df.columns.get_loc("High")] = 202.5
        df.iloc[-1, df.columns.get_loc("Close")] = 202.0
        stock, _ = evaluate_stock(StockMeta("CONF", "CONF.NS", "Conf", "Other"), df)
        self.assertTrue(stock.close_above_prev_high)
        self.assertGreaterEqual(stock.close_location_pct, 65.0)
        self.assertTrue(stock.confirmation_candle)
