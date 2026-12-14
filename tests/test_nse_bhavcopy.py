import unittest
from datetime import date

import pandas as pd

from src.nse_bhavcopy import BhavcopySnapshot, apply_bhavcopy_to_frame, parse_bhavcopy_csv


class TestNseBhavcopy(unittest.TestCase):
    def test_parse_and_apply_official_close(self):
        header = "SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE, AVG_PRICE, TTL_TRD_QNTY, TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER\n"
        rows = "".join(
            f"STOCK{i}, EQ, 14-Dec-2026, 100, 101, 105, 99, 102, 102, 101, 1000, 10, 10, 500, 50\n"
            for i in range(600)
        )
        snapshot = parse_bhavcopy_csv(header + rows, date(2026, 12, 14))
        frame = pd.DataFrame(
            {"Open": [98, 100], "High": [102, 104], "Low": [97, 98], "Close": [100, 101], "Volume": [900, 1000]},
            index=pd.to_datetime(["2026-12-11", "2026-12-14"]),
        )
        aligned, applied = apply_bhavcopy_to_frame("STOCK1", frame, snapshot)
        self.assertTrue(applied)
        self.assertEqual(aligned.iloc[-1]["Close"], 102)
        self.assertAlmostEqual(aligned.iloc[0]["Close"], 100 * 102 / 101)

    def test_append_missing_official_day(self):
        snapshot = BhavcopySnapshot(
            trade_date=date(2026, 12, 14),
            rows={"ABDL": {"Open": 824, "High": 836.5, "Low": 812.15, "Close": 816.2, "Volume": 299247, "PrevClose": 819.7, "LastPrice": 817.05}},
        )
        frame = pd.DataFrame(
            {"Open": [825], "High": [836.8], "Low": [814.95], "Close": [819.7], "Volume": [321498]},
            index=pd.to_datetime(["2026-12-11"]),
        )
        aligned, applied = apply_bhavcopy_to_frame("ABDL", frame, snapshot)
        self.assertTrue(applied)
        self.assertEqual(aligned.iloc[-1]["Close"], 816.2)
        self.assertEqual(str(aligned.index[-1].date()), "2026-12-14")


if __name__ == "__main__":
    unittest.main()
