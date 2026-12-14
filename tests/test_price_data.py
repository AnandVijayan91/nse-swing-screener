import unittest
from unittest.mock import patch

import pandas as pd

from src.screener import _extract_ticker_df, repair_incomplete_close


class TestPriceData(unittest.TestCase):
    def test_incomplete_latest_bar_is_kept_and_repaired(self):
        raw = pd.DataFrame(
            {"Open": [820, 824], "High": [830, 836.5], "Low": [815, 812.15], "Close": [819.7, None], "Volume": [100, 200]},
            index=pd.to_datetime(["2026-12-11", "2026-12-14"]),
        )
        extracted = _extract_ticker_df(raw, "ABDL.NS")
        self.assertEqual(len(extracted), 2)
        with patch("src.screener.yf.Ticker") as ticker:
            ticker.return_value.fast_info.get.return_value = 816.2
            repaired = repair_incomplete_close("ABDL.NS", extracted)
        self.assertEqual(repaired.iloc[-1]["Close"], 816.2)


if __name__ == "__main__":
    unittest.main()
