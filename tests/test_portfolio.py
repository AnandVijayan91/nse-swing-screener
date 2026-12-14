import unittest

from src.portfolio import PortfolioPosition, assess_candidate, parse_manual_holdings, summarize_portfolio


class TestPortfolioRisk(unittest.TestCase):
    def test_summary_flags_sector_and_total_risk(self):
        positions = [
            PortfolioPosition("HDFCBANK", "Financial Services", 100, 900, 1000, 850),
            PortfolioPosition("ICICIBANK", "Financial Services", 100, 900, 1000, 850),
        ]
        summary = summarize_portfolio(positions, capital=200000, risk_per_trade_pct=1.5)
        self.assertEqual(summary.invested_value, 200000)
        self.assertEqual(summary.open_risk, 30000)
        self.assertEqual(summary.largest_sector_pct, 100)
        self.assertEqual(summary.safety_status, "Too risky")
        self.assertTrue(summary.warnings)

    def test_candidate_quantity_is_reduced_by_sector_and_risk(self):
        positions = [PortfolioPosition("HDFCBANK", "Financial Services", 60, 900, 1000, 950)]
        summary = summarize_portfolio(positions, capital=200000, risk_per_trade_pct=1.5)
        fit = assess_candidate(summary, "ICICIBANK", "Financial Services", 1000, 950, 50, 20)
        # Sector room is ₹10,000 (35% of ₹2L minus ₹60,000), so only 10 shares.
        self.assertEqual(fit.status, "Buy fewer shares")
        self.assertEqual(fit.safer_quantity, 10)

    def test_candidate_can_fit(self):
        summary = summarize_portfolio([], capital=200000, risk_per_trade_pct=1.5)
        fit = assess_candidate(summary, "TCS", "Technology", 3000, 2850, 10, 20)
        self.assertEqual(fit.status, "Fits your portfolio")
        self.assertEqual(fit.safer_quantity, 10)


    def test_parse_manual_holdings(self):
        rows = parse_manual_holdings("Symbol, Quantity, Average Price\nRELIANCE, 20, 2850, 2600\nTCS 10 3900\nBADLINE")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["symbol"], "RELIANCE")
        self.assertEqual(rows[0]["stop_loss"], 2600)
        self.assertEqual(rows[1]["quantity"], 10)


if __name__ == "__main__":
    unittest.main()
