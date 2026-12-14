import unittest

from src.fundamentals import FundamentalSnapshot, _cagr, build_decision_card, score_fundamentals


class TestDecisionCard(unittest.TestCase):
    def test_strong_fundamentals_can_be_buy_candidate(self):
        strong = score_fundamentals(FundamentalSnapshot(
            symbol="STRONG", sector="Technology", pe=24, peg=1.1, price_to_book=5,
            ev_ebitda=16, roe_pct=24, roce_pct=26, operating_margin_pct=24,
            net_margin_pct=18, revenue_growth_pct=18, earnings_growth_pct=24,
            revenue_cagr_pct=18, profit_cagr_pct=25, debt_to_equity=0.1,
            current_ratio=2.2, interest_coverage=12, net_debt_ebitda=-0.5,
            ocf_to_net_income=1.1,
        ))
        self.assertGreaterEqual(strong.fundamental_score, 75)
        self.assertEqual(strong.confidence_pct, 100)
        self.assertEqual(build_decision_card(strong, 82, "ENTER NOW", 12, market_regime="Bullish").action, "BUY CANDIDATE")
        self.assertEqual(build_decision_card(strong, 82, "ENTER NOW", 12, earnings_warning="Results tomorrow").action, "WAIT")

    def test_hard_veto_overrides_technical_score(self):
        weak = score_fundamentals(FundamentalSnapshot(
            symbol="WEAK", sector="Industrials", pe=65, roe_pct=-4,
            operating_margin_pct=2, net_margin_pct=-3, revenue_growth_pct=-15,
            earnings_growth_pct=-40, debt_to_equity=2.6, current_ratio=0.7,
            interest_coverage=0.7, ocf_to_net_income=-0.4,
        ))
        self.assertTrue(weak.vetoes)
        self.assertEqual(build_decision_card(weak, 95, "ENTER NOW", 20).action, "AVOID")


    def test_cagr_keeps_period_count_with_negative_middle_year(self):
        # 25 -> -50 -> 50 -> 100 over 3 intervals is 58.7%, not 100%.
        self.assertAlmostEqual(_cagr([100, -50, 50, 25]), 58.7, places=1)
        self.assertIsNone(_cagr([-10, 50, 25]))

    def test_low_debt_company_is_not_vetoed(self):
        # Yahoo debtToEquity 3.405 for HUL means 0.034x after /100 scaling.
        hul = score_fundamentals(FundamentalSnapshot(
            symbol="HINDUNILVR", sector="Consumer Defensive", debt_to_equity=0.034,
        ))
        self.assertEqual(hul.vetoes, [])


if __name__ == "__main__":
    unittest.main()
