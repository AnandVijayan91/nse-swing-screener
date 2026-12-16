import unittest

from src.trade_manager import (
    annualised_return_pct,
    assess_open_trade,
    benchmark_summary,
    estimate_holding_plan,
)


class TestTradeManager(unittest.TestCase):
    def test_holding_plan_fits_six_month_maximum(self):
        plan = estimate_holding_plan(
            entry_price=818,
            target_1=880,
            target_2=911,
            atr_pct=4.0,
            setup_type="Trend Pullback",
            setup_score=94,
            rs_60d_pct=20,
            above_sma50=True,
            above_sma200=True,
            regime_label="Bullish",
            preferred_horizon="1-3 Weeks",
            max_holding_days=180,
        )
        assert plan.fits_profile
        assert plan.target_1_low_days <= plan.target_1_high_days
        assert plan.target_2_high_days >= plan.target_1_high_days
        assert plan.checkpoint_days
        assert plan.time_stop_days <= 180


    def test_holding_plan_rejects_target_beyond_user_maximum(self):
        plan = estimate_holding_plan(
            entry_price=100,
            target_1=160,
            target_2=190,
            atr_pct=0.5,
            setup_type="Trend Pullback",
            setup_score=50,
            rs_60d_pct=-5,
            preferred_horizon="1-3 Weeks",
            max_holding_days=30,
        )
        assert not plan.fits_profile
        assert "maximum" in plan.fit_text.lower()


    def test_open_trade_exit_at_stop_and_book_at_target(self):
        stopped = assess_open_trade(
            entry_price=818, current_price=787, stop_loss=787,
            target_price=880, quantity=3, days_held=5,
        )
        assert stopped.status == "Thesis broken"
        assert stopped.action == "Exit"

        target = assess_open_trade(
            entry_price=818, current_price=880, stop_loss=787,
            target_price=880, quantity=3, days_held=15,
            above_ema20=True, above_sma50=True,
        )
        assert target.status == "Target reached"
        assert target.action == "Book partial profit"
        assert target.r_multiple == 2.0


    def test_open_trade_time_stop_reduces_slow_loser(self):
        assessment = assess_open_trade(
            entry_price=100, current_price=98, stop_loss=92,
            target_price=116, quantity=10, days_held=40,
            expected_target_days=21, max_holding_days=180,
        )
        assert assessment.status == "Not working"
        assert assessment.action == "Reduce"


    def test_benchmark_compares_inflation_fd_and_target(self):
        summary = benchmark_summary(
            capital=200000,
            realised_pnl=15000,
            unrealised_net_pnl=5000,
            inflation_pct=6.17,
            fd_rate_pct=6.25,
            annual_target_pct=11,
            tax_rate_pct=20,
            elapsed_days=365,
        )
        assert summary.inflation_amount == 12340
        assert summary.fd_amount == 12500
        assert summary.target_amount == 22000
        assert summary.estimated_tax == 4000
        assert summary.net_pnl == 16000
        assert summary.verdict == "Ahead of inflation/FD pace, behind target"


    def test_annualised_return_uses_time(self):
        assert annualised_return_pct(1000, 10000, 365) == 10.0
        assert annualised_return_pct(1000, 10000, 182) > 20


if __name__ == "__main__":
    unittest.main()
