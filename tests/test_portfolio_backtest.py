import unittest
from src.portfolio_backtest import BacktestTrade, summarize_trades

class PortfolioBacktestTests(unittest.TestCase):
    def test_summary(self):
        trades=[
            BacktestTrade('A','X','Trend Pullback','Bullish','2026-01-01','2026-01-02','2026-01-10',100,95,110,115,10,0,'Target 1',100,10,90,1.8,8,True,21),
            BacktestTrade('B','Y','Trend Pullback','Bullish','2026-01-01','2026-01-02','2026-01-08',100,95,110,115,10,0,'stop',-50,10,-60,-1.2,6,False,21),
        ]
        s=summarize_trades(trades)
        self.assertEqual(s['trades'],2)
        self.assertEqual(s['win_rate_pct'],50.0)
        self.assertEqual(s['net_pnl'],30.0)
if __name__=='__main__':unittest.main()

from src.reliability import monte_carlo_trade_sequence
class ReliabilityTests(unittest.TestCase):
    def test_monte_carlo_is_deterministic(self):
        a=monte_carlo_trade_sequence([100,-50,200],simulations=100)
        b=monte_carlo_trade_sequence([100,-50,200],simulations=100)
        self.assertEqual(a,b)
        self.assertEqual(a['trades_per_simulation'],3)
