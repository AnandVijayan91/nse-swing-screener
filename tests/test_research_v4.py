import unittest
from types import SimpleNamespace
from src.research_v4 import annotate_research_context, drawdown_risk_scale, research_gate_passes

def stock(sym, sector, rs20, rs60, above50=True, above200=True, ret20=1.0):
    return SimpleNamespace(symbol=sym, sector=sector, rs_20d_pct=rs20, rs_60d_pct=rs60,
        above_sma50=above50, above_sma200=above200, ret_20d_pct=ret20,
        research_rs_composite=0, research_rs_percentile=50, research_sector_rs=0,
        research_sector_percentile=50, research_breadth_score=0)

class ResearchV4Tests(unittest.TestCase):
    def test_breadth_and_percentiles(self):
        stocks=[stock('A','Bank',5,10),stock('B','Bank',1,2),stock('C','Pharma',-2,-4,False,False,-1)]
        out=annotate_research_context(stocks)
        self.assertEqual(out['pct_above_sma50'],66.7)
        self.assertGreater(stocks[0].research_rs_percentile,stocks[2].research_rs_percentile)
        self.assertEqual(out['sector_leaders'][0]['sector'],'Bank')
    def test_gates_default_off_and_on(self):
        s=stock('A','Bank',5,10); annotate_research_context([s])
        self.assertTrue(research_gate_passes(s,10)[0])
        self.assertFalse(research_gate_passes(s,10,breadth_min=50)[0])
    def test_throttle(self):
        self.assertEqual([drawdown_risk_scale(x) for x in (0,4,8)], [1.0,0.5,0.25])
if __name__=='__main__': unittest.main()
