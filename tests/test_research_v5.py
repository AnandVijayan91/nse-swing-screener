import unittest
from types import SimpleNamespace
import pandas as pd
from src.research_v5 import annotate_early_entry

def frame(close=100.0, extended=False):
    n=80
    closes=[90+i*(close-90)/(n-1) for i in range(n)]
    if extended:
        closes[-5:]=[96,98,100,103,106]
    idx=pd.bdate_range('2026-01-01',periods=n)
    return pd.DataFrame({'Open':closes,'High':[c*1.005 for c in closes],
        'Low':[c*0.995 for c in closes],'Close':closes,
        'Volume':[1000]*75+[700]*5,
        'RS_20D_Pct':[i/10 for i in range(n)],'RS_60D_Pct':[i/20 for i in range(n)],
        'ATR_Pct':[2.0]*n},index=idx)

def stock(close=100.0, ema=98.0, rsi=60.0):
    return SimpleNamespace(symbol='A',yf_ticker='A.NS',close=close,ema_20=ema,rsi_14=rsi,
        pct_from_52w_high=-2.0,contraction_ratio=0.5,bb_width_pct=7.0,rel_volume=1.0,
        research_rs_percentile=80,rs_20d_pct=3.0,ret_5d_pct=2.0,above_ema20=True,
        above_sma50=True,above_sma200=True,turnover_cr=100.0,confirmation_candle=True)

class ResearchV5Tests(unittest.TestCase):
    def test_near_breakout_trigger(self):
        s=stock(); out=annotate_early_entry([s],{'A':frame()})
        self.assertEqual(s.research_v5_stage,'Near breakout')
        self.assertTrue(s.research_v5_trigger)
        self.assertEqual(out['triggers'],1)
    def test_extended_do_not_chase(self):
        s=stock(close=106,ema=98,rsi=74); annotate_early_entry([s],{'A':frame(106,True)})
        self.assertEqual(s.research_v5_stage,'Extended — do not chase')
        self.assertFalse(s.research_v5_trigger)
    def test_missing_frame_fails_closed(self):
        s=stock(); s.above_sma50=False; annotate_early_entry([s],{})
        self.assertFalse(s.research_v5_trigger)
if __name__=='__main__': unittest.main()
