"""Research-only v4 context layers. Never alters Strategy v3 actions.

All inputs are same-day screened candidates computed from bars up to the
signal close, so annotations are causal. Gates are applied only when a
backtest config explicitly enables them; live UI uses them as context.
"""
from __future__ import annotations
from collections import defaultdict
from statistics import median
from typing import Dict, List

def _pct_rank(values, value):
    if not values: return 50.0
    return round(100.0 * sum(v <= value for v in values) / len(values), 1)

def annotate_research_context(candidates: List) -> Dict:
    """Annotate candidates in-place; return breadth/sector summary."""
    n = len(candidates)
    if not n:
        return {"count":0,"pct_above_sma50":0.0,"pct_above_sma200":0.0,"pct_positive_20d":0.0,"breadth_score":0.0,"sector_leaders":[]}
    pct50 = round(100*sum(bool(getattr(c,'above_sma50',False)) for c in candidates)/n,1)
    pct200 = round(100*sum(bool(getattr(c,'above_sma200',False)) for c in candidates)/n,1)
    pctpos = round(100*sum(float(getattr(c,'ret_20d_pct',0) or 0)>0 for c in candidates)/n,1)
    breadth = round((pct50+pct200+pctpos)/3,1)
    # Multi-horizon RS composite: 60d weighted more (swing horizon).
    composites=[]
    for c in candidates:
        comp = 0.65*float(getattr(c,'rs_60d_pct',0) or 0)+0.35*float(getattr(c,'rs_20d_pct',0) or 0)
        c.research_rs_composite = round(comp,2); composites.append(comp)
    for c in candidates:
        c.research_rs_percentile = _pct_rank(composites, c.research_rs_composite)
        c.research_breadth_score = breadth
    # Sector RS: median composite per sector, percentile across sectors.
    by_sector=defaultdict(list)
    for c in candidates: by_sector[getattr(c,'sector','Other') or 'Other'].append(c.research_rs_composite)
    sector_med={s:median(v) for s,v in by_sector.items()}
    meds=list(sector_med.values())
    for c in candidates:
        sec=getattr(c,'sector','Other') or 'Other'
        c.research_sector_rs = round(sector_med.get(sec,0.0),2)
        c.research_sector_percentile = _pct_rank(meds, sector_med.get(sec,0.0))
    leaders=sorted(sector_med.items(), key=lambda kv: kv[1], reverse=True)[:5]
    return {"count":n,"pct_above_sma50":pct50,"pct_above_sma200":pct200,
            "pct_positive_20d":pctpos,"breadth_score":breadth,
            "sector_leaders":[{"sector":s,"median_rs_composite":round(v,2),
                               "percentile":_pct_rank(meds,v)} for s,v in leaders]}

def research_gate_passes(stock, breadth_score, *, breadth_min=None,
                         sector_percentile_min=None, rs_percentile_min=None):
    """Return (passes, reasons_failed). Defaults = no gate."""
    reasons=[]
    if breadth_min is not None and breadth_score < breadth_min:
        reasons.append(f"breadth {breadth_score:.0f} < {breadth_min:.0f}")
    if sector_percentile_min is not None and getattr(stock,'research_sector_percentile',50) < sector_percentile_min:
        reasons.append(f"sector percentile {getattr(stock,'research_sector_percentile',50):.0f} < {sector_percentile_min:.0f}")
    if rs_percentile_min is not None and getattr(stock,'research_rs_percentile',50) < rs_percentile_min:
        reasons.append(f"RS percentile {getattr(stock,'research_rs_percentile',50):.0f} < {rs_percentile_min:.0f}")
    return (not reasons), reasons

def drawdown_risk_scale(drawdown_pct: float) -> float:
    """Equity-curve throttle: full <4% DD, half 4-8%, quarter >=8% (never full pause: that locks out recovery)."""
    if drawdown_pct >= 8.0: return 0.25
    if drawdown_pct >= 4.0: return 0.5
    return 1.0
