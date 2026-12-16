"""Fundamental analysis and Phase 1 decision-card scoring.

Data comes from Yahoo Finance via yfinance.  The module deliberately exposes
missing-data confidence and hard vetoes instead of hiding weak evidence inside
one opaque score.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import yfinance as yf

from src.nse_universe import to_yf_ticker

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CACHE_FILE = DATA_DIR / "fundamentals_cache.json"
CACHE_TTL_SECONDS = 7 * 24 * 3600
# Bump when parsing/scoring changes so stale cached snapshots are refetched.
CACHE_VERSION = 2


@dataclass
class FundamentalSnapshot:
    symbol: str
    name: str = ""
    sector: str = "Other"
    industry: str = ""
    market_cap_cr: Optional[float] = None
    pe: Optional[float] = None
    forward_pe: Optional[float] = None
    peg: Optional[float] = None
    price_to_book: Optional[float] = None
    ev_ebitda: Optional[float] = None
    dividend_yield_pct: Optional[float] = None
    roe_pct: Optional[float] = None
    roce_pct: Optional[float] = None
    operating_margin_pct: Optional[float] = None
    net_margin_pct: Optional[float] = None
    revenue_growth_pct: Optional[float] = None
    earnings_growth_pct: Optional[float] = None
    revenue_cagr_pct: Optional[float] = None
    profit_cagr_pct: Optional[float] = None
    debt_to_equity: Optional[float] = None
    current_ratio: Optional[float] = None
    interest_coverage: Optional[float] = None
    net_debt_ebitda: Optional[float] = None
    ocf_to_net_income: Optional[float] = None
    free_cash_flow_cr: Optional[float] = None
    promoter_holding_pct: Optional[float] = None
    quality_score: float = 0.0
    growth_score: float = 0.0
    safety_score: float = 0.0
    valuation_score: float = 0.0
    fundamental_score: float = 0.0
    confidence_pct: float = 0.0
    strengths: List[str] = field(default_factory=list)
    concerns: List[str] = field(default_factory=list)
    vetoes: List[str] = field(default_factory=list)
    source: str = "Yahoo Finance (yfinance)"
    fetched_at: str = ""


@dataclass
class DecisionCard:
    action: str
    decision_score: float
    technical_score: float
    fundamental_score: float
    liquidity_score: float
    confidence_pct: float
    reasons: List[str] = field(default_factory=list)
    vetoes: List[str] = field(default_factory=list)


def _num(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) or math.isinf(number) else number


def _pct(value: Any) -> Optional[float]:
    number = _num(value)
    return None if number is None else number * 100.0


def _score(value: Optional[float], points: List[tuple[float, float]]) -> Optional[float]:
    """Piecewise-linear score from sorted (metric, score) points."""
    if value is None:
        return None
    if value <= points[0][0]:
        return points[0][1]
    if value >= points[-1][0]:
        return points[-1][1]
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        if x1 <= value <= x2:
            return y1 + (y2 - y1) * ((value - x1) / max(x2 - x1, 1e-9))
    return None


def _average(values: List[Optional[float]]) -> tuple[float, int]:
    present = [v for v in values if v is not None]
    return (sum(present) / len(present) if present else 0.0, len(present))


def _series_values(frame: Any, names: List[str]) -> List[float]:
    if frame is None or getattr(frame, "empty", True):
        return []
    for name in names:
        if name in frame.index:
            values = [_num(v) for v in frame.loc[name].tolist()]
            return [v for v in values if v is not None]
    return []


def _cagr(values: List[float]) -> Optional[float]:
    """CAGR from newest-first annual values, using up to three intervals.

    Positions matter: a negative or missing middle year must not compress
    the period count, so only the endpoints are required to be positive.
    """
    if len(values) < 2:
        return None
    periods = min(3, len(values) - 1)
    newest, oldest = values[0], values[periods]
    if newest <= 0 or oldest <= 0:
        return None
    return ((newest / oldest) ** (1.0 / periods) - 1.0) * 100.0


def _is_financial(sector: str, industry: str) -> bool:
    text = f"{sector} {industry}".lower()
    return any(word in text for word in ("financial", "bank", "insurance", "capital markets"))


def score_fundamentals(s: FundamentalSnapshot) -> FundamentalSnapshot:
    financial = _is_financial(s.sector, s.industry)

    quality, quality_n = _average([
        _score(s.roe_pct, [(-5, 0), (0, 20), (8, 45), (15, 70), (22, 88), (30, 100)]),
        _score(s.roce_pct, [(-5, 0), (0, 20), (8, 45), (15, 72), (22, 90), (30, 100)]),
        _score(s.operating_margin_pct, [(-5, 0), (0, 25), (8, 50), (15, 72), (25, 90), (35, 100)]),
        _score(s.net_margin_pct, [(-5, 0), (0, 25), (5, 50), (10, 72), (18, 90), (25, 100)]),
        _score(s.ocf_to_net_income, [(-0.5, 0), (0, 20), (0.5, 50), (0.8, 75), (1.0, 90), (1.3, 100)]),
    ])
    growth, growth_n = _average([
        _score(s.revenue_cagr_pct, [(-10, 0), (0, 30), (8, 55), (15, 78), (25, 95), (35, 100)]),
        _score(s.profit_cagr_pct, [(-20, 0), (0, 30), (10, 58), (20, 82), (35, 98), (50, 100)]),
        _score(s.revenue_growth_pct, [(-20, 0), (0, 35), (10, 65), (20, 88), (30, 100)]),
        _score(s.earnings_growth_pct, [(-30, 0), (0, 35), (15, 70), (30, 92), (50, 100)]),
    ])
    safety_parts = [] if financial else [
        _score(s.interest_coverage, [(0, 0), (1, 15), (2, 45), (4, 75), (8, 95), (12, 100)]),
    ]
    if not financial:
        safety_parts.extend([
            _score(s.debt_to_equity, [(0, 100), (0.3, 92), (0.7, 75), (1.2, 50), (2, 25), (3, 0)]),
            _score(s.current_ratio, [(0.5, 0), (0.8, 30), (1.2, 65), (1.8, 88), (2.5, 100)]),
            _score(s.net_debt_ebitda, [(-1, 100), (0, 95), (1, 82), (2.5, 60), (4, 35), (6, 0)]),
        ])
    safety, safety_n = _average(safety_parts)
    valuation, valuation_n = _average([
        _score(s.pe, [(5, 95), (12, 88), (20, 72), (30, 52), (45, 32), (70, 12), (100, 0)]),
        _score(s.peg, [(0.5, 95), (1, 85), (1.5, 68), (2.5, 42), (4, 15), (6, 0)]),
        None if financial else _score(s.ev_ebitda, [(4, 95), (8, 85), (12, 68), (18, 45), (28, 20), (40, 0)]),
        _score(s.price_to_book, [(0.5, 92), (1.5, 82), (3, 65), (6, 42), (10, 20), (15, 0)]),
    ])

    s.quality_score = round(quality, 1)
    s.growth_score = round(growth, 1)
    s.safety_score = round(safety, 1)
    s.valuation_score = round(valuation, 1)
    weighted = [
        (quality, quality_n, 0.35),
        (growth, growth_n, 0.30),
        (safety, safety_n, 0.20),
        (valuation, valuation_n, 0.15),
    ]
    available_weight = sum(weight for _, count, weight in weighted if count)
    s.fundamental_score = round(
        sum(score * weight for score, count, weight in weighted if count) / available_weight
        if available_weight else 0.0,
        1,
    )
    expected = 5 + 4 + (0 if financial else 4) + (3 if financial else 4)
    present = quality_n + growth_n + safety_n + valuation_n
    s.confidence_pct = round(min(100.0, present / expected * 100.0), 1)

    s.strengths, s.concerns, s.vetoes = [], [], []
    if (s.roe_pct or 0) >= 18:
        s.strengths.append(f"Strong ROE ({s.roe_pct:.1f}%)")
    if (s.roce_pct or 0) >= 18:
        s.strengths.append(f"Strong ROCE ({s.roce_pct:.1f}%)")
    if (s.revenue_cagr_pct or 0) >= 15:
        s.strengths.append(f"Revenue CAGR {s.revenue_cagr_pct:.1f}%")
    if (s.profit_cagr_pct or 0) >= 20:
        s.strengths.append(f"Profit CAGR {s.profit_cagr_pct:.1f}%")
    if (s.ocf_to_net_income or 0) >= 0.9:
        s.strengths.append("Operating cash flow supports reported profit")
    if not financial and s.debt_to_equity is not None and s.debt_to_equity <= 0.4:
        s.strengths.append(f"Low debt/equity ({s.debt_to_equity:.2f})")

    if s.roe_pct is not None and s.roe_pct < 0:
        s.vetoes.append("Negative ROE")
    if s.net_margin_pct is not None and s.net_margin_pct < 0:
        s.concerns.append(f"Negative net margin ({s.net_margin_pct:.1f}%)")
    if s.ocf_to_net_income is not None and s.ocf_to_net_income < 0:
        s.vetoes.append("Operating cash flow is negative relative to profit")
    elif s.ocf_to_net_income is not None and s.ocf_to_net_income < 0.4:
        s.concerns.append("Weak cash conversion of reported profit")
    if not financial and s.debt_to_equity is not None:
        if s.debt_to_equity > 2:
            s.vetoes.append(f"Very high debt/equity ({s.debt_to_equity:.2f})")
        elif s.debt_to_equity > 1.2:
            s.concerns.append(f"Elevated debt/equity ({s.debt_to_equity:.2f})")
    if not financial and s.interest_coverage is not None:
        if s.interest_coverage < 1:
            s.vetoes.append(f"Interest coverage below 1x ({s.interest_coverage:.2f}x)")
        elif s.interest_coverage < 2:
            s.concerns.append(f"Weak interest coverage ({s.interest_coverage:.2f}x)")
    if s.revenue_growth_pct is not None and s.revenue_growth_pct < -10:
        s.concerns.append(f"Revenue declining ({s.revenue_growth_pct:.1f}%)")
    if s.earnings_growth_pct is not None and s.earnings_growth_pct < -25:
        s.concerns.append(f"Earnings declining sharply ({s.earnings_growth_pct:.1f}%)")
    if s.pe is not None and s.pe > 70 and (s.profit_cagr_pct or 0) < 20:
        s.concerns.append(f"Very high PE ({s.pe:.1f}) without matching profit growth")
    if s.confidence_pct < 40:
        s.concerns.append("Fundamental data is incomplete; treat the score as low confidence")
    return s


def _load_cache() -> Dict[str, Any]:
    try:
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_cache(cache: Dict[str, Any]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_FILE.write_text(json.dumps(cache, indent=2), encoding="utf-8")


def fetch_fundamentals(symbol: str, force_refresh: bool = False) -> FundamentalSnapshot:
    clean = symbol.strip().upper().replace(".NS", "")
    cache = _load_cache()
    entry = cache.get(clean)
    if not force_refresh and entry and entry.get("version") == CACHE_VERSION and time.time() - entry.get("cached_at", 0) < CACHE_TTL_SECONDS:
        return FundamentalSnapshot(**entry["snapshot"])

    ticker = yf.Ticker(to_yf_ticker(clean))
    info = ticker.info or {}
    financials = ticker.financials
    balance = ticker.balance_sheet
    cashflow = ticker.cashflow

    revenue = _series_values(financials, ["Total Revenue", "Operating Revenue"])
    profit = _series_values(financials, ["Net Income", "Net Income Common Stockholders"])
    ebit = _series_values(financials, ["EBIT", "Operating Income"])
    interest = _series_values(financials, ["Interest Expense", "Interest Expense Non Operating"])
    ocf = _series_values(cashflow, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"])
    total_assets = _series_values(balance, ["Total Assets"])
    current_liabilities = _series_values(balance, ["Current Liabilities", "Total Current Liabilities"])

    # Yahoo reports debtToEquity as a percentage (e.g. HUL 3.405 = 0.034x,
    # Reliance 44.325 = 0.44x), so always scale it down. A threshold-based
    # conversion wrongly vetoed near debt-free companies as highly levered.
    debt_to_equity = _num(info.get("debtToEquity"))
    if debt_to_equity is not None:
        debt_to_equity /= 100.0

    roce = None
    if ebit and total_assets and current_liabilities:
        capital_employed = total_assets[0] - current_liabilities[0]
        if capital_employed > 0:
            roce = ebit[0] / capital_employed * 100.0
    interest_coverage = None
    if ebit and interest and interest[0]:
        interest_coverage = ebit[0] / abs(interest[0])
    ocf_ratio = None
    if ocf and profit and profit[0]:
        ocf_ratio = ocf[0] / profit[0]
    total_debt = _num(info.get("totalDebt"))
    total_cash = _num(info.get("totalCash"))
    ebitda = _num(info.get("ebitda"))
    net_debt_ebitda = None
    if total_debt is not None and total_cash is not None and ebitda:
        net_debt_ebitda = (total_debt - total_cash) / ebitda

    snapshot = FundamentalSnapshot(
        symbol=clean,
        name=str(info.get("longName") or info.get("shortName") or clean),
        sector=str(info.get("sector") or "Other"),
        industry=str(info.get("industry") or ""),
        market_cap_cr=(_num(info.get("marketCap")) or 0) / 1e7 or None,
        pe=_num(info.get("trailingPE")),
        forward_pe=_num(info.get("forwardPE")),
        peg=_num(info.get("pegRatio")),
        price_to_book=_num(info.get("priceToBook")),
        ev_ebitda=_num(info.get("enterpriseToEbitda")),
        # Yahoo reports dividendYield already in percent (e.g. TCS 1.81,
        # Nestle India 0.93); do not multiply sub-1% yields by 100.
        dividend_yield_pct=_num(info.get("dividendYield")),
        roe_pct=_pct(info.get("returnOnEquity")),
        roce_pct=roce,
        operating_margin_pct=_pct(info.get("operatingMargins")),
        net_margin_pct=_pct(info.get("profitMargins")),
        revenue_growth_pct=_pct(info.get("revenueGrowth")),
        earnings_growth_pct=_pct(info.get("earningsGrowth")),
        revenue_cagr_pct=_cagr(revenue),
        profit_cagr_pct=_cagr(profit),
        debt_to_equity=debt_to_equity,
        current_ratio=_num(info.get("currentRatio")),
        interest_coverage=interest_coverage,
        net_debt_ebitda=net_debt_ebitda,
        ocf_to_net_income=ocf_ratio,
        free_cash_flow_cr=(_num(info.get("freeCashflow")) or 0) / 1e7 or None,
        promoter_holding_pct=_pct(info.get("heldPercentInsiders")),
        fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    score_fundamentals(snapshot)
    cache[clean] = {"cached_at": time.time(), "version": CACHE_VERSION, "snapshot": asdict(snapshot)}
    _save_cache(cache)
    return snapshot


def build_decision_card(
    fundamental: FundamentalSnapshot,
    technical_score: float,
    action_signal: str,
    avg_turnover_cr: float,
    earnings_warning: str = "",
    market_regime: str = "",
) -> DecisionCard:
    liquidity = _score(avg_turnover_cr, [(0.1, 0), (0.5, 30), (2, 60), (5, 82), (15, 96), (30, 100)]) or 0.0
    decision = (
        technical_score * 0.45
        + fundamental.fundamental_score * 0.40
        + liquidity * 0.15
    )
    reasons: List[str] = []
    vetoes = list(fundamental.vetoes)
    if avg_turnover_cr < 0.5:
        vetoes.append(f"Low average turnover (₹{avg_turnover_cr:.2f} Cr/day)")
    if earnings_warning:
        reasons.append(f"Event risk: {earnings_warning}")
    if "Bearish" in market_regime or "Cautious" in market_regime:
        decision -= 8
        reasons.append(f"Market regime is cautious ({market_regime}); reduce size or wait")
    elif "Bullish" in market_regime:
        decision += 3
        reasons.append("Market regime supports long swing trades")

    if vetoes or fundamental.confidence_pct < 35:
        action = "AVOID"
        if fundamental.confidence_pct < 35:
            reasons.append("Insufficient fundamental evidence")
    elif earnings_warning:
        action = "WAIT"
    elif decision >= 70 and technical_score >= 65 and fundamental.fundamental_score >= 60:
        action = "BUY CANDIDATE"
    elif decision >= 55:
        action = "WATCH"
    else:
        action = "WAIT"

    if action_signal and action == "BUY CANDIDATE" and "ENTER" not in action_signal.upper():
        action = "WATCH"
        reasons.append(f"Technical action is {action_signal}, not an immediate entry")

    # The headline score must not contradict the final action.  A vetoed
    # stock cannot display a 90+ decision score beside AVOID.
    score_cap = {"AVOID": 49.0, "WAIT": 69.0, "WATCH": 74.0}.get(action)
    if score_cap is not None and decision > score_cap:
        decision = score_cap
        reasons.append(f"Decision score capped at {score_cap:.0f} because the final action is {action}")
    reasons.extend(fundamental.strengths[:3])
    reasons.extend(fundamental.concerns[:3])
    return DecisionCard(
        action=action,
        decision_score=round(max(0.0, min(100.0, decision)), 1),
        technical_score=round(technical_score, 1),
        fundamental_score=fundamental.fundamental_score,
        liquidity_score=round(liquidity, 1),
        confidence_pct=fundamental.confidence_pct,
        reasons=reasons,
        vetoes=vetoes,
    )
