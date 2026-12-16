"""Phase 4 trade manager, holding-period plans, and benchmark tracking.

The estimates in this module are planning aids, not predictions.  Holding
periods are ranges derived from target distance, normal movement (ATR),
setup type, trend/relative strength, and the user's own maximum holding
period.  Every plan therefore includes review checkpoints and a time stop.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import List, Optional

from src.charges import calculate_groww_delivery_charges


PREFERRED_HORIZONS = [
    "3-7 Days",
    "1-3 Weeks",
    "3-8 Weeks",
    "1-3 Months",
    "3-6 Months",
    "6-12 Months",
]

MAX_HOLDING_OPTIONS = {
    "1 month": 30,
    "3 months": 90,
    "6 months": 180,
    "1 year": 365,
}


def horizon_max_days(horizon: str) -> int:
    return {
        "3-7 Days": 7,
        "1-3 Weeks": 21,
        "3-8 Weeks": 56,
        "1-3 Months": 90,
        "3-6 Months": 180,
        "6-12 Months": 365,
    }.get(horizon, 21)


def format_day_range(low_days: int, high_days: int) -> str:
    """Format calendar-day ranges in plain language."""
    low_days = max(1, int(low_days))
    high_days = max(low_days, int(high_days))
    if high_days <= 14:
        return f"{low_days}–{high_days} days"
    if high_days <= 70:
        return f"{max(1, round(low_days / 7))}–{max(1, round(high_days / 7))} weeks"
    if high_days <= 365:
        low_months = max(1, round(low_days / 30))
        high_months = max(low_months, round(high_days / 30))
        return f"{low_months}–{high_months} months"
    return f"{low_days}–{high_days} days"


@dataclass
class HoldingPlan:
    target_1_low_days: int
    target_1_high_days: int
    target_2_low_days: int
    target_2_high_days: int
    target_1_text: str
    target_2_text: str
    checkpoint_days: List[int]
    time_stop_days: int
    fits_profile: bool
    fit_text: str
    confidence: str
    reasons: List[str] = field(default_factory=list)
    action_if_not_achieved: str = ""


def _expected_daily_drift_pct(
    atr_pct: float,
    setup_type: str,
    setup_score: float,
    rs_60d_pct: float,
    above_sma50: bool,
    above_sma200: bool,
    regime_label: str,
) -> float:
    # ATR is movement, not directional progress.  Only a fraction normally
    # becomes progress toward a target; strong trends convert more of it.
    efficiency = 0.10
    if "Breakout" in setup_type:
        efficiency += 0.04
    elif "Pullback" in setup_type:
        efficiency += 0.025
    elif "Mean Reversion" in setup_type:
        efficiency += 0.015
    if setup_score >= 85:
        efficiency += 0.025
    elif setup_score < 60:
        efficiency -= 0.02
    if rs_60d_pct >= 10:
        efficiency += 0.025
    elif rs_60d_pct < 0:
        efficiency -= 0.02
    if above_sma50 and above_sma200:
        efficiency += 0.02
    elif not above_sma200:
        efficiency -= 0.02
    if "Bullish" in regime_label:
        efficiency += 0.015
    elif "Bearish" in regime_label or "Cautious" in regime_label:
        efficiency -= 0.025
    efficiency = min(0.24, max(0.035, efficiency))
    return max(0.03, max(0.2, atr_pct) * efficiency)


def _range_for_target(entry: float, target: float, drift_pct: float, minimum_days: int) -> tuple[int, int]:
    if entry <= 0 or target <= entry:
        return minimum_days, minimum_days
    distance_pct = (target - entry) / entry * 100.0
    # Convert trading-day progress to calendar days (about 5 trading days/week).
    central_calendar_days = distance_pct / drift_pct * 7.0 / 5.0
    low = max(minimum_days, int(math.floor(central_calendar_days * 0.70)))
    high = max(low + 2, int(math.ceil(central_calendar_days * 1.55)))
    return low, high


def estimate_holding_plan(
    *,
    entry_price: float,
    target_1: float,
    target_2: float,
    atr_pct: float,
    setup_type: str = "",
    setup_score: float = 0.0,
    rs_60d_pct: float = 0.0,
    above_sma50: bool = False,
    above_sma200: bool = False,
    regime_label: str = "",
    preferred_horizon: str = "1-3 Weeks",
    max_holding_days: int = 180,
    allow_extension: bool = True,
) -> HoldingPlan:
    max_holding_days = max(7, int(max_holding_days or 180))
    drift = _expected_daily_drift_pct(
        atr_pct, setup_type, setup_score, rs_60d_pct,
        above_sma50, above_sma200, regime_label,
    )
    minimum = 3 if "Mean Reversion" in setup_type else 5
    t1_low, t1_high = _range_for_target(entry_price, target_1, drift, minimum)
    t2_low, t2_high = _range_for_target(entry_price, target_2, drift, t1_low + 3)
    t2_low = max(t2_low, t1_low)
    t2_high = max(t2_high, t1_high)

    preferred_max = horizon_max_days(preferred_horizon)
    fits = t1_low <= max_holding_days
    if not fits:
        fit_text = (
            f"Not suitable for your maximum holding period of {max_holding_days} days; "
            "even the early end of the Target 1 estimate is beyond it."
        )
    elif t1_high <= preferred_max:
        fit_text = f"Fits your preferred {preferred_horizon} holding period."
    elif t1_high <= max_holding_days:
        fit_text = (
            f"Longer than your preferred {preferred_horizon}, but within your "
            f"maximum holding period of {max_holding_days} days."
        )
    else:
        fit_text = (
            f"Target 1 may take longer than your maximum {max_holding_days} days. "
            "Use a nearer target, reduce size, or skip it."
        )
        fits = False

    checkpoint_candidates = [
        max(3, round(t1_low * 0.5)),
        t1_low,
        t1_high,
        round((t1_high + min(t2_high, max_holding_days)) / 2),
        min(t2_high, max_holding_days),
    ]
    checkpoints: List[int] = []
    for day in checkpoint_candidates:
        day = int(day)
        if 0 < day <= max_holding_days and day not in checkpoints:
            checkpoints.append(day)
    if not checkpoints:
        checkpoints = [min(max_holding_days, max(7, t1_low))]

    # Time stop is earlier than the hard maximum: if no progress by the
    # upper Target-1 estimate, capital should be reviewed rather than trapped.
    time_stop = min(max_holding_days, max(checkpoints[0], t1_high))

    reasons = [
        f"Target distance and normal daily movement ({atr_pct:.1f}% ATR) were used; this is a range, not a promised date.",
    ]
    if above_sma50 and above_sma200:
        reasons.append("Price is above its 50-day and 200-day averages, supporting a shorter estimate.")
    elif not above_sma200:
        reasons.append("Price is below its 200-day average, so the estimate is deliberately cautious.")
    if rs_60d_pct >= 10:
        reasons.append("Strong 60-day relative strength supports faster progress.")
    elif rs_60d_pct < 0:
        reasons.append("Weak relative strength can make the target take longer.")
    if "Bearish" in regime_label or "Cautious" in regime_label:
        reasons.append("The market regime is defensive, so progress may be slower.")

    confidence = "Medium"
    if setup_score >= 85 and above_sma50 and above_sma200 and rs_60d_pct > 0:
        confidence = "Medium-high"
    elif setup_score < 60 or not above_sma200 or rs_60d_pct < -5:
        confidence = "Low-medium"

    if allow_extension:
        action = (
            "At the time stop, hold only if trend, relative strength, fundamentals, and events remain healthy "
            "and the remaining expected return still beats FD/inflation. Otherwise reduce or exit and free the capital."
        )
    else:
        action = (
            "Extension is off in your settings. At the time stop, reduce or exit if Target 1 has not been achieved, "
            "unless you deliberately create a new plan."
        )

    return HoldingPlan(
        target_1_low_days=t1_low,
        target_1_high_days=t1_high,
        target_2_low_days=t2_low,
        target_2_high_days=t2_high,
        target_1_text=format_day_range(t1_low, t1_high),
        target_2_text=format_day_range(t2_low, t2_high),
        checkpoint_days=checkpoints,
        time_stop_days=time_stop,
        fits_profile=fits,
        fit_text=fit_text,
        confidence=confidence,
        reasons=reasons,
        action_if_not_achieved=action,
    )


@dataclass
class TradeAssessment:
    status: str
    action: str
    reasons: List[str]
    pnl_pct: float
    net_pnl: float
    r_multiple: Optional[float]
    distance_to_stop_pct: Optional[float]
    distance_to_target_pct: Optional[float]
    days_held: int
    next_review_day: Optional[int]
    trailing_stop: Optional[float]


def assess_open_trade(
    *,
    entry_price: float,
    current_price: float,
    stop_loss: float = 0.0,
    target_price: float = 0.0,
    quantity: int = 0,
    days_held: int = 0,
    max_holding_days: int = 180,
    expected_target_days: int = 21,
    allow_extension: bool = True,
    above_ema20: bool = False,
    above_sma50: bool = False,
    rsi_14: float = 50.0,
    atr_14: float = 0.0,
    ema_20: float = 0.0,
) -> TradeAssessment:
    entry = max(0.0, entry_price)
    current = max(0.0, current_price)
    pnl_pct = (current - entry) / entry * 100.0 if entry and current else 0.0
    net_pnl = (
        calculate_groww_delivery_charges(entry, current, quantity).net_pnl
        if entry and current and quantity > 0 else 0.0
    )
    risk_per_share = entry - stop_loss if entry and stop_loss and stop_loss < entry else 0.0
    r_multiple = (current - entry) / risk_per_share if risk_per_share and current else None
    distance_stop = (current - stop_loss) / current * 100.0 if current and stop_loss else None
    distance_target = (target_price - current) / current * 100.0 if current and target_price else None

    checkpoints = sorted({max(3, expected_target_days // 2), expected_target_days,
                          min(max_holding_days, int(expected_target_days * 1.5)), max_holding_days})
    next_review = next((day for day in checkpoints if day > days_held), None)

    trailing = None
    if current > entry and atr_14 > 0:
        candidates = [current - 2.0 * atr_14]
        if ema_20 > 0:
            candidates.append(ema_20)
        if quantity > 0:
            candidates.append(calculate_groww_delivery_charges(entry, current, quantity).breakeven_price)
        trailing = max(candidates)
        if stop_loss:
            trailing = max(trailing, stop_loss)
        if trailing >= current:
            trailing = None

    reasons: List[str] = []
    if not current or not entry:
        status, action = "Review urgently", "Review urgently"
        reasons.append("Current or entry price is missing, so the plan cannot be judged safely.")
    elif stop_loss and current <= stop_loss:
        status, action = "Thesis broken", "Exit"
        reasons.append("Price is at or below the planned stop loss.")
    elif target_price and current >= target_price:
        status, action = "Target reached", "Book partial profit"
        reasons.append("Target has been reached; book profit or use a predefined trailing-stop plan.")
    elif days_held >= max_holding_days:
        if allow_extension and above_ema20 and above_sma50 and pnl_pct > 0:
            status, action = "Slow but still valid", "Review urgently"
            reasons.append("Maximum holding period is reached. Extend only with a new written plan and fresh risk check.")
        else:
            status, action = "Not working", "Exit"
            reasons.append("Maximum holding period is reached without reaching target.")
    elif days_held >= expected_target_days and pnl_pct <= 0:
        status, action = "Not working", "Reduce"
        reasons.append("Expected target time has passed and the trade is not in profit; free capital unless a fresh review strongly supports holding.")
    elif days_held >= expected_target_days and not (above_ema20 and above_sma50):
        status, action = "Slow but still valid", "Reduce"
        reasons.append("Progress is slower than planned and trend support is weakening.")
    elif r_multiple is not None and r_multiple >= 2:
        status, action = "On track", "Book partial profit"
        reasons.append("Trade is at or above 2R; protect part of the profit and consider trailing the rest.")
    elif r_multiple is not None and r_multiple >= 1 and trailing and stop_loss and trailing > stop_loss:
        status, action = "On track", "Move stop loss"
        reasons.append("Trade is above 1R; consider moving stop loss toward breakeven/trailing level.")
    elif rsi_14 >= 75 and pnl_pct > 0:
        status, action = "On track", "Book partial profit"
        reasons.append("RSI is very high; booking some profit can reduce reversal risk.")
    elif above_ema20 and above_sma50:
        status, action = "On track", "Hold"
        reasons.append("Price remains above the 20 EMA and 50-day average.")
    elif pnl_pct < 0 and not above_sma50:
        status, action = "Slow but still valid", "Review urgently"
        reasons.append("Trade is in loss and below the 50-day average; check whether the original reason remains valid.")
    else:
        status, action = "Slow but still valid", "Hold"
        reasons.append("No exit trigger yet, but progress should be checked at the next review point.")

    if not stop_loss:
        reasons.append("No stop loss is recorded, so maximum loss is unknown.")
    if next_review is not None:
        reasons.append(f"Next time review: day {next_review} of the holding period.")

    return TradeAssessment(
        status=status,
        action=action,
        reasons=reasons,
        pnl_pct=round(pnl_pct, 2),
        net_pnl=round(net_pnl, 2),
        r_multiple=round(r_multiple, 2) if r_multiple is not None else None,
        distance_to_stop_pct=round(distance_stop, 2) if distance_stop is not None else None,
        distance_to_target_pct=round(distance_target, 2) if distance_target is not None else None,
        days_held=max(0, int(days_held)),
        next_review_day=next_review,
        trailing_stop=round(trailing, 2) if trailing else None,
    )


@dataclass
class BenchmarkSummary:
    capital: float
    realised_pnl: float
    unrealised_net_pnl: float
    gross_pnl: float
    estimated_tax: float
    net_pnl: float
    net_return_pct: float
    inflation_amount: float
    fd_amount: float
    target_amount: float
    elapsed_days: int
    annualised_return_pct: Optional[float]
    verdict: str


def benchmark_summary(
    *,
    capital: float,
    realised_pnl: float = 0.0,
    unrealised_net_pnl: float = 0.0,
    inflation_pct: float = 6.17,
    fd_rate_pct: float = 6.25,
    annual_target_pct: float = 11.0,
    tax_rate_pct: float = 20.0,
    elapsed_days: int = 0,
) -> BenchmarkSummary:
    capital = max(0.0, capital)
    gross = realised_pnl + unrealised_net_pnl
    # Tax is an estimate on positive profit only.  Loss set-off and the
    # user's actual residency/account rules must be configured by the user.
    estimated_tax = max(0.0, gross) * max(0.0, tax_rate_pct) / 100.0
    net = gross - estimated_tax
    net_return = net / capital * 100.0 if capital else 0.0
    elapsed = max(0, int(elapsed_days))
    annualised = None
    if capital and elapsed >= 30:
        # Simple annualisation for dashboard pace; avoids extreme compounding
        # claims from a few days of trading.
        annualised = net_return * 365.0 / elapsed

    if elapsed < 30:
        verdict = "Not enough time yet to judge annual performance"
    elif annualised is not None and annualised >= annual_target_pct:
        verdict = "Ahead of target pace"
    elif annualised is not None and annualised >= max(inflation_pct, fd_rate_pct):
        verdict = "Ahead of inflation/FD pace, behind target"
    elif annualised is not None and annualised >= 0:
        verdict = "Behind FD pace — trading risk is not yet being rewarded"
    else:
        verdict = "Behind inflation/FD pace"

    return BenchmarkSummary(
        capital=capital,
        realised_pnl=round(realised_pnl, 2),
        unrealised_net_pnl=round(unrealised_net_pnl, 2),
        gross_pnl=round(gross, 2),
        estimated_tax=round(estimated_tax, 2),
        net_pnl=round(net, 2),
        net_return_pct=round(net_return, 2),
        inflation_amount=round(capital * inflation_pct / 100.0, 2),
        fd_amount=round(capital * fd_rate_pct / 100.0, 2),
        target_amount=round(capital * annual_target_pct / 100.0, 2),
        elapsed_days=elapsed,
        annualised_return_pct=round(annualised, 2) if annualised is not None else None,
        verdict=verdict,
    )


def annualised_return_pct(net_profit: float, invested: float, holding_days: int) -> Optional[float]:
    if invested <= 0 or holding_days <= 0:
        return None
    return round((net_profit / invested * 100.0) * 365.0 / holding_days, 2)


def checkpoint_dates(start: date, checkpoint_days: List[int]) -> List[date]:
    return [start + timedelta(days=int(day)) for day in checkpoint_days]
