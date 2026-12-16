"""Personal Interest & Swing Style Inspector.

Analyzes the user's preferences AND their tracked stocks / Groww holdings
to determine which swing trading strategy fits them best and score each
screened stock for personal fit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from src.charges import calculate_groww_delivery_charges
from src.screener import MarketRegime, ScreenedStock
from src.trade_manager import estimate_holding_plan, horizon_max_days


@dataclass
class UserProfile:
    risk_tolerance: str = "Moderate"  # Conservative | Moderate | Aggressive
    holding_horizon: str = "1-3 Weeks"  # 3-7 Days | 1-3 Weeks | 3-8 Weeks | 1-3 Months | 3-6 Months | 6-12 Months
    style_preference: str = "High Win-Rate"  # High Win-Rate | Balanced | Big Winners (Higher R:R)
    capital_inr: float = 200000.0
    risk_per_trade_pct: float = 1.5
    max_atr_pct: float = 4.5
    max_position_pct: float = 20.0
    max_holding_days: int = 180
    allow_holding_extension: bool = True
    annual_target_pct: float = 11.0
    inflation_pct: float = 6.17
    fd_rate_pct: float = 6.25
    tax_rate_pct: float = 20.0
    preferred_sectors: List[str] = field(default_factory=list)


def calculate_position_size(
    capital_inr: float,
    risk_per_trade_pct: float,
    entry_price: float,
    stop_loss: float,
    max_position_pct: float = 20.0,
) -> int:
    """Return risk-sized quantity capped by maximum allocation to one stock.

    Returns 0 when even one share would exceed the risk budget or allocation
    cap; quantity is never forced up to one share.
    """
    if capital_inr <= 0 or entry_price <= 0 or stop_loss >= entry_price:
        return 0
    risk_budget = capital_inr * max(0.0, risk_per_trade_pct) / 100.0
    allocation_budget = capital_inr * min(100.0, max(0.0, max_position_pct)) / 100.0
    qty_by_risk = int(risk_budget // (entry_price - stop_loss))
    qty_by_allocation = int(allocation_budget // entry_price)
    return max(0, min(qty_by_risk, qty_by_allocation))


@dataclass
class StyleRecommendation:
    recommended_strategy: str
    confidence_pct: float
    strategy_affinities: Dict[str, float]
    summary: str
    portfolio_insights: List[str]
    suggested_rules: List[str]


def inspect_personal_interest(
    profile: UserProfile,
    screened_stocks: List[ScreenedStock],
    held_symbols: Optional[List[str]] = None,
    regime: Optional[MarketRegime] = None,
) -> StyleRecommendation:
    """Inspect user profile, market regime, and existing holdings to recommend the best swing style."""
    scores: Dict[str, float] = {
        "Trend Pullback": 35.0,
        "Momentum Breakout": 30.0,
        "Mean Reversion": 30.0,
    }
    insights: List[str] = []

    # 1. Risk tolerance signal
    if profile.risk_tolerance == "Conservative":
        scores["Trend Pullback"] += 22
        scores["Mean Reversion"] += 10
        scores["Momentum Breakout"] -= 8
        insights.append("Conservative risk favors established uptrends pulling back to moving-average support.")
    elif profile.risk_tolerance == "Aggressive":
        scores["Momentum Breakout"] += 25
        scores["Mean Reversion"] += 8
        insights.append("Aggressive risk aligns with high-velocity Momentum Breakouts near 52-week highs.")
    else:
        scores["Trend Pullback"] += 15
        scores["Momentum Breakout"] += 12
        scores["Mean Reversion"] += 10

    # 2. Holding horizon signal
    if profile.holding_horizon == "3-7 Days":
        scores["Mean Reversion"] += 22
        scores["Momentum Breakout"] += 10
        insights.append("Short 3-7 day swings match quick Mean Reversion bounces from oversold RSI zones.")
    elif profile.holding_horizon == "1-3 Weeks":
        scores["Trend Pullback"] += 20
        scores["Momentum Breakout"] += 15
    elif profile.holding_horizon == "3-8 Weeks":
        scores["Trend Pullback"] += 22
        scores["Momentum Breakout"] += 18
        scores["Mean Reversion"] -= 10
        insights.append("Multi-week swing holds capture full Trend Pullback and Breakout waves.")
    else:  # 1-12 month positional swing
        scores["Trend Pullback"] += 24
        scores["Momentum Breakout"] += 14
        scores["Mean Reversion"] -= 14
        insights.append("Longer holding periods favour quality trend positions with checkpoint reviews, not quick oversold bounces.")

    # 3. Win-rate vs R:R preference
    if profile.style_preference == "High Win-Rate":
        scores["Trend Pullback"] += 15
        scores["Mean Reversion"] += 15
    elif profile.style_preference == "Big Winners (Higher R:R)":
        scores["Momentum Breakout"] += 22
        scores["Trend Pullback"] += 10
    else:
        scores["Trend Pullback"] += 14
        scores["Momentum Breakout"] += 10
        scores["Mean Reversion"] += 10

    # 4. Inspect user's existing holdings / watchlist / Groww stocks
    held_set = {s.upper() for s in (held_symbols or [])}
    held_metrics = [s for s in screened_stocks if s.symbol in held_set]
    if held_metrics:
        avg_atr = sum(s.atr_pct for s in held_metrics) / len(held_metrics)
        avg_rs60 = sum(s.rs_60d_pct for s in held_metrics) / len(held_metrics)
        pct_uptrend = sum(1 for s in held_metrics if s.above_sma50 and s.above_sma200) / len(held_metrics)
        avg_dist_52w = sum(s.pct_from_52w_high for s in held_metrics) / len(held_metrics)

        insights.append(
            f"Inspected {len(held_metrics)} of your tracked/Groww stocks: "
            f"avg ATR volatility {avg_atr:.1f}%, {pct_uptrend * 100:.0f}% in Stage-2 uptrend, "
            f"avg 60D relative strength {avg_rs60:+.1f}% vs Nifty 50."
        )

        if avg_atr >= 3.2 and avg_dist_52w >= -12.0:
            scores["Momentum Breakout"] += 15
            insights.append("Your portfolio naturally gravitates toward higher-beta leaders near highs.")
        elif pct_uptrend >= 0.6:
            scores["Trend Pullback"] += 16
            insights.append("Your holdings show steady trend discipline—Trend Pullback setups fit your style seamlessly.")
        elif avg_dist_52w < -18.0:
            scores["Mean Reversion"] += 15
            insights.append("Several of your tracked names are well off highs—you tend to hunt value/rebound setups.")

    # 5. Market regime tilt
    if regime:
        if "Bullish" in regime.regime_label:
            scores["Trend Pullback"] += 8
            scores["Momentum Breakout"] += 10
        elif "Bearish" in regime.regime_label or "Cautious" in regime.regime_label:
            scores["Mean Reversion"] += 10
            scores["Momentum Breakout"] -= 10
            insights.append(f"Current market regime ({regime.regime_label}) favors caution on breakouts.")
        else:
            scores["Trend Pullback"] += 8
            scores["Mean Reversion"] += 6

    # Normalize to 0-100 affinity
    max_raw = max(scores.values())
    total_raw = sum(max(1.0, v) for v in scores.values())
    affinities = {k: round(max(1.0, v) / total_raw * 100.0, 1) for k, v in scores.items()}
    recommended = max(scores, key=lambda k: scores[k])
    sorted_vals = sorted(affinities.values(), reverse=True)
    lead_margin = sorted_vals[0] - sorted_vals[1] if len(sorted_vals) > 1 else 15.0
    confidence = min(96.0, max(55.0, affinities[recommended] + 25.0 + lead_margin * 0.6))

    summary = (
        f"Based on your {profile.risk_tolerance.lower()} risk profile, {profile.holding_horizon} horizon, "
        f"and {profile.style_preference.lower()} focus"
        + (f" (plus your {len(held_metrics)} tracked/Groww stocks)" if held_metrics else "")
        + f", **{recommended}** is the best-fitting swing trading strategy for you."
    )

    risk_rupees = profile.capital_inr * (profile.risk_per_trade_pct / 100.0)
    suggested_rules = [
        f"Max risk per trade: ₹{risk_rupees:,.0f} ({profile.risk_per_trade_pct:.1f}% of ₹{profile.capital_inr:,.0f} capital).",
        f"Filter out stocks with daily ATR > {profile.max_atr_pct:.1f}% to avoid whipsaw stop-outs.",
        "Always place a hard or GTT stop-loss below recent swing structure and book partial profits at 2R.",
    ]
    if profile.preferred_sectors:
        suggested_rules.append(f"Prioritize your focus sectors: {', '.join(profile.preferred_sectors)}.")

    return StyleRecommendation(
        recommended_strategy=recommended,
        confidence_pct=round(confidence, 1),
        strategy_affinities=affinities,
        summary=summary,
        portfolio_insights=insights,
        suggested_rules=suggested_rules,
    )


def apply_personal_fit_scores(
    stocks: List[ScreenedStock],
    profile: UserProfile,
    recommendation: StyleRecommendation,
    regime_label: str = "",
) -> List[ScreenedStock]:
    """Score every screened stock (0-100) for personal fit and sort or annotate."""
    preferred_set = {s.lower() for s in profile.preferred_sectors}
    rec_strategy = recommendation.recommended_strategy

    for s in stocks:
        # Base score weighted by user's strategy affinities
        weighted_setup = (
            s.trend_pullback_score * (recommendation.strategy_affinities["Trend Pullback"] / 100.0)
            + s.momentum_breakout_score * (recommendation.strategy_affinities["Momentum Breakout"] / 100.0)
            + s.mean_reversion_score * (recommendation.strategy_affinities["Mean Reversion"] / 100.0)
        )
        # Blend 55% stock's best technical setup + 45% affinity-weighted setup
        fit = 0.55 * s.best_setup_score + 0.45 * weighted_setup
        notes: List[str] = []

        # One consistency layer for every screen: valid entry zone, one
        # holding-period plan, and no ENTER NOW when profile/risk gates fail.
        low, high = sorted((float(s.entry_zone_low or s.entry_price), float(s.entry_zone_high or s.entry_price)))
        if high <= low:
            high = round(low * 1.001, 2)
        s.entry_zone_low, s.entry_zone_high = round(low, 2), round(high, 2)
        holding_plan = estimate_holding_plan(
            entry_price=max(s.entry_price, s.entry_zone_high),
            target_1=s.target_1,
            target_2=s.target_2,
            atr_pct=s.atr_pct,
            setup_type=s.best_setup,
            setup_score=s.best_setup_score,
            rs_60d_pct=s.rs_60d_pct,
            above_sma50=s.above_sma50,
            above_sma200=s.above_sma200,
            regime_label=regime_label,
            preferred_horizon=getattr(profile, "holding_horizon", "1-3 Weeks"),
            max_holding_days=getattr(profile, "max_holding_days", 180),
            allow_extension=getattr(profile, "allow_holding_extension", True),
        )
        s.holding_window = f"Target 1: {holding_plan.target_1_text}"
        s.time_stop_days = holding_plan.time_stop_days
        s.when_to_exit = (
            f"Hard GTT SL ₹{s.stop_loss:,.2f} (-{s.risk_pct:.1f}%). "
            f"T1 ₹{s.target_1:,.2f} (+{s.target_1_pct:.1f}%, estimated {holding_plan.target_1_text}) | "
            f"T2 ₹{s.target_2:,.2f} (+{s.target_2_pct:.1f}%, estimated {holding_plan.target_2_text}). "
            f"Time stop: review/reduce/exit by calendar day {holding_plan.time_stop_days} if Target 1 progress is not satisfactory."
        )
        preferred_max = horizon_max_days(getattr(profile, "holding_horizon", "1-3 Weeks"))
        if holding_plan.target_1_high_days > preferred_max:
            fit -= 8.0
            notes.append(f"Target 1 estimate ({holding_plan.target_1_text}) is longer than your preferred holding period")
        if not holding_plan.fits_profile:
            fit -= 25.0
            notes.append("Holding-period estimate does not fit your maximum holding period")
        if s.resistance_warning:
            fit -= 12.0
            notes.append("Resistance sits before Target 1")
        if s.action_signal == "WATCHLIST":
            fit -= 6.0
        elif s.action_signal in {"BUY ON DIP", "WAIT FOR BREAKOUT"}:
            fit -= 3.0

        if s.best_setup == rec_strategy:
            fit += 10.0
            notes.append(f"Matches your #1 strategy ({rec_strategy})")

        if preferred_set:
            if s.sector.lower() in preferred_set:
                fit += 10.0
                notes.append(f"In your preferred sector ({s.sector})")
            else:
                fit -= 4.0

        # Volatility match
        if s.atr_pct <= profile.max_atr_pct:
            fit += 5.0
            notes.append(f"Volatility fits comfort (ATR {s.atr_pct:.1f}%)")
        else:
            excess = s.atr_pct - profile.max_atr_pct
            fit -= min(18.0, excess * 5.0)
            notes.append(f"Higher volatility than target (ATR {s.atr_pct:.1f}%)")

        # Risk tolerance adjustments
        if profile.risk_tolerance == "Conservative" and s.above_sma200 and s.turnover_cr >= 50:
            fit += 5.0
            notes.append("High liquidity & above 200 SMA")
        elif profile.risk_tolerance == "Aggressive" and s.rs_20d_pct > 4.0:
            fit += 5.0
            notes.append(f"Strong alpha leader (+{s.rs_20d_pct:.1f}% 20D RS)")

        # Reward/Risk bonus
        if s.reward_risk >= 2.0:
            fit += 4.0

        # Position sizing from capital, risk %, and max allocation per stock.
        # Size at the top of the entry zone so buying there does not silently
        # increase capital or planned risk beyond the displayed quantity.
        sizing_entry = max(s.entry_price, s.entry_zone_high or s.entry_price)
        risk_per_share = max(0.01, sizing_entry - s.stop_loss)
        s.suggested_qty = calculate_position_size(
            profile.capital_inr,
            profile.risk_per_trade_pct,
            sizing_entry,
            s.stop_loss,
            profile.max_position_pct,
        )
        if s.suggested_qty < 1:
            s.affordable = False
            s.capital_required = 0.0
            s.max_risk_inr = 0.0
            s.expected_profit_t1 = 0.0
            s.expected_profit_t2 = 0.0
            s.est_charges_t1 = 0.0
            s.net_profit_t1 = 0.0
            s.net_profit_t2 = 0.0
            s.breakeven_price = 0.0
            notes.append(
                "No quantity fits the risk budget and "
                f"{profile.max_position_pct:.0f}% maximum position allocation"
            )
        else:
            s.affordable = True
            s.capital_required = round(s.suggested_qty * sizing_entry, 2)
            s.max_risk_inr = round(s.suggested_qty * risk_per_share, 2)
            s.expected_profit_t1 = round(s.suggested_qty * max(0.0, s.target_1 - sizing_entry), 2)
            s.expected_profit_t2 = round(s.suggested_qty * max(0.0, s.target_2 - sizing_entry), 2)
            cost_t1 = calculate_groww_delivery_charges(sizing_entry, s.target_1, s.suggested_qty)
            cost_t2 = calculate_groww_delivery_charges(sizing_entry, s.target_2, s.suggested_qty)
            s.est_charges_t1 = cost_t1.total_charges
            s.net_profit_t1 = cost_t1.net_pnl
            s.net_profit_t2 = cost_t2.net_pnl
            s.breakeven_price = cost_t1.breakeven_price

        downgrade_reasons = []
        if s.resistance_warning:
            downgrade_reasons.append("resistance before Target 1")
        if s.suggested_qty < 1:
            downgrade_reasons.append("no quantity fits risk/allocation limits")
            fit -= 20.0
        if s.atr_pct > profile.max_atr_pct:
            downgrade_reasons.append("volatility above your limit")
        if s.reward_risk < 1.8:
            downgrade_reasons.append("reward-to-risk below 1.8")
            fit -= 10.0
        if not holding_plan.fits_profile:
            downgrade_reasons.append("holding period exceeds your maximum")
        # Strategy v3 quality + confirmation gates. V2 still entered too
        # early (41.4% wins, edge destroyed by 0.25% slippage), so v3 keeps
        # the v2 regime/trend/RS/liquidity gates, raises them modestly, and
        # additionally requires a causal confirmation candle on the signal
        # day. Old cached stock objects without the new fields fail safe.
        regime = (regime_label or "").lower()
        confirmed = bool(getattr(s, "confirmation_candle", False))
        close_location = float(getattr(s, "close_location_pct", 0.0) or 0.0)
        if s.best_setup in {"Trend Pullback", "Momentum Breakout"} and ("bearish" in regime or "cautious" in regime):
            downgrade_reasons.append("Strategy v3 blocks trend/breakout entries in cautious/bearish market")
        if s.best_setup == "Trend Pullback":
            if s.best_setup_score < 85:
                downgrade_reasons.append("Strategy v3 Trend Pullback score below 85")
            if not (s.above_ema20 and s.above_sma50 and s.above_sma200):
                downgrade_reasons.append("Strategy v3 requires price above 20 EMA, 50 SMA, and 200 SMA")
            if s.weekly_trend != "Bullish":
                downgrade_reasons.append("Strategy v3 requires bullish weekly trend")
            if s.rs_60d_pct <= 0 or s.rs_20d_pct <= -2.0:
                downgrade_reasons.append("Strategy v3 requires positive 60-day and non-weak 20-day relative strength")
            if s.rel_volume < 1.0:
                downgrade_reasons.append("Strategy v3 requires relative volume at least 1.0x")
            if s.adx_14 < 18:
                downgrade_reasons.append("Strategy v3 requires ADX at least 18")
            if not confirmed:
                downgrade_reasons.append("Strategy v3 waits for a confirmation candle (strong close above previous day high)")
        elif s.best_setup == "Momentum Breakout":
            if s.best_setup_score < 85:
                downgrade_reasons.append("Strategy v3 Momentum Breakout score below 85")
            if s.rs_20d_pct <= 2.0 or s.rel_volume < 1.3 or s.weekly_trend == "Bearish":
                downgrade_reasons.append("Strategy v3 breakout needs 20-day RS above 2%, volume at least 1.3x, and non-bearish weekly trend")
            if close_location < 60.0:
                downgrade_reasons.append("Strategy v3 breakout needs a strong close in the top 40% of the day range")
        elif s.best_setup == "Mean Reversion":
            if s.best_setup_score < 85 or s.rsi_14 > 38 or not s.above_sma200:
                downgrade_reasons.append("Strategy v3 Mean Reversion needs score 85+, RSI 38 or below, and price above 200 SMA")
            if not confirmed or not bool(getattr(s, "rsi_rising", False)):
                downgrade_reasons.append("Strategy v3 Mean Reversion waits for a confirmation candle with RSI turning up")
            if s.rel_volume < 0.9:
                downgrade_reasons.append("Strategy v3 Mean Reversion requires relative volume at least 0.9x")
        if s.turnover_cr < 25:
            downgrade_reasons.append("Strategy v3 requires turnover of at least ₹25 crore to limit slippage")
        if s.action_signal == "ENTER NOW" and downgrade_reasons:
            s.action_signal = "WATCHLIST"
            s.order_type = "Wait — profile/risk gate not passed"
            notes.append("Downgraded from ENTER NOW: " + ", ".join(downgrade_reasons))

        # Avoid saturated 100 scores: 98 is reserved for an immediate,
        # resistance-free entry that fits the preferred holding period.
        fit_cap = 98.0 if (
            s.action_signal == "ENTER NOW"
            and not s.resistance_warning
            and holding_plan.target_1_high_days <= preferred_max
            and s.suggested_qty > 0
        ) else 94.0
        s.personal_fit_score = round(max(0.0, min(fit_cap, fit)), 1)
        s.fit_notes = notes or ["Balanced fit across your criteria"]

        # Overall automated swing rank score
        action_bonus = {"ENTER NOW": 7.0, "BUY ON DIP": 3.5, "WAIT FOR BREAKOUT": 3.5}.get(s.action_signal, 0.0)
        liq_bonus = 3.0 if s.turnover_cr >= 25.0 else (1.0 if s.turnover_cr >= 5.0 else -5.0)
        weekly_bonus = 2.5 if s.weekly_trend == "Bullish" else (-3.0 if s.weekly_trend == "Bearish" else 0.0)
        budget_penalty = 0.0 if s.affordable else -20.0
        setup_bonus = {"Mean Reversion": 4.0, "Momentum Breakout": 2.0}.get(s.best_setup, 0.0)
        if getattr(s, "confirmation_candle", False):
            setup_bonus += 2.0
            notes.append(getattr(s, "confirmation_reason", "Confirmation candle present"))
            s.fit_notes = notes
        rs_bonus = max(-3.0, min(3.0, s.rs_60d_pct / 10.0))
        overall = 0.50 * s.personal_fit_score + 0.40 * s.best_setup_score + action_bonus + liq_bonus + weekly_bonus + budget_penalty + setup_bonus + rs_bonus
        s.overall_rank_score = round(max(0.0, min(98.0, overall)), 1)

    stocks.sort(key=lambda x: (x.overall_rank_score, x.personal_fit_score, x.best_setup_score), reverse=True)
    # Strategy v3 trades less: only the top two ENTER NOW ideas stay
    # actionable; the rest become watchlist so charges/slippage and
    # correlated entries do not eat the thin edge. A single-stock check
    # is unaffected because that stock is the only candidate.
    enter_seen = 0
    for s in stocks:
        if s.action_signal == "ENTER NOW":
            enter_seen += 1
            if enter_seen > 2:
                s.action_signal = "WATCHLIST"
                s.order_type = "Wait — Strategy v3 keeps only the top 2 entries"
                s.fit_notes = list(s.fit_notes) + ["Strategy v3: not in today's top 2 entries; watchlist to avoid overtrading"]
    refresh_copy_cards(stocks, profile.capital_inr)
    return stocks


def select_diversified_top(stocks: List[ScreenedStock], limit: int = 5, max_per_sector: int = 2) -> List[ScreenedStock]:
    """Return top `limit` stocks while avoiding > `max_per_sector` picks from the same sector."""
    chosen: List[ScreenedStock] = []
    sector_counts: Dict[str, int] = {}
    overflow: List[ScreenedStock] = []
    for s in stocks:
        sec = s.sector or "Other"
        cnt = sector_counts.get(sec, 0)
        if cnt < max_per_sector:
            s.sector_crowded = False
            chosen.append(s)
            sector_counts[sec] = cnt + 1
            if len(chosen) >= limit:
                return chosen
        else:
            s.sector_crowded = True
            overflow.append(s)

    for s in overflow:
        if len(chosen) >= limit:
            break
        chosen.append(s)
    return chosen


def refresh_copy_cards(stocks: List[ScreenedStock], capital_inr: float) -> None:
    """Assign ranks, sector crowding tags, and copy-ready trade plan tickets."""
    sector_counts: Dict[str, int] = {}
    for idx, s in enumerate(stocks, start=1):
        s.rank = idx
        sec = s.sector or "Other"
        sector_counts[sec] = sector_counts.get(sec, 0) + 1
        if idx <= 10 and sector_counts[sec] > 2:
            s.sector_crowded = True

        qty_line = (
            f"{s.suggested_qty} shares | ₹{s.capital_required:,.2f} "
            f"(Max Risk: ₹{s.max_risk_inr:,.2f} | Est. Groww Charges: ₹{s.est_charges_t1:,.2f} | Breakeven: ₹{s.breakeven_price:,.2f})"
            if s.affordable
            else "NO QTY FITS RISK / ALLOCATION LIMITS"
        )
        alerts: List[str] = []
        if s.earnings_warning:
            alerts.append(f"EARNINGS: {s.earnings_warning}")
        if s.dividend_warning:
            alerts.append(f"DIVIDEND: {s.dividend_warning}")
        if s.resistance_warning:
            alerts.append(f"RESISTANCE: {s.resistance_warning}")
        warn_line = f"\nALERTS: {' | '.join(alerts)}" if alerts else ""

        s.copy_card_text = (
            f"RANK #{s.rank} | {s.symbol} (NSE) | {s.sector} | Weekly: {s.weekly_trend}\n"
            f"OVERALL SCORE: {s.overall_rank_score}/100 (Setup: {s.best_setup_score} | Fit: {s.personal_fit_score})\n"
            f"STRATEGY: {s.best_setup} | HOLD: {s.holding_window}\n"
            f"SIGNAL: {s.action_signal} | ORDER: {s.order_type}\n"
            f"WHEN TO ENTER: {s.when_to_enter}\n"
            f"QTY & CAPITAL: {qty_line}\n"
            f"STOP LOSS (GTT): ₹{s.stop_loss:,.2f} (-{s.risk_pct:.2f}%)\n"
            f"TARGET 1 (Book 50%): ₹{s.target_1:,.2f} (+{s.target_1_pct:.2f}% | Net +₹{s.net_profit_t1:,.2f})\n"
            f"TARGET 2 (Final Exit): ₹{s.target_2:,.2f} (+{s.target_2_pct:.2f}% | Net +₹{s.net_profit_t2:,.2f})\n"
            f"EXIT & TRAIL: {s.trailing_stop_rule} Time stop: calendar day {s.time_stop_days}.\n"
            f"INVALIDATION: {s.invalidation_rule}{warn_line}"
        )
