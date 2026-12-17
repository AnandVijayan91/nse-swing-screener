"""Exact-pick, portfolio-level historical backtest for Swing Helper.

Signals are generated after each close with the same evaluate_indicator_frame
and personal-fit consistency layer used by the live app. Orders fill only on
the next trading day, inside the displayed entry zone. Cash, position count,
sector exposure, total open risk, gap-through-stop exits, slippage, Groww
charges, and estimated tax are modelled.

Point-in-time fundamentals/events are not available from Yahoo history, so
those live Decision Card inputs are deliberately excluded rather than using
today's fundamentals with look-ahead bias.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Optional

import pandas as pd

from src.charges import calculate_groww_delivery_charges
from src.indicators import compute_indicators
from src.nse_universe import StockMeta
from src.research_v4 import annotate_research_context, drawdown_risk_scale, research_gate_passes
from src.research_v5 import annotate_early_entry
from src.profiler import UserProfile, apply_personal_fit_scores, inspect_personal_interest
from src.screener import MarketRegime, ScreenedStock, evaluate_indicator_frame


@dataclass
class PortfolioBacktestConfig:
    initial_capital: float = 200000.0
    max_positions: int = 3
    max_new_positions_per_day: int = 1
    max_sector_pct: float = 30.0
    max_total_risk_pct: float = 4.5
    slippage_pct: float = 0.10
    tax_rate_pct: float = 20.0
    inflation_pct: float = 6.17
    fd_rate_pct: float = 6.25
    warmup_bars: int = 250
    entry_delay_days: int = 0
    risk_per_trade_cap_pct: Optional[float] = None
    # Exit rules: 1.5R partial and 7-day no-progress variants were tested
    # on identical v3 entries and both reduced total return, so v3 keeps
    # the proven 2R partial + breakeven + 20 EMA trail. The fields remain
    # so the rejected variants can be reproduced transparently.
    partial_r: float = 2.0
    no_progress_days: int = 0
    no_progress_max_r: float = 0.5
    # Research v4 variants (default off = frozen v3 behaviour).
    research_breadth_min: Optional[float] = None
    research_sector_percentile_min: Optional[float] = None
    research_rs_percentile_min: Optional[float] = None
    research_drawdown_throttle: bool = False
    # Research v5 early-entry modes (default off = frozen v3/v4 behaviour):
    # base | extension_cap | retest | staged
    research_v5_mode: Optional[str] = None
    candidate_cache: Optional[dict] = field(default=None, repr=False, compare=False)


@dataclass
class BacktestTrade:
    symbol: str
    sector: str
    setup: str
    regime: str
    signal_date: str
    entry_date: str
    exit_date: str = ""
    entry_price: float = 0.0
    stop_loss: float = 0.0
    target_1: float = 0.0
    target_2: float = 0.0
    quantity: int = 0
    remaining_quantity: int = 0
    exit_reason: str = ""
    gross_pnl: float = 0.0
    charges: float = 0.0
    net_pnl: float = 0.0
    r_multiple: float = 0.0
    holding_days: int = 0
    t1_hit: bool = False
    time_stop_days: int = 21
    initial_stop_loss: float = 0.0
    v5_stage: str = ""
    v5_score: float = 0.0
    extension_ema20_pct: float = 0.0
    dist_52w_high_pct: float = 0.0
    atr_pct: float = 0.0
    entry_gap_pct: float = 0.0


@dataclass
class PortfolioBacktestResult:
    start_date: str
    end_date: str
    initial_capital: float
    final_equity_pre_tax: float
    estimated_tax: float
    final_equity: float
    total_return_pct: float
    cagr_pct: float
    max_drawdown_pct: float
    trades: List[BacktestTrade] = field(default_factory=list)
    equity_curve: List[dict] = field(default_factory=list)
    skipped_orders: Dict[str, int] = field(default_factory=dict)

    @property
    def closed_trades(self) -> List[BacktestTrade]:
        return [t for t in self.trades if t.exit_date]

    @property
    def win_rate_pct(self) -> float:
        closed = self.closed_trades
        return round(100.0 * sum(t.net_pnl > 0 for t in closed) / len(closed), 1) if closed else 0.0


def _regime_at(bench: pd.DataFrame, idx: int) -> MarketRegime:
    row = bench.iloc[idx]
    close = float(row["Close"]); sma50 = float(row["SMA_50"]); sma200 = float(row["SMA_200"])
    if close > sma50 and sma50 > sma200:
        label = "Bullish Uptrend"
    elif close > sma200:
        label = "Sideways / Choppy Uptrend"
    else:
        label = "Cautious / Bearish"
    return MarketRegime(
        nifty_close=close, nifty_sma50=sma50, nifty_sma200=sma200,
        nifty_rsi14=float(row.get("RSI_14", 50.0)),
        nifty_ret_20d=float(row.get("Ret_20D_Pct", 0.0) or 0.0),
        india_vix=None, regime_label=label, regime_advice="", updated_at=0.0,
    )


def _sell(position: dict, qty: int, price: float, when: pd.Timestamp, reason: str) -> None:
    trade: BacktestTrade = position["trade"]
    qty = min(qty, trade.remaining_quantity)
    if qty <= 0:
        return
    cost = calculate_groww_delivery_charges(trade.entry_price, price, qty)
    # Each partial leg would otherwise repeat the full buy-side brokerage.
    # Allocate buy brokerage/STT/stamp by quantity fraction; DP/GST on the
    # sell order remains per leg.
    fraction = qty / max(1, trade.quantity)
    full = calculate_groww_delivery_charges(trade.entry_price, price, trade.quantity)
    charges = cost.total_charges - (full.brokerage * 0.5 + round(trade.entry_price * trade.quantity * 0.001) + round(trade.entry_price * trade.quantity * 0.00015)) * (1.0 - fraction)
    gross = (price - trade.entry_price) * qty
    position["cash_credit"] = position.get("cash_credit", 0.0) + price * qty - charges
    trade.gross_pnl += gross
    trade.charges += charges
    trade.net_pnl += gross - charges
    trade.remaining_quantity -= qty
    trade.exit_date = str(when.date())
    trade.exit_reason = reason if not trade.exit_reason else f"{trade.exit_reason}; {reason}"
    trade.holding_days = max(0, (when.date() - date.fromisoformat(trade.entry_date)).days)
    initial_risk = max(0.01, (trade.entry_price - position["initial_stop"]) * trade.quantity)
    trade.r_multiple = trade.net_pnl / initial_risk


def run_portfolio_backtest(
    universe: List[StockMeta],
    raw_frames: Dict[str, pd.DataFrame],
    benchmark_raw: pd.DataFrame,
    profile: Optional[UserProfile] = None,
    config: Optional[PortfolioBacktestConfig] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> PortfolioBacktestResult:
    profile = profile or UserProfile()
    config = config or PortfolioBacktestConfig(
        initial_capital=profile.capital_inr,
        tax_rate_pct=getattr(profile, "tax_rate_pct", 20.0),
        inflation_pct=getattr(profile, "inflation_pct", 6.17),
        fd_rate_pct=getattr(profile, "fd_rate_pct", 6.25),
    )
    cache = config.candidate_cache
    if cache is not None and cache.get("frames"):
        bench = cache["bench"]; frames = cache["frames"]; metas = cache["metas"]
    else:
        bench = compute_indicators(benchmark_raw)
        bench_close = bench["Close"].astype(float)
        frames = {}; metas = {}
        for meta in universe:
            raw = raw_frames.get(meta.yf_ticker)
            if raw is None:
                raw = raw_frames.get(meta.symbol)
            if raw is None or len(raw) < config.warmup_bars + 20:
                continue
            frame = compute_indicators(raw, benchmark_close=bench_close)
            frame.index = pd.to_datetime(frame.index).tz_localize(None) if getattr(frame.index, "tz", None) else pd.to_datetime(frame.index)
            frames[meta.symbol] = frame.sort_index()
            metas[meta.symbol] = meta
        bench.index = pd.to_datetime(bench.index).tz_localize(None) if getattr(bench.index, "tz", None) else pd.to_datetime(bench.index)
        if cache is not None:
            cache.update({"bench": bench, "frames": frames, "metas": metas, "daily": {}})
    if not frames:
        raise ValueError("No stocks have enough history for the portfolio backtest")
    dates = [d for d in bench.index if d >= bench.index[min(config.warmup_bars, len(bench) - 1)]]
    if start_date:
        dates = [d for d in dates if d >= pd.Timestamp(start_date)]
    if end_date:
        dates = [d for d in dates if d <= pd.Timestamp(end_date)]
    if len(dates) < 20:
        raise ValueError("Backtest period is too short")

    cash = float(config.initial_capital)
    positions: Dict[str, dict] = {}
    pending_orders: List[dict] = []
    trades: List[BacktestTrade] = []
    equity_curve: List[dict] = []
    skipped: Dict[str, int] = {}
    cooldown_until: Dict[str, pd.Timestamp] = {}
    consecutive_losses: Dict[str, int] = {}
    slip = config.slippage_pct / 100.0
    peak_equity = float(config.initial_capital)

    def skip(reason: str) -> None:
        skipped[reason] = skipped.get(reason, 0) + 1

    for day in dates:
        bench_idx = bench.index.get_loc(day)
        if isinstance(bench_idx, slice):
            bench_idx = bench_idx.start
        regime = _regime_at(bench, int(bench_idx))

        # Fill due exact picks at today's open, only inside zone. The
        # optional delay is used only for reliability stress testing.
        due_orders = [o for o in pending_orders if o["execute_on"] <= day]
        pending_orders = [o for o in pending_orders if o["execute_on"] > day]
        for order in due_orders:
            stock = order["stock"]
            pending_signal_date = order["signal_date"]
            pending_regime = order["regime"]
            frame = frames.get(stock.symbol)
            if frame is None or day not in frame.index:
                skip("missing entry-day data"); continue
            if stock.symbol in positions:
                skip("already held"); continue
            if cooldown_until.get(stock.symbol, day) > day:
                skip("Strategy v3 cooldown after losses"); continue
            if len(positions) >= config.max_positions:
                skip("maximum positions"); continue
            row = frame.loc[day]
            open_price = float(row["Open"])
            entry = open_price * (1.0 + slip)
            if day > order.get("valid_until", day):
                skip("pending order expired"); continue
            if open_price > stock.entry_zone_high * 1.001:
                if order.get("wait_for_retest"):
                    pending_orders.append(order); continue
                skip("gapped above entry zone"); continue
            if order.get("wait_for_retest") and open_price < stock.entry_zone_low:
                if open_price <= stock.stop_loss:
                    skip("retest failed below stop loss"); continue
                pending_orders.append(order); continue
            if entry <= stock.stop_loss:
                skip("opened below stop loss"); continue
            equity_now = cash + sum(p["trade"].remaining_quantity * float(frames[s].loc[day, "Close"]) for s, p in positions.items() if day in frames[s].index)
            sector_value = sum(p["trade"].remaining_quantity * float(frames[s].loc[day, "Close"]) for s, p in positions.items() if p["trade"].sector == stock.sector and day in frames[s].index)
            open_risk = sum(max(0.0, p["trade"].entry_price - p["trade"].stop_loss) * p["trade"].remaining_quantity for p in positions.values())
            risk_per_share = entry - stock.stop_loss
            effective_risk_pct = profile.risk_per_trade_pct
            if config.research_drawdown_throttle:
                dd_pct = max(0.0,(peak_equity-equity_now)/peak_equity*100.0) if peak_equity else 0.0
                scale = drawdown_risk_scale(dd_pct)
                if scale <= 0:
                    skip("research v4 drawdown pause"); continue
                effective_risk_pct *= scale
            if config.risk_per_trade_cap_pct is not None:
                effective_risk_pct = min(effective_risk_pct, config.risk_per_trade_cap_pct)
            risk_scale = float(order.get("risk_scale", 1.0) or 1.0)
            effective_risk_pct *= risk_scale
            qty = min(
                int((equity_now * effective_risk_pct / 100.0) // risk_per_share),
                int((equity_now * profile.max_position_pct * risk_scale / 100.0) // entry),
                int(cash // entry),
                int(max(0.0, equity_now * config.max_sector_pct / 100.0 - sector_value) // entry),
                int(max(0.0, equity_now * config.max_total_risk_pct / 100.0 - open_risk) // risk_per_share),
            )
            if qty < 1:
                skip("cash/risk/sector limit"); continue
            risk = entry - stock.stop_loss
            trade = BacktestTrade(
                symbol=stock.symbol, sector=stock.sector, setup=stock.best_setup,
                regime=pending_regime, signal_date=pending_signal_date,
                entry_date=str(day.date()), entry_price=round(entry, 2),
                stop_loss=stock.stop_loss, target_1=round(entry + 2.0 * risk, 2),
                target_2=round(entry + 3.0 * risk, 2), quantity=qty,
                remaining_quantity=qty, time_stop_days=stock.time_stop_days, initial_stop_loss=stock.stop_loss,
                v5_stage=getattr(stock, "research_v5_stage", ""), v5_score=float(getattr(stock, "research_v5_score", 0) or 0),
                extension_ema20_pct=float(getattr(stock, "research_v5_extension_ema20_pct", 0) or 0),
                dist_52w_high_pct=float(getattr(stock, "pct_from_52w_high", 0) or 0),
                atr_pct=float(getattr(stock, "atr_pct", 0) or 0),
                entry_gap_pct=round((open_price / stock.close - 1.0) * 100.0, 2) if stock.close else 0.0,
            )
            cash -= entry * qty
            positions[stock.symbol] = {"trade": trade, "initial_stop": stock.stop_loss, "cash_credit": 0.0, "bars_held": 0, "max_high": entry}
            trades.append(trade)
        # Exits during today. Stop is checked before target on the same bar.
        for symbol in list(positions):
            position = positions[symbol]; trade = position["trade"]; frame = frames[symbol]
            if day not in frame.index:
                continue
            row = frame.loc[day]
            open_p, high, low, close = (float(row[x]) for x in ("Open", "High", "Low", "Close"))
            held_calendar = (day.date() - date.fromisoformat(trade.entry_date)).days
            if str(day.date()) != trade.entry_date:
                position["bars_held"] = position.get("bars_held", 0) + 1
            position["max_high"] = max(position.get("max_high", trade.entry_price), high)
            risk_ps = max(0.01, trade.entry_price - position["initial_stop"])
            partial_price = trade.entry_price + config.partial_r * risk_ps
            if low <= trade.stop_loss:
                exit_price = min(open_p, trade.stop_loss) * (1.0 - slip)
                _sell(position, trade.remaining_quantity, exit_price, day, "stop loss / gap")
            else:
                if not trade.t1_hit and high >= partial_price:
                    trade.t1_hit = True
                    qty = trade.remaining_quantity if trade.remaining_quantity == 1 else max(1, trade.remaining_quantity // 2)
                    _sell(position, qty, partial_price * (1.0 - slip), day, f"partial profit {config.partial_r:.1f}R")
                    trade.stop_loss = max(trade.stop_loss, trade.entry_price)
                if trade.remaining_quantity and high >= trade.target_2:
                    _sell(position, trade.remaining_quantity, trade.target_2 * (1.0 - slip), day, "Target 2")
                elif trade.remaining_quantity and trade.t1_hit and close < float(row["EMA_20"]):
                    _sell(position, trade.remaining_quantity, close * (1.0 - slip), day, "trailing 20 EMA")
                elif (
                    trade.remaining_quantity and not trade.t1_hit
                    and config.no_progress_days > 0
                    and position.get("bars_held", 0) >= config.no_progress_days
                    and position.get("max_high", trade.entry_price) < trade.entry_price + config.no_progress_max_r * risk_ps
                    and close < trade.entry_price + 0.25 * risk_ps
                ):
                    _sell(position, trade.remaining_quantity, close * (1.0 - slip), day, "no-progress exit")
                elif trade.remaining_quantity and not trade.t1_hit and held_calendar >= trade.time_stop_days:
                    _sell(position, trade.remaining_quantity, close * (1.0 - slip), day, "Phase 4 time stop")
            if position.get("cash_credit"):
                cash += position["cash_credit"]; position["cash_credit"] = 0.0
            if trade.remaining_quantity <= 0:
                if trade.net_pnl < 0:
                    consecutive_losses[symbol] = consecutive_losses.get(symbol, 0) + 1
                    cooldown_days = 60 if consecutive_losses[symbol] >= 2 else 10
                    cooldown_until[symbol] = day + pd.Timedelta(days=cooldown_days)
                else:
                    consecutive_losses[symbol] = 0
                del positions[symbol]

        equity = cash + sum(p["trade"].remaining_quantity * float(frames[s].loc[day, "Close"]) for s, p in positions.items() if day in frames[s].index)
        peak_equity = max(peak_equity, equity)
        equity_curve.append({"date": str(day.date()), "equity": round(equity, 2), "cash": round(cash, 2), "positions": len(positions), "regime": regime.regime_label})

        # Generate tomorrow's orders after today's close using live-app logic.
        daily_cache = cache.get("daily", {}) if cache is not None else {}
        if day in daily_cache:
            candidates = copy.deepcopy(daily_cache[day])
        else:
            candidates = []
            for symbol, frame in frames.items():
                if day not in frame.index:
                    continue
                idx = frame.index.get_loc(day)
                if isinstance(idx, slice):
                    idx = idx.start
                if idx < config.warmup_bars:
                    continue
                stock = evaluate_indicator_frame(metas[symbol], frame.iloc[: int(idx) + 1])
                if stock:
                    candidates.append(stock)
            if cache is not None:
                daily_cache[day] = copy.deepcopy(candidates); cache["daily"] = daily_cache
        recommendation = inspect_personal_interest(profile, candidates, list(positions), regime)
        candidates = apply_personal_fit_scores(candidates, profile, recommendation, regime_label=regime.regime_label)
        research = annotate_research_context(candidates)
        annotate_early_entry(candidates, frames, day=day)
        mode = config.research_v5_mode
        eligible = []  # (stock, risk_scale, wait_for_retest, valid_days)
        for s in candidates:
            if not s.affordable or s.symbol in positions:
                continue
            ok, _reasons = research_gate_passes(
                s, research["breadth_score"],
                breadth_min=config.research_breadth_min,
                sector_percentile_min=config.research_sector_percentile_min,
                rs_percentile_min=config.research_rs_percentile_min)
            if mode == "base":
                # Early trigger replaces late ENTER NOW; breadth gate still
                # applies when configured, RS-percentile gate does not (early
                # leaders often have rising, not yet top-decile, RS).
                if config.research_breadth_min is not None and research["breadth_score"] < config.research_breadth_min:
                    continue
                if not getattr(s, "research_v5_trigger", False):
                    continue
                pick = copy.deepcopy(s)
                pick.best_setup = "Early Base (v5 research)"
                pick.entry_zone_low = round(pick.close * 0.995, 2)
                pick.entry_zone_high = round(pick.close * 1.01, 2)
                base_stop = max(float(getattr(pick, "research_v5_base_low", pick.close)) * 0.99,
                                pick.close - 1.75 * pick.atr_14)
                pick.stop_loss = round(min(pick.close - 1.0 * pick.atr_14, base_stop), 2)
                pick.time_stop_days = max(pick.time_stop_days, 35)
                eligible.append((pick, 1.0, False, 4))
            elif mode == "staged":
                if config.research_breadth_min is not None and research["breadth_score"] < config.research_breadth_min:
                    continue
                if s.action_signal == "ENTER NOW" and ok and not getattr(s, "research_v5_extended", False):
                    eligible.append((s, 1.0, False, 4))
                elif getattr(s, "research_v5_anticipation", False):
                    pick = copy.deepcopy(s)
                    pick.best_setup = "Early Anticipation (v5 research)"
                    pick.entry_zone_low = round(pick.close * 0.995, 2)
                    pick.entry_zone_high = round(pick.close * 1.01, 2)
                    base_stop = max(float(getattr(pick, "research_v5_base_low", pick.close)) * 0.99,
                                    pick.close - 1.75 * pick.atr_14)
                    pick.stop_loss = round(min(pick.close - 1.0 * pick.atr_14, base_stop), 2)
                    pick.time_stop_days = max(pick.time_stop_days, 35)
                    eligible.append((pick, 0.5, False, 4))
            else:
                if s.action_signal != "ENTER NOW":
                    continue
                if not ok:
                    skip("research v4 gate"); continue
                if mode == "extension_cap" and getattr(s, "research_v5_extended", False):
                    skip("research v5 extension cap"); continue
                if mode == "retest":
                    pick = copy.deepcopy(s)
                    pivot = float(getattr(pick, "research_v5_pivot", pick.close) or pick.close)
                    pick.best_setup = f"{pick.best_setup} Retest (v5 research)"
                    pick.entry_zone_low = round(pivot * 0.995, 2)
                    pick.entry_zone_high = round(pivot * 1.015, 2)
                    pick.stop_loss = round(min(pick.stop_loss, pivot - 1.25 * pick.atr_14), 2)
                    eligible.append((pick, 1.0, True, 14))
                else:
                    eligible.append((s, 1.0, False, 4))
        if mode in {"base", "staged"}:
            eligible.sort(key=lambda x: (getattr(x[0], "research_v5_score", 0), x[0].overall_rank_score), reverse=True)
        new_picks = eligible[: config.max_new_positions_per_day]
        execute_on = day + pd.Timedelta(days=1 + max(0, config.entry_delay_days))
        for stock, risk_scale, wait_retest, valid_days in new_picks:
            pending_orders.append({"stock": stock, "signal_date": str(day.date()), "regime": regime.regime_label,
                                   "execute_on": execute_on, "valid_until": day + pd.Timedelta(days=valid_days),
                                   "risk_scale": risk_scale, "wait_for_retest": wait_retest})

    # Close anything still open at final close for a complete result.
    final_day = dates[-1]
    for symbol, position in list(positions.items()):
        frame = frames[symbol]
        price = float(frame.loc[final_day, "Close"]) * (1.0 - slip) if final_day in frame.index else position["trade"].entry_price
        _sell(position, position["trade"].remaining_quantity, price, final_day, "backtest end")
        cash += position.get("cash_credit", 0.0)
    positions.clear()
    if equity_curve:
        equity_curve[-1]["equity"] = round(cash, 2)
        equity_curve[-1]["cash"] = round(cash, 2)
        equity_curve[-1]["positions"] = 0

    pre_tax_profit = cash - config.initial_capital
    estimated_tax = max(0.0, pre_tax_profit) * config.tax_rate_pct / 100.0
    final_equity = cash - estimated_tax
    years = max(0.01, (dates[-1] - dates[0]).days / 365.25)
    cagr = ((final_equity / config.initial_capital) ** (1.0 / years) - 1.0) * 100.0 if final_equity > 0 else -100.0
    peak = config.initial_capital; max_dd = 0.0
    for point in equity_curve:
        peak = max(peak, point["equity"])
        max_dd = max(max_dd, (peak - point["equity"]) / peak * 100.0 if peak else 0.0)
    return PortfolioBacktestResult(
        start_date=str(dates[0].date()), end_date=str(dates[-1].date()),
        initial_capital=config.initial_capital, final_equity_pre_tax=round(cash, 2),
        estimated_tax=round(estimated_tax, 2), final_equity=round(final_equity, 2),
        total_return_pct=round((final_equity / config.initial_capital - 1.0) * 100.0, 2),
        cagr_pct=round(cagr, 2), max_drawdown_pct=round(max_dd, 2),
        trades=trades, equity_curve=equity_curve, skipped_orders=skipped,
    )


def summarize_trades(trades: List[BacktestTrade]) -> dict:
    closed = [t for t in trades if t.exit_date]
    if not closed:
        return {"trades": 0, "win_rate_pct": 0.0, "net_pnl": 0.0, "avg_r": 0.0, "profit_factor": 0.0}
    gross_win = sum(t.net_pnl for t in closed if t.net_pnl > 0)
    gross_loss = abs(sum(t.net_pnl for t in closed if t.net_pnl < 0))
    return {
        "trades": len(closed),
        "wins": sum(t.net_pnl > 0 for t in closed),
        "win_rate_pct": round(100.0 * sum(t.net_pnl > 0 for t in closed) / len(closed), 1),
        "net_pnl": round(sum(t.net_pnl for t in closed), 2),
        "avg_r": round(sum(t.r_multiple for t in closed) / len(closed), 3),
        "profit_factor": round(gross_win / gross_loss, 2) if gross_loss else 99.0,
        "avg_holding_days": round(sum(t.holding_days for t in closed) / len(closed), 1),
        "avg_win": round(gross_win / max(1, sum(t.net_pnl > 0 for t in closed)), 2),
        "avg_loss": round(-gross_loss / max(1, sum(t.net_pnl < 0 for t in closed)), 2),
    }
