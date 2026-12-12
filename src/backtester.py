"""Walk-forward historical backtester with partial T1 exit, 20 EMA trail, and slippage/tax drag."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd


@dataclass
class BacktestSummary:
    strategy: str
    trades: int
    wins: int
    losses: int
    win_rate_pct: float
    avg_r: float
    total_r: float
    profit_factor: float
    max_drawdown_r: float


def _signal_for_row(df: pd.DataFrame, i: int, strategy: str) -> bool:
    """Check whether bar `i` qualifies as an entry signal using only past/current bars."""
    row = df.iloc[i]
    prev = df.iloc[i - 1]
    close = float(row["Close"])
    open_p = float(row["Open"])
    ema20 = float(row["EMA_20"])
    sma50 = float(row["SMA_50"])
    sma200 = float(row["SMA_200"])
    rsi = float(row["RSI_14"])
    rsi_prev = float(prev["RSI_14"])
    bb_lower = float(row["BB_Lower"])
    rel_vol = float(row["Rel_Volume"]) if not pd.isna(row["Rel_Volume"]) else 1.0
    pct_52w = float(row["Pct_From_52W_High"]) if not pd.isna(row["Pct_From_52W_High"]) else -20.0
    contraction = float(row["Contraction_Ratio"]) if not pd.isna(row["Contraction_Ratio"]) else 0.8

    if any(np.isnan(v) for v in (close, ema20, sma50, sma200, rsi)):
        return False

    if strategy == "Trend Pullback":
        dist_ema20 = ((close - ema20) / ema20) * 100.0 if ema20 > 0 else 99.0
        return (
            close > sma50 > sma200
            and -2.5 <= dist_ema20 <= 3.5
            and 40.0 <= rsi <= 60.0
            and (rsi >= rsi_prev - 1.0 or close > open_p)
        )

    if strategy == "Momentum Breakout":
        prior_20_high = float(df["High"].iloc[max(0, i - 20) : i].max())
        return (
            close > ema20 > sma50 > sma200
            and pct_52w >= -8.0
            and close >= prior_20_high * 0.995
            and (rel_vol >= 1.25 or contraction <= 0.6)
        )

    # Mean Reversion
    candle_range = max(float(row["High"]) - float(row["Low"]), 1e-6)
    close_pos = (close - float(row["Low"])) / candle_range
    return (
        rsi <= 35.0
        and close <= bb_lower * 1.02
        and close >= sma200 * 0.94
        and (close_pos >= 0.45 or rsi > rsi_prev)
    )


def backtest_stock(
    df: pd.DataFrame,
    strategy: str,
    use_trailing_exit: bool = True,
    round_trip_cost_pct: float = 0.35,
) -> List[float]:
    """Simulate non-overlapping swing trades returning net R-multiples after cost/slippage drag."""
    if df is None or len(df) < 210:
        return []

    r_results: List[float] = []
    n = len(df)
    time_stop = 7 if strategy == "Mean Reversion" else (15 if strategy == "Momentum Breakout" else 12)
    i = 200  # Wait for 200 SMA warmup

    while i < n - 2:
        if not _signal_for_row(df, i, strategy):
            i += 1
            continue

        entry = float(df["Close"].iloc[i])
        atr = max(float(df["ATR_14"].iloc[i]), entry * 0.005)
        recent_low = float(df["Low"].iloc[max(0, i - 9) : i + 1].min())
        if strategy == "Mean Reversion":
            stop_loss = max(entry - 2.4 * atr, min(recent_low * 0.99, entry - 1.4 * atr))
        else:
            stop_loss = min(entry - 1.0 * atr, max(recent_low * 0.99, entry - 1.65 * atr))
        risk = max(entry - stop_loss, entry * 0.01)
        target_1 = entry + 2.0 * risk
        target_2 = entry + 3.0 * risk
        cost_r = ((round_trip_cost_pct / 100.0) * entry) / risk

        exit_bar = min(n - 1, i + time_stop)
        t1_hit = False
        realized_r = 0.0

        for j in range(i + 1, min(n, i + time_stop + 1)):
            bar_low = float(df["Low"].iloc[j])
            bar_high = float(df["High"].iloc[j])
            bar_close = float(df["Close"].iloc[j])
            bar_ema20 = float(df["EMA_20"].iloc[j]) if not pd.isna(df["EMA_20"].iloc[j]) else entry

            if not t1_hit:
                # Conservative: check stop-loss before T1 if both inside same bar
                if bar_low <= stop_loss:
                    realized_r = -1.0
                    exit_bar = j
                    break
                if bar_high >= target_1:
                    if not use_trailing_exit:
                        realized_r = 2.0
                        exit_bar = j
                        break
                    # Book 50% at 2.0R and move SL to breakeven on remaining 50%
                    t1_hit = True
                    realized_r += 0.5 * 2.0
                    stop_loss = entry
                    if bar_high >= target_2:
                        realized_r += 0.5 * 3.0
                        exit_bar = j
                        break
            else:
                # Remaining 50%: stop at breakeven, T2 at 3R, or trail below 20 EMA close
                if bar_low <= stop_loss:
                    exit_bar = j
                    break
                if bar_high >= target_2:
                    realized_r += 0.5 * 3.0
                    exit_bar = j
                    break
                if bar_close < bar_ema20:
                    realized_r += 0.5 * ((bar_close - entry) / risk)
                    exit_bar = j
                    break
        else:
            final_close = float(df["Close"].iloc[exit_bar])
            rem_weight = 0.5 if t1_hit else 1.0
            realized_r += rem_weight * ((final_close - entry) / risk)

        r_results.append(round(realized_r - cost_r, 3))
        i = exit_bar + 1

    return r_results


def summarize_r_trades(strategy: str, trades_r: List[float]) -> BacktestSummary:
    if not trades_r:
        return BacktestSummary(strategy, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0)

    wins = sum(1 for r in trades_r if r > 0)
    losses = len(trades_r) - wins
    gross_win = sum(r for r in trades_r if r > 0)
    gross_loss = abs(sum(r for r in trades_r if r < 0))
    pf = gross_win / gross_loss if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)

    equity = 0.0
    peak = 0.0
    max_dd = 0.0
    for r in trades_r:
        equity += r
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)

    return BacktestSummary(
        strategy=strategy,
        trades=len(trades_r),
        wins=wins,
        losses=losses,
        win_rate_pct=round((wins / len(trades_r)) * 100.0, 1),
        avg_r=round(sum(trades_r) / len(trades_r), 2),
        total_r=round(sum(trades_r), 2),
        profit_factor=round(min(99.0, pf), 2),
        max_drawdown_r=round(max_dd, 2),
    )


def backtest_universe(indicator_frames: Dict[str, pd.DataFrame]) -> List[BacktestSummary]:
    """Run 1-year walk-forward backtests across all 3 swing strategies over the scanned universe."""
    strategies = ["Trend Pullback", "Momentum Breakout", "Mean Reversion"]
    summaries: List[BacktestSummary] = []
    for strat in strategies:
        all_r: List[float] = []
        for df in indicator_frames.values():
            all_r.extend(backtest_stock(df, strat))
        summaries.append(summarize_r_trades(strat, all_r))
    return summaries
