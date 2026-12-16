"""Reliability statistics for Swing Helper backtest trades."""
from __future__ import annotations
import random, statistics
from typing import Iterable, List

def monte_carlo_trade_sequence(net_pnls: Iterable[float], initial_capital: float = 200000.0, simulations: int = 10000, seed: int = 42, fd_rate_pct: float = 6.25, years: float = 4.0) -> dict:
    pnls = [float(x) for x in net_pnls]
    if not pnls:
        return {"simulations": 0}
    rng = random.Random(seed)
    finals=[]; drawdowns=[]; losing_streaks=[]
    fd_final = initial_capital * ((1 + fd_rate_pct/100.0) ** years)
    for _ in range(simulations):
        sample=[rng.choice(pnls) for _ in pnls]
        equity=initial_capital; peak=equity; max_dd=0.0; streak=0; max_streak=0
        for pnl in sample:
            equity += pnl; peak=max(peak,equity)
            if peak>0: max_dd=max(max_dd,(peak-equity)/peak*100.0)
            streak = streak+1 if pnl<0 else 0
            max_streak=max(max_streak,streak)
        finals.append(equity); drawdowns.append(max_dd); losing_streaks.append(max_streak)
    finals.sort(); drawdowns.sort(); losing_streaks.sort()
    def pct(values, q): return values[min(len(values)-1,max(0,int(q*len(values))))]
    return {
        "simulations": simulations, "trades_per_simulation": len(pnls),
        "median_final_equity": round(pct(finals,.50),2),
        "p10_final_equity": round(pct(finals,.10),2),
        "p90_final_equity": round(pct(finals,.90),2),
        "probability_profit_pct": round(100*sum(x>initial_capital for x in finals)/simulations,1),
        "probability_beat_fd_pct": round(100*sum(x>fd_final for x in finals)/simulations,1),
        "fd_final_equity": round(fd_final,2),
        "median_max_drawdown_pct": round(pct(drawdowns,.50),2),
        "p90_max_drawdown_pct": round(pct(drawdowns,.90),2),
        "probability_drawdown_20_pct": round(100*sum(x>=20 for x in drawdowns)/simulations,1),
        "median_longest_losing_streak": int(pct(losing_streaks,.50)),
        "p90_longest_losing_streak": int(pct(losing_streaks,.90)),
    }
