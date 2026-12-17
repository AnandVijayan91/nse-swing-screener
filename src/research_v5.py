"""Research-only v5 Early Entry / Early Watch layer.

Causal: every feature uses bars up to and including the signal close.
This module never changes Strategy v3/v4 actions.  Backtests may opt in
to a v5 mode explicitly; the live app uses it only as a labelled watch
stage (Building base / Near breakout / Extended — do not chase).
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional


def _f(value, default=0.0):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(out) or math.isinf(out) else out


def _slice(frame, day=None):
    if frame is None or len(frame) == 0:
        return None
    if day is None:
        return frame.iloc[-70:]
    try:
        idx = frame.index.get_loc(day)
        if isinstance(idx, slice):
            idx = idx.stop - 1
        return frame.iloc[max(0, int(idx) - 69): int(idx) + 1]
    except Exception:
        return frame.iloc[-70:]


def annotate_early_entry(candidates: List, frames: Optional[Dict] = None, day=None) -> Dict:
    """Annotate candidates in-place with causal early-entry features.

    ``frames`` maps symbol or yf_ticker to an indicator frame.  When a
    frame is unavailable, candidate fields alone still produce a safe
    (usually empty) stage, so old cached objects fail closed.
    """
    frames = frames or {}
    counts = {"Building base": 0, "Near breakout": 0, "Extended — do not chase": 0, "": 0}
    for s in candidates:
        raw_frame = frames.get(getattr(s, "symbol", ""))
        if raw_frame is None:
            raw_frame = frames.get(getattr(s, "yf_ticker", ""))
        frame = _slice(raw_frame, day)
        close = _f(getattr(s, "close", 0))
        ema20 = _f(getattr(s, "ema_20", 0), close)
        extension = ((close / ema20) - 1.0) * 100.0 if ema20 > 0 else 0.0
        dist52 = _f(getattr(s, "pct_from_52w_high", -100), -100)
        prior20_high = close
        prior60_high = close
        prior10_high = close
        base_low_20 = close
        range10 = range20 = 99.0
        dryup = 1.0
        rs_rising = False
        higher_lows = False
        atr_contraction = 1.0
        if frame is not None and len(frame) >= 25 and close > 0:
            tail = frame
            high = tail["High"].astype(float)
            low = tail["Low"].astype(float)
            volume = tail["Volume"].astype(float)
            prior20_high = _f(high.iloc[-21:-1].max(), close)
            prior60_high = _f(high.iloc[-61:-1].max(), close) if len(frame) >= 61 else prior20_high
            prior10_high = _f(high.iloc[-11:-1].max(), close)
            base_low_20 = _f(low.iloc[-20:].min(), close)
            range10 = (_f(high.iloc[-10:].max()) - _f(low.iloc[-10:].min())) / close * 100.0
            range20 = (_f(high.iloc[-20:].max()) - _f(low.iloc[-20:].min())) / close * 100.0
            recent_vol = _f(volume.iloc[-5:].mean())
            prior_vol = _f(volume.iloc[-25:-5].mean())
            dryup = recent_vol / prior_vol if prior_vol > 0 else 1.0
            higher_lows = _f(low.iloc[-10:].min()) > _f(low.iloc[-20:-10].min())
            if "RS_20D_Pct" in frame and "RS_60D_Pct" in frame and len(frame) >= 12:
                comp = 0.65 * tail["RS_60D_Pct"].iloc[-12:].astype(float) + 0.35 * tail["RS_20D_Pct"].iloc[-12:].astype(float)
                rs_rising = _f(comp.iloc[-1]) > _f(comp.iloc[-11])
            if "ATR_Pct" in frame and len(frame) >= 21:
                atr_now = _f(tail["ATR_Pct"].iloc[-1])
                atr_then = _f(tail["ATR_Pct"].iloc[-21])
                atr_contraction = atr_now / atr_then if atr_then > 0 else 1.0
        dist20 = ((close / prior20_high) - 1.0) * 100.0 if prior20_high > 0 else 0.0
        dist60 = ((close / prior60_high) - 1.0) * 100.0 if prior60_high > 0 else 0.0
        rsi = _f(getattr(s, "rsi_14", 50), 50)
        rel_vol = _f(getattr(s, "rel_volume", 0))
        rs_pct = _f(getattr(s, "research_rs_percentile", 50), 50)
        rs20 = _f(getattr(s, "rs_20d_pct", 0))
        ret5 = _f(getattr(s, "ret_5d_pct", 0))
        above_stack = bool(getattr(s, "above_ema20", False) and getattr(s, "above_sma50", False)
                           and getattr(s, "above_sma200", False))
        above_long = bool(getattr(s, "above_sma50", False) and getattr(s, "above_sma200", False))
        tight = bool(range20 <= 13.0 and (_f(getattr(s, "contraction_ratio", 1), 1) <= 0.65
                                          or _f(getattr(s, "bb_width_pct", 99), 99) <= 9.0
                                          or atr_contraction <= 0.9))
        extended = bool(extension >= 6.0 or rsi >= 72.0 or ret5 >= 8.0)
        # Transparent 0-100 early score; not a probability.
        score = 0.0
        score += 20 if above_stack else (10 if above_long else 0)
        score += 20 if dist52 >= -3 else (15 if dist52 >= -8 else (7 if dist52 >= -12 else 0))
        score += 15 if tight else (7 if range20 <= 16 else 0)
        score += 15 if rs_pct >= 70 else (10 if rs_pct >= 50 else (6 if rs_rising and rs20 > -2 else 0))
        score += 10 if dryup <= 0.85 else (5 if dryup <= 1.05 else 0)
        score += 10 if higher_lows else 0
        score += 10 if 45 <= rsi <= 68 and extension <= 5 else (4 if rsi < 72 and extension < 6 else 0)
        if extended:
            stage = "Extended — do not chase"
        elif above_stack and dist52 >= -3.5 and dist20 >= -2.0 and tight and score >= 62:
            stage = "Near breakout"
        elif above_long and -8.5 <= dist52 < -3.5 and tight and score >= 55:
            stage = "Building base"
        elif above_stack and -8.5 <= dist52 and tight and score >= 62:
            stage = "Building base"
        else:
            stage = ""
        trigger = bool(
            stage == "Near breakout"
            and _f(getattr(s, "turnover_cr", 0)) >= 25.0
            and rel_vol >= 0.8
            and (close >= prior10_high * 0.995 or bool(getattr(s, "confirmation_candle", False)))
            and (rs_pct >= 50 or (rs_rising and rs20 > 0))
            and not extended
        )
        anticipation = bool(
            stage in {"Building base", "Near breakout"}
            and score >= 68
            and _f(getattr(s, "turnover_cr", 0)) >= 25.0
            and above_stack
            and (rs_pct >= 50 or (rs_rising and rs20 > -2))
            and not extended
        )
        reasons = []
        if stage:
            reasons.append(f"{dist52:.1f}% from 52-week high")
            reasons.append(f"20-day base range {range20:.1f}%")
            reasons.append(f"RS percentile {rs_pct:.0f}" + (" and rising" if rs_rising else ""))
            if dryup <= 0.85:
                reasons.append(f"volume dry-up {dryup:.2f}x")
            if extended:
                reasons.append(f"extended {extension:+.1f}% above 20 EMA, RSI {rsi:.0f}")
        s.research_v5_stage = stage
        s.research_v5_score = round(score, 1)
        s.research_v5_trigger = trigger
        s.research_v5_anticipation = anticipation
        s.research_v5_extended = extended
        s.research_v5_extension_ema20_pct = round(extension, 2)
        s.research_v5_dist_prior20_high_pct = round(dist20, 2)
        s.research_v5_dist_prior60_high_pct = round(dist60, 2)
        s.research_v5_base_range20_pct = round(range20, 2)
        s.research_v5_base_range10_pct = round(range10, 2)
        s.research_v5_volume_dryup = round(dryup, 2)
        s.research_v5_rs_rising = bool(rs_rising)
        s.research_v5_pivot = round(prior20_high, 2)
        s.research_v5_base_low = round(base_low_20, 2)
        s.research_v5_reasons = reasons
        counts[stage] = counts.get(stage, 0) + 1
    return {"count": len(candidates), "stage_counts": counts,
            "triggers": sum(bool(getattr(s, "research_v5_trigger", False)) for s in candidates),
            "anticipation": sum(bool(getattr(s, "research_v5_anticipation", False)) for s in candidates)}
