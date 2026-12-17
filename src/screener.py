"""Multi-strategy NSE swing trading screener powered by yfinance."""

from __future__ import annotations

import json
import math
import pickle
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

from src.indicators import compute_indicators
from src.nse_bhavcopy import apply_bhavcopy_to_frame, fetch_latest_bhavcopy
from src.nse_universe import StockMeta, build_sector_lookup, strip_exchange_suffix, to_yf_ticker

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OHLCV_CACHE_FILE = DATA_DIR / "ohlcv_cache.pkl"
EARNINGS_CACHE_FILE = DATA_DIR / "earnings_cache.json"
OHLCV_CACHE_TTL_SECONDS = 20 * 60  # 20 minutes


@dataclass
class MarketRegime:
    nifty_close: float
    nifty_sma50: float
    nifty_sma200: float
    nifty_rsi14: float
    nifty_ret_20d: float
    india_vix: Optional[float]
    regime_label: str
    regime_advice: str
    updated_at: float


@dataclass
class ScreenedStock:
    symbol: str
    yf_ticker: str
    name: str
    sector: str
    close: float
    change_1d_pct: float
    ret_5d_pct: float
    ret_20d_pct: float
    ret_60d_pct: float
    rs_20d_pct: float
    rs_60d_pct: float
    rsi_14: float
    adx_14: float
    atr_14: float
    atr_pct: float
    rel_volume: float
    turnover_cr: float
    pct_from_52w_high: float
    bb_width_pct: float
    contraction_ratio: float
    above_ema20: bool
    above_sma50: bool
    above_sma200: bool
    trend_pullback_score: float
    momentum_breakout_score: float
    mean_reversion_score: float
    best_setup: str
    best_setup_score: float
    entry_price: float
    stop_loss: float
    target_1: float
    target_2: float
    risk_pct: float
    reward_risk: float
    reasons: List[str] = field(default_factory=list)
    ema_20: float = 0.0
    sma_50: float = 0.0
    sma_200: float = 0.0
    macd_hist: float = 0.0
    action_signal: str = "WATCHLIST"
    order_type: str = ""
    entry_zone_low: float = 0.0
    entry_zone_high: float = 0.0
    when_to_enter: str = ""
    when_to_exit: str = ""
    holding_window: str = ""
    trailing_stop_rule: str = ""
    time_stop_days: int = 12
    invalidation_rule: str = ""
    target_1_pct: float = 0.0
    target_2_pct: float = 0.0
    personal_fit_score: float = 0.0
    fit_notes: List[str] = field(default_factory=list)
    rank: int = 0
    overall_rank_score: float = 0.0
    suggested_qty: int = 0
    capital_required: float = 0.0
    max_risk_inr: float = 0.0
    expected_profit_t1: float = 0.0
    expected_profit_t2: float = 0.0
    copy_card_text: str = ""
    weekly_trend: str = "Neutral"
    affordable: bool = True
    earnings_warning: str = ""
    dividend_warning: str = ""
    resistance_6m: float = 0.0
    resistance_warning: str = ""
    est_charges_t1: float = 0.0
    net_profit_t1: float = 0.0
    net_profit_t2: float = 0.0
    breakeven_price: float = 0.0
    sector_crowded: bool = False
    weekly_rsi_14: float = 0.0
    weekly_higher_high: bool = False
    prev_day_volume: float = 0.0
    prev_week_volume: float = 0.0
    pct_from_250d_high: float = -100.0
    history_bars: int = 0
    near_52w_preset: bool = False
    price_date: str = ""
    data_source: str = "Yahoo Finance"
    # Strategy v3 causal entry-confirmation fields (signal day only).
    close_location_pct: float = 0.0
    bullish_engulfing: bool = False
    close_above_prev_high: bool = False
    rsi_rising: bool = False
    confirmation_candle: bool = False
    confirmation_reason: str = ""
    # Research v4 context (annotation only; never changes v3 action).
    research_rs_composite: float = 0.0
    research_rs_percentile: float = 50.0
    research_sector_rs: float = 0.0
    research_sector_percentile: float = 50.0
    research_breadth_score: float = 0.0
    # Research v5 early-entry context (annotation only; never changes v3/v4 action).
    research_v5_stage: str = ""
    research_v5_score: float = 0.0
    research_v5_trigger: bool = False
    research_v5_anticipation: bool = False
    research_v5_extended: bool = False
    research_v5_extension_ema20_pct: float = 0.0
    research_v5_dist_prior20_high_pct: float = 0.0
    research_v5_dist_prior60_high_pct: float = 0.0
    research_v5_base_range20_pct: float = 0.0
    research_v5_base_range10_pct: float = 0.0
    research_v5_volume_dryup: float = 1.0
    research_v5_rs_rising: bool = False
    research_v5_pivot: float = 0.0
    research_v5_base_low: float = 0.0
    research_v5_reasons: List[str] = field(default_factory=list)


def _extract_ticker_df(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Safely extract single-ticker OHLCV DataFrame regardless of yfinance MultiIndex layout."""
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = set(raw.columns.get_level_values(0))
        lvl1 = set(raw.columns.get_level_values(1)) if raw.columns.nlevels > 1 else set()
        if ticker in lvl0:
            sub = raw[ticker].copy()
        elif ticker in lvl1:
            sub = raw.xs(ticker, level=1, axis=1).copy()
        elif "Close" in lvl0:
            sub = raw.copy()
            sub.columns = sub.columns.get_level_values(0)
        elif "Close" in lvl1:
            sub = raw.copy()
            sub.columns = sub.columns.get_level_values(1)
        else:
            return pd.DataFrame()
    else:
        sub = raw.copy()

    if "Close" not in sub.columns:
        return pd.DataFrame()
    # Yahoo sometimes publishes today's Open/High/Low/Volume before Close.
    # Keep that final incomplete bar so download_ohlcv_batch can repair Close
    # from fast_info instead of silently showing the previous day as current.
    cleaned = sub.dropna(subset=["Close"]).copy()
    if len(sub) and pd.isna(sub.iloc[-1].get("Close")):
        last = sub.iloc[-1]
        if pd.notna(last.get("Volume")) and float(last.get("Volume") or 0) > 0:
            cleaned = pd.concat([cleaned, sub.tail(1)])
    return cleaned


def _load_ohlcv_cache() -> Dict[str, dict]:
    if not OHLCV_CACHE_FILE.exists():
        return {}
    try:
        data = pickle.loads(OHLCV_CACHE_FILE.read_bytes())
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_ohlcv_cache(cache: Dict[str, dict]) -> None:
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        OHLCV_CACHE_FILE.write_bytes(pickle.dumps(cache))
    except Exception:
        pass


def fetch_market_regime(force_refresh: bool = False) -> MarketRegime:
    """Fetch Nifty 50 and India VIX to determine the broader NSE market regime."""
    now = time.time()
    cache = _load_ohlcv_cache()
    cached_regime = cache.get("__regime__")
    if (
        not force_refresh
        and isinstance(cached_regime, dict)
        and (now - float(cached_regime.get("ts", 0)) < OHLCV_CACHE_TTL_SECONDS)
        and isinstance(cached_regime.get("value"), MarketRegime)
    ):
        return cached_regime["value"]

    nifty_raw = yf.download("^NSEI", period="1y", interval="1d", progress=False, auto_adjust=True)
    nifty_df = _extract_ticker_df(nifty_raw, "^NSEI")

    vix_val: Optional[float] = None
    try:
        vix_raw = yf.download("^INDIAVIX", period="1mo", interval="1d", progress=False, auto_adjust=True)
        vix_df = _extract_ticker_df(vix_raw, "^INDIAVIX")
        if not vix_df.empty:
            vix_val = float(vix_df["Close"].dropna().iloc[-1])
    except Exception:
        vix_val = None

    if nifty_df.empty:
        return MarketRegime(
            nifty_close=0.0,
            nifty_sma50=0.0,
            nifty_sma200=0.0,
            nifty_rsi14=50.0,
            nifty_ret_20d=0.0,
            india_vix=vix_val,
            regime_label="Unknown (Data Unavailable)",
            regime_advice="Unable to fetch Nifty 50 benchmark; review individual charts carefully.",
            updated_at=now,
        )

    ind = compute_indicators(nifty_df)
    last = ind.iloc[-1]
    close = float(last["Close"])
    sma50 = float(last["SMA_50"]) if not pd.isna(last["SMA_50"]) else close
    sma200 = float(last["SMA_200"]) if not pd.isna(last["SMA_200"]) else close
    rsi14 = float(last["RSI_14"]) if not pd.isna(last["RSI_14"]) else 50.0
    ret20 = float(last["Ret_20D_Pct"]) if not pd.isna(last["Ret_20D_Pct"]) else 0.0

    if close > sma50 and sma50 > sma200:
        label = "Bullish Uptrend"
        advice = "Favor Trend Pullback and Momentum Breakout setups with full position sizing."
    elif close > sma200:
        label = "Sideways / Choppy Uptrend"
        advice = "Be selective: Trend Pullbacks near key EMAs and Oversold bounces outperform breakouts."
    else:
        label = "Cautious / Bearish"
        advice = "Market below 200 SMA: tighten stops, reduce size, and focus on Mean Reversion or defensive leaders."

    if vix_val is not None and vix_val > 20.0:
        advice += f" India VIX is elevated ({vix_val:.1f})—use wider ATR stops and smaller share size."

    regime_obj = MarketRegime(
        nifty_close=round(close, 2),
        nifty_sma50=round(sma50, 2),
        nifty_sma200=round(sma200, 2),
        nifty_rsi14=round(rsi14, 1),
        nifty_ret_20d=round(ret20, 2),
        india_vix=round(vix_val, 2) if vix_val is not None else None,
        regime_label=label,
        regime_advice=advice,
        updated_at=now,
    )
    cache["__regime__"] = {"ts": now, "value": regime_obj}
    _save_ohlcv_cache(cache)
    return regime_obj



def repair_incomplete_close(ticker: str, frame: pd.DataFrame) -> pd.DataFrame:
    """Fill Yahoo's missing latest Close from its last traded price."""
    if frame.empty or pd.notna(frame.iloc[-1].get("Close")):
        return frame
    try:
        info = yf.Ticker(ticker).fast_info
        last_price = float(info.get("lastPrice") or 0)
    except Exception:
        info = {}
        last_price = 0.0
    if last_price <= 0:
        return frame.dropna(subset=["Close"]).copy()
    repaired = frame.copy()
    values = {
        "Open": info.get("open") or last_price,
        "High": info.get("dayHigh") or last_price,
        "Low": info.get("dayLow") or last_price,
        "Close": last_price,
    }
    for column, value in values.items():
        if column in repaired.columns and pd.isna(repaired.iloc[-1].get(column)):
            repaired.iloc[-1, repaired.columns.get_loc(column)] = float(value)
    return repaired


def download_ohlcv_batch(
    tickers: List[str],
    period: str = "1y",
    chunk_size: int = 50,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    force_refresh: bool = False,
) -> Tuple[Dict[str, pd.DataFrame], pd.Series]:
    """Download daily OHLCV for Yahoo Finance tickers plus ^NSEI, using a 20-min disk cache."""
    unique_tickers = list(dict.fromkeys(to_yf_ticker(t) for t in tickers if t.strip()))
    all_to_fetch = unique_tickers + (["^NSEI"] if "^NSEI" not in unique_tickers else [])

    now = time.time()
    cache = _load_ohlcv_cache()
    frames: Dict[str, pd.DataFrame] = {}
    missing_or_stale: List[str] = []

    for t in all_to_fetch:
        entry = cache.get(t)
        if (
            not force_refresh
            and period == "1y"
            and isinstance(entry, dict)
            and (now - float(entry.get("ts", 0)) < OHLCV_CACHE_TTL_SECONDS)
            and isinstance(entry.get("df"), pd.DataFrame)
            and not entry["df"].empty
        ):
            frames[t] = entry["df"]
        else:
            missing_or_stale.append(t)

    if missing_or_stale:
        total_chunks = max(1, math.ceil(len(missing_or_stale) / chunk_size))
        for idx in range(0, len(missing_or_stale), chunk_size):
            chunk = missing_or_stale[idx : idx + chunk_size]
            chunk_num = idx // chunk_size + 1
            if progress_cb:
                progress_cb(
                    min(0.85, (chunk_num - 1) / total_chunks * 0.85),
                    f"Downloading NSE price data (batch {chunk_num}/{total_chunks})...",
                )
            try:
                raw = yf.download(
                    chunk,
                    period=period,
                    interval="1d",
                    group_by="ticker",
                    threads=True,
                    progress=False,
                    auto_adjust=True,
                )
            except Exception:
                continue

            if raw is None or raw.empty:
                continue

            for t in chunk:
                sub = repair_incomplete_close(t, _extract_ticker_df(raw, t))
                if not sub.empty:
                    frames[t] = sub
                    if period == "1y":
                        cache[t] = {"ts": now, "df": sub}

        if period == "1y":
            _save_ohlcv_cache(cache)

    # Official NSE EOD overlay for every equity. Yahoo remains the historical
    # source, but the latest bar is aligned to NSE bhavcopy when published.
    snapshot = fetch_latest_bhavcopy(force_refresh=force_refresh)
    if snapshot:
        for ticker in list(frames):
            if ticker == "^NSEI":
                continue
            aligned, applied = apply_bhavcopy_to_frame(strip_exchange_suffix(ticker), frames[ticker], snapshot)
            if applied:
                aligned.attrs["data_source"] = f"NSE bhavcopy {snapshot.trade_date.isoformat()} + Yahoo history"
                frames[ticker] = aligned

    bench_df = frames.pop("^NSEI", pd.DataFrame())
    bench_close = bench_df["Close"].astype(float) if not bench_df.empty else pd.Series(dtype=float)
    return frames, bench_close


def _safe_float(val: object, default: float = 0.0) -> float:
    try:
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return default


def evaluate_stock(
    meta: StockMeta,
    raw_df: pd.DataFrame,
    bench_close: Optional[pd.Series] = None,
) -> Optional[Tuple[ScreenedStock, pd.DataFrame]]:
    """Compute indicators and score all 3 swing trading setups for one NSE stock."""
    if raw_df is None or len(raw_df) < 60:
        return None
    df = compute_indicators(raw_df, benchmark_close=bench_close)
    stock = evaluate_indicator_frame(meta, df)
    return (stock, df) if stock else None


def evaluate_indicator_frame(
    meta: StockMeta,
    df: pd.DataFrame,
) -> Optional[ScreenedStock]:
    """Score one stock from precomputed causal indicators.

    Historical backtests slice the indicator frame at each signal date and
    call this same function, so the tested pick logic matches the live app.
    """
    if df is None or len(df) < 60:
        return None
    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) >= 2 else last

    close = _safe_float(last["Close"])
    open_p = _safe_float(last["Open"], close)
    high = _safe_float(last["High"], close)
    low = _safe_float(last["Low"], close)
    if close <= 0:
        return None

    ema20 = _safe_float(last["EMA_20"], close)
    sma50 = _safe_float(last["SMA_50"], close)
    sma200 = _safe_float(last["SMA_200"], close)
    sma200_prev20 = _safe_float(df["SMA_200"].iloc[-21], sma200) if len(df) >= 21 else sma200
    rsi14 = _safe_float(last["RSI_14"], 50.0)
    rsi_prev = _safe_float(prev["RSI_14"], rsi14)
    adx14 = _safe_float(last["ADX_14"], 15.0)
    atr14 = max(_safe_float(last["ATR_14"], close * 0.02), close * 0.005)
    atr_pct = _safe_float(last["ATR_Pct"], (atr14 / close) * 100.0)
    rel_vol = _safe_float(last["Rel_Volume"], 1.0)
    turnover_cr = _safe_float(last["Turnover_Cr"], 0.0)
    macd_hist = _safe_float(last["MACD_Hist"], 0.0)
    macd_hist_prev = _safe_float(prev["MACD_Hist"], 0.0)
    bb_lower = _safe_float(last["BB_Lower"], close * 0.95)
    bb_upper = _safe_float(last["BB_Upper"], close * 1.05)
    bb_width = _safe_float(last["BB_Width_Pct"], 10.0)
    pct_52w = _safe_float(last["Pct_From_52W_High"], -15.0)
    pct_250d = _safe_float(last.get("Pct_From_250D_High"), -100.0)
    weekly_rsi = _safe_float(last.get("Weekly_RSI_14"), 100.0)
    weekly_higher_high = bool(last.get("Weekly_Higher_High", False))
    prev_day_volume = _safe_float(last.get("Prev_Day_Volume"), 0.0)
    prev_week_volume = _safe_float(last.get("Prev_Week_Volume"), 0.0)
    history_bars = int(_safe_float(last.get("History_Bars"), len(df)))
    contraction = _safe_float(last["Contraction_Ratio"], 0.7)
    rs_20 = _safe_float(last["RS_20D_Pct"], 0.0)
    rs_60 = _safe_float(last["RS_60D_Pct"], 0.0)

    # Strategy v3 confirmation candle: buyers must prove themselves on the
    # signal day itself. All inputs are from the signal day or earlier.
    prev_open = _safe_float(prev["Open"], close)
    prev_close = _safe_float(prev["Close"], close)
    prev_high = _safe_float(prev["High"], close)
    day_range = max(high - low, 1e-6)
    close_location = (close - low) / day_range
    bullish_engulfing = bool(close > open_p and prev_close < prev_open and close >= prev_open and open_p <= prev_close)
    close_above_prev_high = bool(close > prev_high)
    rsi_rising = bool(rsi14 > rsi_prev)
    confirmation_candle = bool(
        close > open_p
        and close > prev_close
        and close_location >= 0.65
        and (close_above_prev_high or bullish_engulfing)
    )
    if confirmation_candle:
        confirmation_reason = (
            "Confirmation candle: strong close in top of day range"
            + (" above previous day high" if close_above_prev_high else " (bullish engulfing)")
        )
    else:
        confirmation_reason = "No confirmation candle yet: wait for a strong bullish close above the previous day high"

    above_ema20 = close > ema20
    above_sma50 = close > sma50
    above_sma200 = close > sma200
    weekly_uptrend = bool(last.get("Weekly_Uptrend", False))
    weekly_ema30 = _safe_float(last.get("Weekly_EMA_30"), sma200)
    weekly_trend = "Bullish" if weekly_uptrend else ("Bearish" if close < weekly_ema30 else "Neutral")

    # --- 1. TREND PULLBACK SCORE (0-100) ---
    tp_score = 0.0
    tp_reasons: List[str] = []
    if above_sma50 and above_sma200:
        tp_score += 25
        if sma50 > sma200:
            tp_score += 10
            tp_reasons.append("Stage-2 uptrend (50 SMA > 200 SMA)")
        if sma200 >= sma200_prev20:
            tp_score += 5
    elif above_sma200:
        tp_score += 10

    dist_ema20_pct = ((close - ema20) / ema20) * 100.0 if ema20 > 0 else 99.0
    if -2.5 <= dist_ema20_pct <= 3.5:
        tp_score += 25
        tp_reasons.append(f"Pullback near 20 EMA ({dist_ema20_pct:+.1f}%)")
    elif -5.0 <= dist_ema20_pct < -2.5 and above_sma50:
        tp_score += 15
        tp_reasons.append("Testing 20-50 MA support zone")

    if 40.0 <= rsi14 <= 60.0:
        tp_score += 15
        if rsi14 >= rsi_prev or close > open_p:
            tp_score += 10
            tp_reasons.append(f"RSI reset & curling up ({rsi14:.1f})")
    elif 35.0 <= rsi14 < 40.0 and above_sma200:
        tp_score += 8

    if adx14 >= 18.0:
        tp_score += 5
    if rs_60 > 0:
        tp_score += 5
        tp_reasons.append(f"Outperforming Nifty 50 (+{rs_60:.1f}% over 60D)")
    if weekly_uptrend:
        tp_score += 4
        tp_reasons.append("Weekly trend aligned (Bullish)")

    # --- 2. MOMENTUM BREAKOUT SCORE (0-100) ---
    mb_score = 0.0
    mb_reasons: List[str] = []
    if above_ema20 and above_sma50 and above_sma200:
        mb_score += 25
        mb_reasons.append("Bullish MA stack (Price > 20E > 50S > 200S)")
    elif above_ema20 and above_sma50:
        mb_score += 12

    if pct_52w >= -5.0:
        mb_score += 25
        mb_reasons.append(f"Near 52W High ({pct_52w:+.1f}%)")
    elif pct_52w >= -12.0:
        mb_score += 15
        mb_reasons.append(f"Within 12% of 52W High ({pct_52w:+.1f}%)")

    prior_20_high = _safe_float(df["High"].iloc[-21:-1].max(), close) if len(df) >= 21 else high
    if close >= prior_20_high * 0.99:
        mb_score += 15
        mb_reasons.append("Breaking / testing 20-day high")

    if contraction <= 0.60 or bb_width <= 8.5:
        mb_score += 15
        mb_reasons.append(f"Tight consolidation (contraction {contraction:.2f})")

    if rel_vol >= 1.4:
        mb_score += 12
        mb_reasons.append(f"Volume surge ({rel_vol:.1f}x 20D avg)")
    elif rel_vol >= 1.1:
        mb_score += 5

    if macd_hist > 0 and macd_hist >= macd_hist_prev:
        mb_score += 5
    if rs_20 > 2.0:
        mb_score += 3
        mb_reasons.append(f"Strong 20D RS vs Nifty (+{rs_20:.1f}%)")

    # --- 3. OVERSOLD MEAN REVERSION SCORE (0-100) ---
    mr_score = 0.0
    mr_reasons: List[str] = []
    if rsi14 <= 32.0:
        mr_score += 35
        mr_reasons.append(f"Deeply oversold RSI ({rsi14:.1f})")
    elif rsi14 <= 38.0:
        mr_score += 22
        mr_reasons.append(f"Oversold RSI ({rsi14:.1f})")
    elif rsi14 <= 42.0:
        mr_score += 10

    if close <= bb_lower * 1.01:
        mr_score += 25
        mr_reasons.append("At/below Lower Bollinger Band")
    elif close <= bb_lower * 1.03:
        mr_score += 12

    if above_sma200 or close >= sma200 * 0.95:
        mr_score += 20
        mr_reasons.append("Long-term 200 SMA support nearby")

    candle_range = max(high - low, 1e-6)
    close_pos = (close - low) / candle_range
    if close_pos >= 0.45 or rsi14 > rsi_prev:
        mr_score += 12
        mr_reasons.append("Early stabilization / bounce candle")

    if rel_vol >= 1.2:
        mr_score += 8

    # Pick primary setup
    setup_map = {
        "Trend Pullback": (min(100.0, tp_score), tp_reasons),
        "Momentum Breakout": (min(100.0, mb_score), mb_reasons),
        "Mean Reversion": (min(100.0, mr_score), mr_reasons),
    }
    best_setup = max(setup_map, key=lambda k: setup_map[k][0])
    best_score, best_reasons = setup_map[best_setup]

    # Trade plan (ATR-guided stop & targets)
    recent_10d_low = _safe_float(df["Low"].iloc[-10:].min(), close - 1.5 * atr14)
    if best_setup == "Mean Reversion":
        raw_stop = min(recent_10d_low * 0.99, close - 1.4 * atr14)
        stop_loss = max(close - 2.4 * atr14, raw_stop)
        risk = max(close - stop_loss, close * 0.015)
        target_1 = max(close + 2.0 * risk, min(ema20, bb_upper))
        target_2 = close + 3.0 * risk
    elif best_setup == "Momentum Breakout":
        raw_stop = max(recent_10d_low * 0.99, close - 1.75 * atr14)
        stop_loss = min(close - 1.0 * atr14, raw_stop)
        risk = max(close - stop_loss, close * 0.015)
        target_1 = close + 2.0 * risk
        target_2 = close + 3.0 * risk
    else:  # Trend Pullback
        raw_stop = max(recent_10d_low * 0.99, close - 1.6 * atr14)
        stop_loss = min(close - 1.0 * atr14, raw_stop)
        risk = max(close - stop_loss, close * 0.015)
        target_1 = close + 2.0 * risk
        target_2 = close + 3.0 * risk

    stop_loss = max(0.01, stop_loss)
    risk = max(close - stop_loss, 0.01)
    risk_pct = (risk / close) * 100.0
    reward_risk = (target_1 - close) / risk
    t1_pct = ((target_1 - close) / close) * 100.0
    t2_pct = ((target_2 - close) / close) * 100.0

    # 6-month overhead swing high check
    lookback_hi = df["High"].iloc[-126:-5] if len(df) >= 20 else df["High"]
    resistance_6m = _safe_float(lookback_hi.max(), close)
    resistance_warning = ""
    if resistance_6m > close * 1.015 and target_1 > resistance_6m * 1.01:
        resistance_warning = f"6M resistance at ₹{resistance_6m:,.2f} sits before T1 (₹{target_1:,.2f})"

    # Automated Entry Timing & Exit Rules
    if best_setup == "Trend Pullback":
        holding_window = "7-15 Trading Days"
        time_stop_days = 12
        if best_score >= 70.0 and -2.5 <= dist_ema20_pct <= 3.5 and (rsi14 >= rsi_prev - 1.0 or close > open_p):
            action_signal = "ENTER NOW"
            order_type = "Limit Buy (Active Zone)"
            entry_low = round(min(close, ema20) * 0.995, 2)
            entry_high = round(close * 1.005, 2)
            when_to_enter = (
                f"Active pullback near 20 EMA (₹{ema20:,.2f}): enter ₹{entry_low:,.2f}–₹{entry_high:,.2f} "
                f"with RSI {rsi14:.1f}."
            )
        elif best_score >= 50.0 and dist_ema20_pct > 3.5:
            action_signal = "BUY ON DIP"
            order_type = "GTT Limit Buy near 20 EMA"
            entry_low = round(ema20 * 0.99, 2)
            entry_high = round(ema20 * 1.015, 2)
            when_to_enter = (
                f"Slightly extended ({dist_ema20_pct:+.1f}% above 20 EMA): place limit buy on dip to "
                f"₹{entry_low:,.2f}–₹{entry_high:,.2f}."
            )
        else:
            action_signal = "WATCHLIST"
            order_type = "Wait for 20 EMA Reset"
            entry_low = round(ema20 * 0.99, 2)
            entry_high = round(close * 1.005, 2)
            when_to_enter = f"Wait for price > 50 SMA (₹{sma50:,.2f}) and bullish candle near 20 EMA (₹{ema20:,.2f})."
        trailing_rule = (
            f"Book 50% at T1 (₹{target_1:,.2f}), move SL to Entry (₹{close:,.2f}), "
            "and trail rest below 20 EMA daily close."
        )
        invalidation_rule = f"Skip or exit if daily close falls below ₹{stop_loss:,.2f} or 50 SMA (₹{sma50:,.2f})."

    elif best_setup == "Momentum Breakout":
        holding_window = "10-25 Trading Days"
        time_stop_days = 15
        if best_score >= 70.0 and close >= prior_20_high * 0.99 and rel_vol >= 1.2:
            action_signal = "ENTER NOW"
            order_type = "Limit / Market Breakout Buy"
            entry_low = round(prior_20_high * 0.995, 2)
            entry_high = round(close * 1.01, 2)
            when_to_enter = (
                f"Breakout live above 20D high (₹{prior_20_high:,.2f}) on {rel_vol:.1f}x vol: "
                f"enter ₹{entry_low:,.2f}–₹{entry_high:,.2f}."
            )
        elif best_score >= 50.0:
            action_signal = "WAIT FOR BREAKOUT"
            order_type = "GTT / SL-M Buy Trigger"
            entry_low = round(prior_20_high * 1.001, 2)
            entry_high = round(prior_20_high * 1.015, 2)
            when_to_enter = (
                f"Set GTT/SL-M buy trigger at ₹{entry_low:,.2f}–₹{entry_high:,.2f} (above 20D high) "
                "when volume exceeds 1.3x avg."
            )
        else:
            action_signal = "WATCHLIST"
            order_type = "Alert near 20D High"
            entry_low = round(prior_20_high * 1.001, 2)
            entry_high = round(prior_20_high * 1.015, 2)
            when_to_enter = f"Wait for tighter base and volume surge (>1.4x avg) above ₹{prior_20_high:,.2f}."
        trailing_rule = (
            f"Book 50% at T1 (₹{target_1:,.2f}), move SL to Entry (₹{close:,.2f}), "
            "and trail rest below 9 EMA / 20 EMA close."
        )
        invalidation_rule = f"Skip or exit if breakout reverses and closes below ₹{stop_loss:,.2f}."

    else:  # Mean Reversion
        holding_window = "3-7 Trading Days"
        time_stop_days = 7
        if best_score >= 65.0 and (close_pos >= 0.45 or rsi14 > rsi_prev):
            action_signal = "ENTER NOW"
            order_type = "Limit Buy (Oversold Bounce)"
            entry_low = round(min(close, bb_lower) * 0.995, 2)
            entry_high = round(close * 1.005, 2)
            when_to_enter = (
                f"Oversold RSI ({rsi14:.1f}) turning up near Lower BB (₹{bb_lower:,.2f}): "
                f"enter ₹{entry_low:,.2f}–₹{entry_high:,.2f}."
            )
        elif best_score >= 50.0:
            action_signal = "BUY ON DIP"
            order_type = "Limit Buy near Lower BB"
            entry_low = round(bb_lower * 0.99, 2)
            entry_high = round(bb_lower * 1.01, 2)
            when_to_enter = (
                f"Place limit buy on green stabilization candle near Lower BB ₹{entry_low:,.2f}–₹{entry_high:,.2f}."
            )
        else:
            action_signal = "WATCHLIST"
            order_type = "Wait for Reversal Candle"
            entry_low = round(bb_lower * 0.99, 2)
            entry_high = round(close, 2)
            when_to_enter = f"Wait for RSI < 35 and bullish reversal close near Lower BB (₹{bb_lower:,.2f})."
        trailing_rule = (
            f"Book 50-70% at T1 (₹{target_1:,.2f}) or 20 EMA (₹{ema20:,.2f}), "
            "move SL to Entry for remaining shares."
        )
        invalidation_rule = f"Exit immediately if daily close breaks below ₹{stop_loss:,.2f}."

    # Entry zones must always be displayed low-to-high.  Some watchlist
    # formulas anchor the low side to EMA/BB and the high side to close,
    # which can invert when price is below the anchor.
    entry_low, entry_high = sorted((float(entry_low), float(entry_high)))
    if entry_high <= entry_low:
        entry_high = round(entry_low * 1.001, 2)

    # Resistance before Target 1 contradicts an immediate-entry signal.
    if resistance_warning and action_signal == "ENTER NOW":
        action_signal = "WATCHLIST"
        order_type = "Wait for resistance break or dip"
        when_to_enter += " Do not enter immediately: overhead resistance sits before Target 1."

    when_to_exit = (
        f"Hard GTT SL ₹{stop_loss:,.2f} (-{risk_pct:.1f}%). "
        f"T1 ₹{target_1:,.2f} (+{t1_pct:.1f}%) | T2 ₹{target_2:,.2f} (+{t2_pct:.1f}%). "
        "Use the holding-period plan time stop shown for your profile."
    )

    near_52w_preset = bool(
        history_bars >= 250
        and pct_250d >= -25.0
        and close > 20.0
        and prev_day_volume > 70_000
        and close > ema20
        and weekly_rsi < 85.0
        and weekly_higher_high
        and prev_week_volume > 200_000
    )

    screened = ScreenedStock(
        symbol=meta.symbol,
        yf_ticker=meta.yf_ticker,
        name=meta.name,
        sector=meta.sector,
        close=round(close, 2),
        price_date=str(df.index[-1].date()) if hasattr(df.index[-1], "date") else str(df.index[-1]),
        data_source=str(df.attrs.get("data_source", "Yahoo Finance")),
        change_1d_pct=round(_safe_float(last["Ret_1D_Pct"]), 2),
        ret_5d_pct=round(_safe_float(last["Ret_5D_Pct"]), 2),
        ret_20d_pct=round(_safe_float(last["Ret_20D_Pct"]), 2),
        ret_60d_pct=round(_safe_float(last["Ret_60D_Pct"]), 2),
        rs_20d_pct=round(rs_20, 2),
        rs_60d_pct=round(rs_60, 2),
        rsi_14=round(rsi14, 1),
        adx_14=round(adx14, 1),
        atr_14=round(atr14, 2),
        atr_pct=round(atr_pct, 2),
        rel_volume=round(rel_vol, 2),
        turnover_cr=round(turnover_cr, 2),
        pct_from_52w_high=round(pct_52w, 2),
        bb_width_pct=round(bb_width, 2),
        contraction_ratio=round(contraction, 2),
        above_ema20=above_ema20,
        above_sma50=above_sma50,
        above_sma200=above_sma200,
        trend_pullback_score=round(min(100.0, tp_score), 1),
        momentum_breakout_score=round(min(100.0, mb_score), 1),
        mean_reversion_score=round(min(100.0, mr_score), 1),
        best_setup=best_setup,
        best_setup_score=round(best_score, 1),
        entry_price=round(close, 2),
        stop_loss=round(stop_loss, 2),
        target_1=round(target_1, 2),
        target_2=round(target_2, 2),
        risk_pct=round(risk_pct, 2),
        reward_risk=round(reward_risk, 2),
        reasons=best_reasons or ["Moderate technical alignment; check chart before entry"],
        ema_20=round(ema20, 2),
        sma_50=round(sma50, 2),
        sma_200=round(sma200, 2),
        macd_hist=round(macd_hist, 3),
        action_signal=action_signal,
        order_type=order_type,
        entry_zone_low=entry_low,
        entry_zone_high=entry_high,
        when_to_enter=when_to_enter,
        when_to_exit=when_to_exit,
        holding_window=holding_window,
        trailing_stop_rule=trailing_rule,
        time_stop_days=time_stop_days,
        invalidation_rule=invalidation_rule,
        target_1_pct=round(t1_pct, 2),
        target_2_pct=round(t2_pct, 2),
        weekly_trend=weekly_trend,
        resistance_6m=round(resistance_6m, 2),
        resistance_warning=resistance_warning,
        weekly_rsi_14=round(weekly_rsi, 1),
        weekly_higher_high=weekly_higher_high,
        prev_day_volume=round(prev_day_volume, 0),
        prev_week_volume=round(prev_week_volume, 0),
        pct_from_250d_high=round(pct_250d, 2),
        history_bars=history_bars,
        near_52w_preset=near_52w_preset,
        close_location_pct=round(close_location * 100.0, 1),
        bullish_engulfing=bullish_engulfing,
        close_above_prev_high=close_above_prev_high,
        rsi_rising=rsi_rising,
        confirmation_candle=confirmation_candle,
        confirmation_reason=confirmation_reason,
    )
    return screened


def attach_earnings_warnings(stocks: List[ScreenedStock], max_checks: int = 8, lookahead_days: int = 10) -> None:
    """Check upcoming earnings and ex-dividend dates on top candidates via yfinance (cached daily)."""
    today = date.today()
    today_iso = today.isoformat()
    cache: Dict[str, dict] = {}
    if EARNINGS_CACHE_FILE.exists():
        try:
            cache = json.loads(EARNINGS_CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    updated = False
    for s in stocks[:max_checks]:
        entry = cache.get(s.symbol)
        if entry and entry.get("checked_on") == today_iso and "dividend_warning" in entry:
            s.earnings_warning = entry.get("warning", "")
            s.dividend_warning = entry.get("dividend_warning", "")
            continue

        warning = ""
        div_warning = ""
        try:
            cal = yf.Ticker(s.yf_ticker).calendar
            if isinstance(cal, dict):
                edate = cal.get("Earnings Date")
                if isinstance(edate, list) and edate:
                    edate = edate[0]
                if isinstance(edate, datetime):
                    edate = edate.date()
                if isinstance(edate, date):
                    days_away = (edate - today).days
                    if 0 <= days_away <= lookahead_days:
                        warning = f"Results in {days_away}d ({edate.isoformat()})"

                ddate = cal.get("Ex-Dividend Date")
                if isinstance(ddate, list) and ddate:
                    ddate = ddate[0]
                if isinstance(ddate, datetime):
                    ddate = ddate.date()
                if isinstance(ddate, date):
                    d_away = (ddate - today).days
                    if 0 <= d_away <= lookahead_days:
                        div_warning = f"Ex-Dividend in {d_away}d ({ddate.isoformat()})"
        except Exception:
            warning = ""
            div_warning = ""

        s.earnings_warning = warning
        s.dividend_warning = div_warning
        cache[s.symbol] = {"checked_on": today_iso, "warning": warning, "dividend_warning": div_warning}
        updated = True

    if updated:
        try:
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            EARNINGS_CACHE_FILE.write_text(json.dumps(cache, indent=2), encoding="utf-8")
        except Exception:
            pass


def run_screener(
    universe: List[StockMeta],
    progress_cb: Optional[Callable[[float, str], None]] = None,
    force_refresh: bool = False,
) -> Tuple[List[ScreenedStock], Dict[str, pd.DataFrame], MarketRegime]:
    """Download data and screen all stocks in the given NSE universe."""
    if progress_cb:
        progress_cb(0.02, "Checking Nifty 50 & India VIX market regime...")
    regime = fetch_market_regime(force_refresh=force_refresh)

    tickers = [m.yf_ticker for m in universe]
    raw_frames, bench_close = download_ohlcv_batch(
        tickers, progress_cb=progress_cb, force_refresh=force_refresh
    )

    sector_lookup = build_sector_lookup(universe)
    meta_by_ticker: Dict[str, StockMeta] = {}
    for m in universe:
        if not m.sector or m.sector == "Other":
            m.sector = sector_lookup.get(m.symbol, "Other")
        meta_by_ticker[m.yf_ticker] = m

    results: List[ScreenedStock] = []
    indicator_frames: Dict[str, pd.DataFrame] = {}

    total = max(1, len(raw_frames))
    for i, (yf_ticker, raw_df) in enumerate(raw_frames.items()):
        if progress_cb and (i % 10 == 0 or i == total - 1):
            progress_cb(0.85 + 0.14 * ((i + 1) / total), f"Scoring setups ({i + 1}/{total})...")
        meta = meta_by_ticker.get(
            yf_ticker,
            StockMeta(
                symbol=strip_exchange_suffix(yf_ticker),
                yf_ticker=yf_ticker,
                name=strip_exchange_suffix(yf_ticker),
                sector=sector_lookup.get(strip_exchange_suffix(yf_ticker), "Other"),
            ),
        )
        evaluated = evaluate_stock(meta, raw_df, bench_close=bench_close)
        if evaluated:
            stock, ind_df = evaluated
            results.append(stock)
            indicator_frames[stock.symbol] = ind_df

    results.sort(key=lambda s: s.best_setup_score, reverse=True)
    if progress_cb:
        progress_cb(1.0, f"Completed scan across {len(results)} NSE stocks.")
    return results, indicator_frames, regime
