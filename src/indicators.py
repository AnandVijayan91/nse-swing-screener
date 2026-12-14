"""Technical indicator calculations for swing trading analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_indicators(df: pd.DataFrame, benchmark_close: pd.Series | None = None) -> pd.DataFrame:
    """Compute swing-trading indicators on an OHLCV DataFrame.

    Expects columns: Open, High, Low, Close, Volume (case-insensitive normalized).
    """
    out = df.copy()
    out.columns = [str(c).title() for c in out.columns]

    close = out["Close"].astype(float)
    high = out["High"].astype(float)
    low = out["Low"].astype(float)
    volume = out["Volume"].astype(float).fillna(0.0)

    # Moving averages
    out["EMA_9"] = close.ewm(span=9, adjust=False).mean()
    out["EMA_20"] = close.ewm(span=20, adjust=False).mean()
    out["EMA_50"] = close.ewm(span=50, adjust=False).mean()
    out["SMA_50"] = close.rolling(50).mean()
    out["SMA_150"] = close.rolling(150).mean()
    out["SMA_200"] = close.rolling(200).mean()

    # Wilder's RSI(14)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out["RSI_14"] = 100.0 - (100.0 / (1.0 + rs))
    out["RSI_14"] = out["RSI_14"].fillna(50.0)

    # MACD (12, 26, 9)
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    out["MACD"] = ema_12 - ema_26
    out["MACD_Signal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_Hist"] = out["MACD"] - out["MACD_Signal"]

    # Bollinger Bands (20, 2)
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std(ddof=0)
    out["BB_Mid"] = bb_mid
    out["BB_Upper"] = bb_mid + 2.0 * bb_std
    out["BB_Lower"] = bb_mid - 2.0 * bb_std
    out["BB_Width_Pct"] = ((out["BB_Upper"] - out["BB_Lower"]) / bb_mid.replace(0.0, np.nan)) * 100.0

    # ATR (14) & ATR%
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["ATR_14"] = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    out["ATR_Pct"] = (out["ATR_14"] / close.replace(0.0, np.nan)) * 100.0

    # ADX (14)
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    plus_dm_s = pd.Series(plus_dm, index=out.index).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    minus_dm_s = pd.Series(minus_dm, index=out.index).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    atr_safe = out["ATR_14"].replace(0.0, np.nan)
    plus_di = 100.0 * (plus_dm_s / atr_safe)
    minus_di = 100.0 * (minus_dm_s / atr_safe)
    dx = 100.0 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan))
    out["Plus_DI"] = plus_di
    out["Minus_DI"] = minus_di
    out["ADX_14"] = dx.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()

    # Volume & Liquidity
    out["Vol_SMA_20"] = volume.rolling(20).mean()
    out["Rel_Volume"] = volume / out["Vol_SMA_20"].replace(0.0, np.nan)
    out["Turnover_Cr"] = (close * volume) / 1e7  # INR Crores

    # 52-week structure (252 trading days)
    out["High_52W"] = high.rolling(252, min_periods=60).max()
    out["Low_52W"] = low.rolling(252, min_periods=60).min()
    out["Pct_From_52W_High"] = ((close - out["High_52W"]) / out["High_52W"].replace(0.0, np.nan)) * 100.0
    # Chartink-style preset inputs. The 250-day high requires a full lookback so
    # recently listed stocks are not labelled as being near a true 52-week high.
    out["High_250D"] = high.rolling(250, min_periods=250).max()
    out["Pct_From_250D_High"] = ((close - out["High_250D"]) / out["High_250D"].replace(0.0, np.nan)) * 100.0
    out["History_Bars"] = np.arange(1, len(out) + 1)
    out["Prev_Day_Volume"] = volume.shift(1)

    # Tightness / Volatility Contraction (10-day range vs 40-day range)
    range_10 = (high.rolling(10).max() - low.rolling(10).min()) / close.replace(0.0, np.nan)
    range_40 = (high.rolling(40).max() - low.rolling(40).min()) / close.replace(0.0, np.nan)
    out["Contraction_Ratio"] = range_10 / range_40.replace(0.0, np.nan)

    # Returns & annualized volatility
    out["Ret_1D_Pct"] = close.pct_change(1) * 100.0
    out["Ret_5D_Pct"] = close.pct_change(5) * 100.0
    out["Ret_20D_Pct"] = close.pct_change(20) * 100.0
    out["Ret_60D_Pct"] = close.pct_change(60) * 100.0

    # Weekly multi-timeframe confirmation (resampled from daily closes)
    if isinstance(out.index, pd.DatetimeIndex) and len(out) >= 25:
        weekly_close = close.resample("W-FRI").last().dropna()
        w_ema10 = weekly_close.ewm(span=10, adjust=False).mean()
        w_ema30 = weekly_close.ewm(span=30, adjust=False).mean()
        w_up = (weekly_close > w_ema10) & (w_ema10 > w_ema30)
        out["Weekly_EMA_10"] = w_ema10.reindex(out.index, method="ffill")
        out["Weekly_EMA_30"] = w_ema30.reindex(out.index, method="ffill")
        out["Weekly_Uptrend"] = w_up.reindex(out.index, method="ffill").fillna(False)
    else:
        out["Weekly_EMA_10"] = out["EMA_50"]
        out["Weekly_EMA_30"] = out["SMA_150"]
        out["Weekly_Uptrend"] = close > out["EMA_50"]

    # Weekly structure without look-ahead: current week-to-date high is compared
    # with the previous completed week; volume is the previous completed week.
    # Weekly RSI uses completed weekly closes plus the current close as the
    # in-progress weekly close, matching a live weekly chart without using
    # prices from later in the week for historical rows.
    if isinstance(out.index, pd.DatetimeIndex) and len(out) >= 10:
        week_key = out.index.to_period("W-FRI")
        weekly = pd.DataFrame(
            {"Close": close, "High": high, "Volume": volume}, index=out.index
        ).groupby(week_key).agg({"Close": "last", "High": "max", "Volume": "sum"})
        prev_week_high = weekly["High"].shift(1)
        prev_week_volume = weekly["Volume"].shift(1)
        week_high_to_date = high.groupby(week_key).cummax()
        out["Weekly_Higher_High"] = (
            week_high_to_date.to_numpy() > week_key.map(prev_week_high).to_numpy(dtype=float)
        )
        out["Prev_Week_Volume"] = week_key.map(prev_week_volume).to_numpy(dtype=float)

        weekly_closes = weekly["Close"].to_numpy(dtype=float)
        week_positions = {week: i for i, week in enumerate(weekly.index)}
        weekly_rsi = np.full(len(out), np.nan)
        for row_idx, (week, current_close) in enumerate(zip(week_key, close.to_numpy(dtype=float))):
            pos = week_positions[week]
            closes = np.append(weekly_closes[:pos], current_close)
            if len(closes) < 15:
                continue
            changes = np.diff(closes)
            gains = np.clip(changes, 0.0, None)
            losses = np.clip(-changes, 0.0, None)
            avg_gain = gains[:14].mean()
            avg_loss = losses[:14].mean()
            for gain, loss in zip(gains[14:], losses[14:]):
                avg_gain = ((avg_gain * 13.0) + gain) / 14.0
                avg_loss = ((avg_loss * 13.0) + loss) / 14.0
            weekly_rsi[row_idx] = 100.0 if avg_loss == 0 else 100.0 - (100.0 / (1.0 + avg_gain / avg_loss))
        out["Weekly_RSI_14"] = weekly_rsi
    else:
        out["Weekly_Higher_High"] = False
        out["Prev_Week_Volume"] = np.nan
        out["Weekly_RSI_14"] = np.nan

    # Relative strength vs Nifty 50 (outperformance in % points over 20D & 60D)
    if benchmark_close is not None and not benchmark_close.empty:
        aligned = benchmark_close.reindex(out.index).ffill()
        bench_20 = aligned.pct_change(20) * 100.0
        bench_60 = aligned.pct_change(60) * 100.0
        out["RS_20D_Pct"] = out["Ret_20D_Pct"] - bench_20
        out["RS_60D_Pct"] = out["Ret_60D_Pct"] - bench_60
    else:
        out["RS_20D_Pct"] = np.nan
        out["RS_60D_Pct"] = np.nan

    return out
