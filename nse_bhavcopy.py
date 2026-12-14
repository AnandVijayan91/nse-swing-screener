"""Official NSE end-of-day bhavcopy overlay for accurate latest prices."""

from __future__ import annotations

import io
import json
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, Optional
from zoneinfo import ZoneInfo

import pandas as pd
import requests

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CACHE_FILE = DATA_DIR / "nse_bhavcopy_cache.json"
CACHE_TTL_SECONDS = 6 * 3600
BHAVCOPY_URL = "https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{day:%d%m%Y}.csv"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; SwingHelper/1.0)"}


@dataclass
class BhavcopySnapshot:
    trade_date: date
    rows: Dict[str, Dict[str, float]]
    source: str = "NSE official bhavcopy"


def parse_bhavcopy_csv(text: str, trade_date: date) -> BhavcopySnapshot:
    frame = pd.read_csv(io.StringIO(text), dtype=str)
    frame.columns = [column.strip() for column in frame.columns]
    rows: Dict[str, Dict[str, float]] = {}
    for _, row in frame.iterrows():
        symbol = str(row.get("SYMBOL", "")).strip().upper()
        series = str(row.get("SERIES", "")).strip().upper()
        if not symbol or series not in {"EQ", "BE", "BZ"}:
            continue
        try:
            values = {
                "Open": float(str(row["OPEN_PRICE"]).strip()),
                "High": float(str(row["HIGH_PRICE"]).strip()),
                "Low": float(str(row["LOW_PRICE"]).strip()),
                "Close": float(str(row["CLOSE_PRICE"]).strip()),
                "Volume": float(str(row["TTL_TRD_QNTY"]).strip()),
                "PrevClose": float(str(row["PREV_CLOSE"]).strip()),
                "LastPrice": float(str(row["LAST_PRICE"]).strip()),
            }
        except (KeyError, TypeError, ValueError):
            continue
        if values["Close"] > 0:
            rows[symbol] = values
    if len(rows) < 500:
        raise ValueError(f"Bhavcopy contained only {len(rows)} usable equity rows")
    return BhavcopySnapshot(trade_date=trade_date, rows=rows)


def _load_cache() -> Optional[BhavcopySnapshot]:
    try:
        data = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        if time.time() - float(data.get("cached_at", 0)) > CACHE_TTL_SECONDS:
            return None
        return BhavcopySnapshot(
            trade_date=date.fromisoformat(data["trade_date"]),
            rows=data["rows"],
        )
    except Exception:
        return None


def _save_cache(snapshot: BhavcopySnapshot) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_FILE.write_text(
        json.dumps(
            {
                "cached_at": time.time(),
                "trade_date": snapshot.trade_date.isoformat(),
                "rows": snapshot.rows,
            }
        ),
        encoding="utf-8",
    )


def fetch_latest_bhavcopy(force_refresh: bool = False) -> Optional[BhavcopySnapshot]:
    """Fetch the newest published NSE bhavcopy, searching back ten days."""
    if not force_refresh:
        cached = _load_cache()
        if cached:
            return cached
    today_ist = datetime.now(ZoneInfo("Asia/Kolkata")).date()
    for offset in range(10):
        day = today_ist - timedelta(days=offset)
        try:
            response = requests.get(BHAVCOPY_URL.format(day=day), headers=HEADERS, timeout=30)
        except requests.RequestException:
            continue
        if response.status_code == 404:
            continue
        if response.status_code != 200:
            continue
        try:
            snapshot = parse_bhavcopy_csv(response.text, day)
        except Exception:
            continue
        _save_cache(snapshot)
        return snapshot
    return _load_cache()


def apply_bhavcopy_to_frame(symbol: str, frame: pd.DataFrame, snapshot: Optional[BhavcopySnapshot]) -> tuple[pd.DataFrame, bool]:
    """Align a Yahoo history to the official NSE latest EOD bar.

    Yahoo prices are dividend/split adjusted. Scaling the full OHLC history by
    the official/Yahoo alignment factor preserves historical returns while
    making the latest displayed close exactly match NSE.
    """
    if snapshot is None or frame is None or frame.empty:
        return frame, False
    row = snapshot.rows.get(symbol.strip().upper().replace(".NS", ""))
    if not row:
        return frame, False

    result = frame.copy()
    result.index = pd.to_datetime(result.index)
    if getattr(result.index, "tz", None) is not None:
        result.index = result.index.tz_localize(None)
    result = result.sort_index()
    bhav_ts = pd.Timestamp(snapshot.trade_date)
    last_ts = result.index[-1].normalize()

    if bhav_ts < last_ts:
        return frame, False

    if bhav_ts == last_ts and pd.notna(result.iloc[-1].get("Close")):
        yahoo_close = float(result.iloc[-1]["Close"])
        factor = row["Close"] / yahoo_close if yahoo_close > 0 else 1.0
    else:
        yahoo_prev_close = float(result.iloc[-1]["Close"])
        factor = row["PrevClose"] / yahoo_prev_close if yahoo_prev_close > 0 and row["PrevClose"] > 0 else 1.0

    if not 0.5 <= factor <= 2.0:
        factor = 1.0
    for column in ("Open", "High", "Low", "Close"):
        if column in result.columns:
            result[column] = result[column].astype(float) * factor

    official = {column: row[column] for column in ("Open", "High", "Low", "Close", "Volume")}
    if bhav_ts == last_ts:
        for column, value in official.items():
            result.iloc[-1, result.columns.get_loc(column)] = value
    else:
        result.loc[bhav_ts] = {**{column: float("nan") for column in result.columns}, **official}
        result = result.sort_index()
    return result, True
