"""Phase 3 events and news checks using Yahoo Finance data."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import yfinance as yf

from src.nse_universe import to_yf_ticker

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CACHE_FILE = DATA_DIR / "events_cache.json"
CACHE_TTL_SECONDS = 12 * 3600
CACHE_VERSION = 1

POSITIVE_WORDS = ("profit", "growth", "order", "contract", "upgrade", "record", "wins", "approval", "expansion", "dividend", "buyback", "strong")
NEGATIVE_WORDS = ("loss", "decline", "downgrade", "fraud", "probe", "penalty", "resign", "default", "weak", "lawsuit", "dispute", "warning", "fall")


@dataclass
class NewsItem:
    title: str
    publisher: str = ""
    published_at: str = ""
    url: str = ""
    tone: str = "Neutral"


@dataclass
class EventSnapshot:
    symbol: str
    next_earnings_date: str = ""
    days_to_earnings: Optional[int] = None
    ex_dividend_date: str = ""
    days_to_ex_dividend: Optional[int] = None
    recent_actions: List[str] = field(default_factory=list)
    news: List[NewsItem] = field(default_factory=list)
    risk_status: str = "No major event found"
    warnings: List[str] = field(default_factory=list)
    source: str = "Yahoo Finance (yfinance)"
    fetched_at: str = ""


def classify_news_tone(title: str, summary: str = "") -> str:
    text = f"{title} {summary}".lower()
    positive = sum(word in text for word in POSITIVE_WORDS)
    negative = sum(word in text for word in NEGATIVE_WORDS)
    if negative > positive:
        return "Negative"
    if positive > negative:
        return "Positive"
    return "Neutral"


def _as_date(value: Any) -> Optional[date]:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, (list, tuple)) and value:
        return _as_date(value[0])
    if isinstance(value, str) and value:
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).date()
        except ValueError:
            return None
    return None


def assess_event_risk(snapshot: EventSnapshot, today: Optional[date] = None) -> EventSnapshot:
    today = today or date.today()
    warnings: List[str] = []
    earnings = _as_date(snapshot.next_earnings_date)
    if earnings:
        snapshot.days_to_earnings = (earnings - today).days
        if 0 <= snapshot.days_to_earnings <= 7:
            warnings.append(f"Results in {snapshot.days_to_earnings} days ({earnings.isoformat()}); price can gap sharply")
        elif 8 <= snapshot.days_to_earnings <= 14:
            warnings.append(f"Results in {snapshot.days_to_earnings} days ({earnings.isoformat()}); be careful with new entry")
    ex_div = _as_date(snapshot.ex_dividend_date)
    if ex_div:
        snapshot.days_to_ex_dividend = (ex_div - today).days
        if 0 <= snapshot.days_to_ex_dividend <= 14:
            warnings.append(f"Ex-dividend date in {snapshot.days_to_ex_dividend} days ({ex_div.isoformat()})")
    negative_news = [n for n in snapshot.news if n.tone == "Negative"]
    if negative_news:
        warnings.append(f"{len(negative_news)} recent headline(s) look negative; read before buying")
    snapshot.warnings = warnings
    if snapshot.days_to_earnings is not None and 0 <= snapshot.days_to_earnings <= 7:
        snapshot.risk_status = "Wait for results"
    elif warnings:
        snapshot.risk_status = "Be careful"
    else:
        snapshot.risk_status = "No major event found"
    return snapshot


def _load_cache() -> Dict[str, Any]:
    try:
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_cache(cache: Dict[str, Any]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_FILE.write_text(json.dumps(cache, indent=2), encoding="utf-8")


def _parse_news(raw_news: Any, limit: int = 5) -> List[NewsItem]:
    items: List[NewsItem] = []
    for raw in (raw_news or [])[:limit]:
        content = raw.get("content", raw) if isinstance(raw, dict) else {}
        title = str(content.get("title") or "").strip()
        if not title:
            continue
        provider = content.get("provider") or {}
        canonical = content.get("canonicalUrl") or {}
        click = content.get("clickThroughUrl") or {}
        items.append(NewsItem(
            title=title,
            publisher=str(provider.get("displayName") or content.get("publisher") or ""),
            published_at=str(content.get("pubDate") or content.get("displayTime") or ""),
            url=str(click.get("url") or canonical.get("url") or content.get("link") or ""),
            tone=classify_news_tone(title, str(content.get("summary") or content.get("description") or "")),
        ))
    return items


def fetch_events(symbol: str, force_refresh: bool = False) -> EventSnapshot:
    clean = symbol.strip().upper().replace(".NS", "")
    cache = _load_cache()
    entry = cache.get(clean)
    if not force_refresh and entry and entry.get("version") == CACHE_VERSION and time.time() - entry.get("cached_at", 0) < CACHE_TTL_SECONDS:
        data = entry["snapshot"]
        data["news"] = [NewsItem(**item) for item in data.get("news", [])]
        return assess_event_risk(EventSnapshot(**data))

    ticker = yf.Ticker(to_yf_ticker(clean))
    calendar = ticker.calendar or {}
    earnings_date = _as_date(calendar.get("Earnings Date"))
    ex_div_date = _as_date(calendar.get("Ex-Dividend Date"))

    recent_actions: List[str] = []
    try:
        actions = ticker.actions
        if actions is not None and not actions.empty:
            for when, row in actions.tail(5).iloc[::-1].iterrows():
                dividend = float(row.get("Dividends") or 0)
                split = float(row.get("Stock Splits") or 0)
                day = when.date().isoformat() if hasattr(when, "date") else str(when)
                if dividend:
                    recent_actions.append(f"{day}: Dividend ₹{dividend:g}")
                if split:
                    recent_actions.append(f"{day}: Stock split/bonus factor {split:g}")
    except Exception:
        pass

    try:
        news = _parse_news(ticker.news)
    except Exception:
        news = []

    snapshot = EventSnapshot(
        symbol=clean,
        next_earnings_date=earnings_date.isoformat() if earnings_date else "",
        ex_dividend_date=ex_div_date.isoformat() if ex_div_date else "",
        recent_actions=recent_actions,
        news=news,
        fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    assess_event_risk(snapshot)
    cache[clean] = {"cached_at": time.time(), "version": CACHE_VERSION, "snapshot": asdict(snapshot)}
    _save_cache(cache)
    return snapshot
