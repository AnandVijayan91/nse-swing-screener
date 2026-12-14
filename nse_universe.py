"""NSE stock universe fetcher and cache (indices and all mainboard equity)."""

from __future__ import annotations

import csv
import io
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import requests

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CACHE_FILE = DATA_DIR / "nse_universe_cache.json"
CACHE_TTL_SECONDS = 7 * 24 * 3600  # Refresh index constituents weekly

ALL_NSE_EQUITY = "All NSE Equity"
NSE_EQUITY_LIST_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
# Public instrument-master fallback for hosts where NSE archives returns 403.
FYERS_NSE_CM_URL = "https://public.fyers.in/sym_details/NSE_CM.csv"

NSE_INDEX_URLS = {
    "Nifty 50": "https://nsearchives.nseindia.com/content/indices/ind_nifty50list.csv",
    "Nifty Next 50": "https://nsearchives.nseindia.com/content/indices/ind_niftynext50list.csv",
    "Nifty 500": "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
}

# Built-in fallback so the app works immediately even if NSE archive blocks requests
FALLBACK_NIFTY_50: List[Dict[str, str]] = [
    {"symbol": "RELIANCE", "name": "Reliance Industries Ltd.", "sector": "Oil Gas & Consumable Fuels"},
    {"symbol": "TCS", "name": "Tata Consultancy Services Ltd.", "sector": "Information Technology"},
    {"symbol": "HDFCBANK", "name": "HDFC Bank Ltd.", "sector": "Financial Services"},
    {"symbol": "ICICIBANK", "name": "ICICI Bank Ltd.", "sector": "Financial Services"},
    {"symbol": "INFY", "name": "Infosys Ltd.", "sector": "Information Technology"},
    {"symbol": "BHARTIARTL", "name": "Bharti Airtel Ltd.", "sector": "Telecommunication"},
    {"symbol": "SBIN", "name": "State Bank of India", "sector": "Financial Services"},
    {"symbol": "LT", "name": "Larsen & Toubro Ltd.", "sector": "Construction"},
    {"symbol": "ITC", "name": "ITC Ltd.", "sector": "Fast Moving Consumer Goods"},
    {"symbol": "HINDUNILVR", "name": "Hindustan Unilever Ltd.", "sector": "Fast Moving Consumer Goods"},
    {"symbol": "KOTAKBANK", "name": "Kotak Mahindra Bank Ltd.", "sector": "Financial Services"},
    {"symbol": "AXISBANK", "name": "Axis Bank Ltd.", "sector": "Financial Services"},
    {"symbol": "BAJFINANCE", "name": "Bajaj Finance Ltd.", "sector": "Financial Services"},
    {"symbol": "MARUTI", "name": "Maruti Suzuki India Ltd.", "sector": "Automobile and Auto Components"},
    {"symbol": "M&M", "name": "Mahindra & Mahindra Ltd.", "sector": "Automobile and Auto Components"},
    {"symbol": "SUNPHARMA", "name": "Sun Pharmaceutical Industries Ltd.", "sector": "Healthcare"},
    {"symbol": "TITAN", "name": "Titan Company Ltd.", "sector": "Consumer Durables"},
    {"symbol": "ULTRACEMCO", "name": "UltraTech Cement Ltd.", "sector": "Construction Materials"},
    {"symbol": "HCLTECH", "name": "HCL Technologies Ltd.", "sector": "Information Technology"},
    {"symbol": "WIPRO", "name": "Wipro Ltd.", "sector": "Information Technology"},
    {"symbol": "NTPC", "name": "NTPC Ltd.", "sector": "Power"},
    {"symbol": "POWERGRID", "name": "Power Grid Corporation of India Ltd.", "sector": "Power"},
    {"symbol": "ONGC", "name": "Oil & Natural Gas Corporation Ltd.", "sector": "Oil Gas & Consumable Fuels"},
    {"symbol": "COALINDIA", "name": "Coal India Ltd.", "sector": "Oil Gas & Consumable Fuels"},
    {"symbol": "TMPV", "name": "Tata Motors Passenger Vehicles Ltd.", "sector": "Automobile and Auto Components"},
    {"symbol": "TATASTEEL", "name": "Tata Steel Ltd.", "sector": "Metals & Mining"},
    {"symbol": "JSWSTEEL", "name": "JSW Steel Ltd.", "sector": "Metals & Mining"},
    {"symbol": "HINDALCO", "name": "Hindalco Industries Ltd.", "sector": "Metals & Mining"},
    {"symbol": "ADANIPORTS", "name": "Adani Ports and Special Economic Zone Ltd.", "sector": "Services"},
    {"symbol": "ADANIENT", "name": "Adani Enterprises Ltd.", "sector": "Metals & Mining"},
    {"symbol": "ASIANPAINT", "name": "Asian Paints Ltd.", "sector": "Consumer Durables"},
    {"symbol": "BAJAJFINSV", "name": "Bajaj Finserv Ltd.", "sector": "Financial Services"},
    {"symbol": "BAJAJ-AUTO", "name": "Bajaj Auto Ltd.", "sector": "Automobile and Auto Components"},
    {"symbol": "BEL", "name": "Bharat Electronics Ltd.", "sector": "Capital Goods"},
    {"symbol": "TRENT", "name": "Trent Ltd.", "sector": "Consumer Services"},
    {"symbol": "CIPLA", "name": "Cipla Ltd.", "sector": "Healthcare"},
    {"symbol": "DRREDDY", "name": "Dr. Reddy's Laboratories Ltd.", "sector": "Healthcare"},
    {"symbol": "APOLLOHOSP", "name": "Apollo Hospitals Enterprise Ltd.", "sector": "Healthcare"},
    {"symbol": "EICHERMOT", "name": "Eicher Motors Ltd.", "sector": "Automobile and Auto Components"},
    {"symbol": "GRASIM", "name": "Grasim Industries Ltd.", "sector": "Construction Materials"},
    {"symbol": "HDFCLIFE", "name": "HDFC Life Insurance Company Ltd.", "sector": "Financial Services"},
    {"symbol": "SBILIFE", "name": "SBI Life Insurance Company Ltd.", "sector": "Financial Services"},
    {"symbol": "INDUSINDBK", "name": "IndusInd Bank Ltd.", "sector": "Financial Services"},
    {"symbol": "NESTLEIND", "name": "Nestle India Ltd.", "sector": "Fast Moving Consumer Goods"},
    {"symbol": "TATACONSUM", "name": "Tata Consumer Products Ltd.", "sector": "Fast Moving Consumer Goods"},
    {"symbol": "TECHM", "name": "Tech Mahindra Ltd.", "sector": "Information Technology"},
    {"symbol": "HEROMOTOCO", "name": "Hero MotoCorp Ltd.", "sector": "Automobile and Auto Components"},
    {"symbol": "SHRIRAMFIN", "name": "Shriram Finance Ltd.", "sector": "Financial Services"},
    {"symbol": "ETERNAL", "name": "Eternal Ltd.", "sector": "Consumer Services"},
    {"symbol": "JIOFIN", "name": "Jio Financial Services Ltd.", "sector": "Financial Services"},
]

FALLBACK_NIFTY_NEXT_50: List[Dict[str, str]] = [
    {"symbol": "HAL", "name": "Hindustan Aeronautics Ltd.", "sector": "Capital Goods"},
    {"symbol": "VBL", "name": "Varun Beverages Ltd.", "sector": "Fast Moving Consumer Goods"},
    {"symbol": "DLF", "name": "DLF Ltd.", "sector": "Realty"},
    {"symbol": "SIEMENS", "name": "Siemens Ltd.", "sector": "Capital Goods"},
    {"symbol": "ABB", "name": "ABB India Ltd.", "sector": "Capital Goods"},
    {"symbol": "PIDILITIND", "name": "Pidilite Industries Ltd.", "sector": "Chemicals"},
    {"symbol": "INDIGO", "name": "InterGlobe Aviation Ltd.", "sector": "Services"},
    {"symbol": "DIVISLAB", "name": "Divi's Laboratories Ltd.", "sector": "Healthcare"},
    {"symbol": "CHOLAFIN", "name": "Cholamandalam Investment and Finance Company Ltd.", "sector": "Financial Services"},
    {"symbol": "BANKBARODA", "name": "Bank of Baroda", "sector": "Financial Services"},
    {"symbol": "PNB", "name": "Punjab National Bank", "sector": "Financial Services"},
    {"symbol": "PFC", "name": "Power Finance Corporation Ltd.", "sector": "Financial Services"},
    {"symbol": "RECLTD", "name": "REC Ltd.", "sector": "Financial Services"},
    {"symbol": "IOC", "name": "Indian Oil Corporation Ltd.", "sector": "Oil Gas & Consumable Fuels"},
    {"symbol": "BPCL", "name": "Bharat Petroleum Corporation Ltd.", "sector": "Oil Gas & Consumable Fuels"},
    {"symbol": "GAIL", "name": "GAIL (India) Ltd.", "sector": "Oil Gas & Consumable Fuels"},
    {"symbol": "TATAPOWER", "name": "Tata Power Company Ltd.", "sector": "Power"},
    {"symbol": "CGPOWER", "name": "CG Power and Industrial Solutions Ltd.", "sector": "Capital Goods"},
    {"symbol": "BHEL", "name": "Bharat Heavy Electricals Ltd.", "sector": "Capital Goods"},
    {"symbol": "TVSMOTOR", "name": "TVS Motor Company Ltd.", "sector": "Automobile and Auto Components"},
    {"symbol": "MOTHERSON", "name": "Samvardhana Motherson International Ltd.", "sector": "Automobile and Auto Components"},
    {"symbol": "HAVELLS", "name": "Havells India Ltd.", "sector": "Consumer Durables"},
    {"symbol": "POLYCAB", "name": "Polycab India Ltd.", "sector": "Capital Goods"},
    {"symbol": "DMART", "name": "Avenue Supermarts Ltd.", "sector": "Consumer Services"},
    {"symbol": "NAUKRI", "name": "Info Edge (India) Ltd.", "sector": "Consumer Services"},
    {"symbol": "GODREJCP", "name": "Godrej Consumer Products Ltd.", "sector": "Fast Moving Consumer Goods"},
    {"symbol": "DABUR", "name": "Dabur India Ltd.", "sector": "Fast Moving Consumer Goods"},
    {"symbol": "MARICO", "name": "Marico Ltd.", "sector": "Fast Moving Consumer Goods"},
    {"symbol": "COLPAL", "name": "Colgate-Palmolive (India) Ltd.", "sector": "Fast Moving Consumer Goods"},
    {"symbol": "TORNTPHARM", "name": "Torrent Pharmaceuticals Ltd.", "sector": "Healthcare"},
    {"symbol": "LUPIN", "name": "Lupin Ltd.", "sector": "Healthcare"},
    {"symbol": "ZYDUSLIFE", "name": "Zydus Lifesciences Ltd.", "sector": "Healthcare"},
    {"symbol": "MAXHEALTH", "name": "Max Healthcare Institute Ltd.", "sector": "Healthcare"},
    {"symbol": "PERSISTENT", "name": "Persistent Systems Ltd.", "sector": "Information Technology"},
    {"symbol": "LTIM", "name": "LTIMindtree Ltd.", "sector": "Information Technology"},
    {"symbol": "COFORGE", "name": "Coforge Ltd.", "sector": "Information Technology"},
    {"symbol": "VEDL", "name": "Vedanta Ltd.", "sector": "Metals & Mining"},
    {"symbol": "JINDALSTEL", "name": "Jindal Steel & Power Ltd.", "sector": "Metals & Mining"},
    {"symbol": "AMBUJACEM", "name": "Ambuja Cements Ltd.", "sector": "Construction Materials"},
    {"symbol": "SHREECEM", "name": "Shree Cement Ltd.", "sector": "Construction Materials"},
    {"symbol": "LODHA", "name": "Macrotech Developers Ltd.", "sector": "Realty"},
    {"symbol": "IRCTC", "name": "Indian Railway Catering And Tourism Corporation Ltd.", "sector": "Consumer Services"},
    {"symbol": "IRFC", "name": "Indian Railway Finance Corporation Ltd.", "sector": "Financial Services"},
    {"symbol": "SOLARINDS", "name": "Solar Industries India Ltd.", "sector": "Chemicals"},
    {"symbol": "SUZLON", "name": "Suzlon Energy Ltd.", "sector": "Capital Goods"},
    {"symbol": "ADANIGREEN", "name": "Adani Green Energy Ltd.", "sector": "Power"},
    {"symbol": "ADANIPOWER", "name": "Adani Power Ltd.", "sector": "Power"},
    {"symbol": "DIXON", "name": "Dixon Technologies (India) Ltd.", "sector": "Consumer Durables"},
    {"symbol": "TRENT", "name": "Trent Ltd.", "sector": "Consumer Services"},
    {"symbol": "UNITDSPR", "name": "United Spirits Ltd.", "sector": "Fast Moving Consumer Goods"},
]


@dataclass
class StockMeta:
    symbol: str
    yf_ticker: str
    name: str
    sector: str


SYMBOL_ALIASES: Dict[str, str] = {
    "ZOMATO": "ETERNAL",
    "TATAMOTORS": "TMPV",
}


def resolve_symbol_alias(symbol: str) -> str:
    """Map delisted/renamed NSE symbols to current NSE tickers."""
    cleaned = symbol.strip().upper()
    return SYMBOL_ALIASES.get(cleaned, cleaned)


def to_yf_ticker(symbol: str) -> str:
    """Normalize an NSE symbol to Yahoo Finance .NS format."""
    cleaned = symbol.strip().upper()
    if cleaned.startswith("^") or cleaned.endswith(".NS") or cleaned.endswith(".BO"):
        base = strip_exchange_suffix(cleaned)
        if not cleaned.startswith("^"):
            base = resolve_symbol_alias(base)
            return f"{base}.BO" if cleaned.endswith(".BO") else f"{base}.NS"
        return cleaned
    return f"{resolve_symbol_alias(cleaned)}.NS"


def strip_exchange_suffix(ticker: str) -> str:
    """Return base NSE trading symbol without .NS/.BO suffix."""
    cleaned = ticker.strip().upper()
    for suffix in (".NS", ".BO"):
        if cleaned.endswith(suffix):
            return resolve_symbol_alias(cleaned[: -len(suffix)])
    return resolve_symbol_alias(cleaned)


def _fetch_nse_csv(url: str, timeout: int = 10) -> List[Dict[str, str]]:
    """Fetch an NSE index constituent CSV and parse symbol, name, and sector."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
        ),
        "Accept": "text/csv,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Referer": "https://www.niftyindices.com/",
    }
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    reader = csv.DictReader(io.StringIO(resp.text))
    rows: List[Dict[str, str]] = []
    for row in reader:
        symbol = (row.get("Symbol") or "").strip().upper()
        series = (row.get("Series") or "EQ").strip().upper()
        if not symbol or series not in ("EQ", "BE", ""):
            continue
        rows.append(
            {
                "symbol": symbol,
                "name": (row.get("Company Name") or symbol).strip(),
                "sector": (row.get("Industry") or "Other").strip(),
            }
        )
    return rows


def parse_equity_list_csv(text: str) -> List[Dict[str, str]]:
    """Parse NSE EQUITY_L.csv, retaining regular EQ-series mainboard shares."""
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        return []
    fields = {str(name).strip().upper(): name for name in reader.fieldnames if name}
    if "SYMBOL" not in fields or "SERIES" not in fields:
        return []

    rows: List[Dict[str, str]] = []
    seen = set()
    for raw in reader:
        row = {str(k).strip().upper(): (v or "").strip() for k, v in raw.items() if k}
        symbol = row.get("SYMBOL", "").upper()
        series = row.get("SERIES", "").upper()
        name = row.get("NAME OF COMPANY") or symbol
        isin = row.get("ISIN NUMBER", "").upper()
        # EQ is the regular rolling-settlement equity series. Exclude BE/BZ
        # trade-to-trade securities and fund/ETF-like records if present.
        if not symbol or symbol in seen or series != "EQ":
            continue
        if isin.startswith("INF") or " ETF" in f" {name.upper()}":
            continue
        seen.add(symbol)
        rows.append({"symbol": symbol, "name": name, "sector": "Other"})
    return rows


def parse_fyers_nse_cm_csv(text: str) -> List[Dict[str, str]]:
    """Parse Fyers' NSE capital-market master, retaining EQ shares only."""
    rows: List[Dict[str, str]] = []
    seen = set()
    for cols in csv.reader(io.StringIO(text)):
        if len(cols) <= 13:
            continue
        ticker = cols[9].strip().upper()
        symbol = cols[13].strip().upper()
        name = cols[1].strip() or symbol
        isin = cols[5].strip().upper()
        if not ticker.endswith("-EQ") or not symbol or symbol in seen:
            continue
        if isin.startswith("INF") or " ETF" in f" {name.upper()}":
            continue
        seen.add(symbol)
        rows.append({"symbol": symbol, "name": name.title(), "sector": "Other"})
    return rows


def _fetch_all_nse_equity(timeout: int = 20) -> List[Dict[str, str]]:
    """Fetch NSE's mainboard equity list using a browser-like session."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
        ),
        "Accept": "text/csv,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com/market-data/securities-available-for-trading",
    }
    session = requests.Session()
    try:
        # NSE may set session cookies on the main site before serving archives.
        session.get("https://www.nseindia.com", headers=headers, timeout=timeout)
    except requests.RequestException:
        pass
    try:
        resp = session.get(NSE_EQUITY_LIST_URL, headers=headers, timeout=timeout)
        resp.raise_for_status()
        rows = parse_equity_list_csv(resp.text)
        if len(rows) >= 1000:
            return rows
    except Exception:
        pass

    resp = requests.get(FYERS_NSE_CM_URL, headers=headers, timeout=timeout)
    resp.raise_for_status()
    rows = parse_fyers_nse_cm_csv(resp.text)
    if len(rows) < 1000:
        raise ValueError(f"All NSE Equity sources returned only {len(rows)} EQ symbols")
    return rows


def _load_cache() -> Dict[str, dict]:
    if not CACHE_FILE.exists():
        return {}
    try:
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _save_cache(cache: Dict[str, dict]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_FILE.write_text(json.dumps(cache, indent=2), encoding="utf-8")


def get_universe(universe_name: str = "Nifty 50", force_refresh: bool = False) -> List[StockMeta]:
    """Return an index universe or all regular EQ-series NSE mainboard shares."""
    if universe_name == "Nifty 100":
        n50 = get_universe("Nifty 50", force_refresh=force_refresh)
        next50 = _get_single_index("Nifty Next 50", force_refresh=force_refresh)
        seen = {s.symbol for s in n50}
        combined = list(n50)
        for item in next50:
            if item.symbol not in seen:
                seen.add(item.symbol)
                combined.append(item)
        return combined

    if universe_name == ALL_NSE_EQUITY:
        return _get_all_nse_equity(force_refresh=force_refresh)

    return _get_single_index(universe_name, force_refresh=force_refresh)


def _get_all_nse_equity(force_refresh: bool = False) -> List[StockMeta]:
    cache = _load_cache()
    entry = cache.get(ALL_NSE_EQUITY)
    now = time.time()
    if not force_refresh and entry and (now - entry.get("updated_at", 0) < CACHE_TTL_SECONDS):
        items = entry.get("stocks", [])
        if items:
            return [_dict_to_meta(item) for item in items]

    try:
        fetched = _fetch_all_nse_equity()
    except Exception:
        # Use a stale complete list rather than silently substituting an index.
        if entry and entry.get("stocks"):
            return [_dict_to_meta(item) for item in entry["stocks"]]
        return []

    # Reuse known sectors from the cached Nifty 500 list when available.
    sector_by_symbol = {
        item.get("symbol", "").upper(): item.get("sector", "Other")
        for item in cache.get("Nifty 500", {}).get("stocks", [])
    }
    for item in fetched:
        item["sector"] = sector_by_symbol.get(item["symbol"], "Other")
    cache[ALL_NSE_EQUITY] = {"updated_at": now, "stocks": fetched}
    _save_cache(cache)
    return [_dict_to_meta(item) for item in fetched]


def _get_single_index(index_name: str, force_refresh: bool = False) -> List[StockMeta]:
    cache = _load_cache()
    entry = cache.get(index_name)
    now = time.time()

    if not force_refresh and entry and (now - entry.get("updated_at", 0) < CACHE_TTL_SECONDS):
        items = entry.get("stocks", [])
        if items:
            return [_dict_to_meta(item) for item in items]

    url = NSE_INDEX_URLS.get(index_name)
    if url:
        try:
            fetched = _fetch_nse_csv(url)
            if fetched:
                cache[index_name] = {"updated_at": now, "stocks": fetched}
                _save_cache(cache)
                return [_dict_to_meta(item) for item in fetched]
        except Exception:
            # Fall back to stale cache or built-in list if NSE endpoint is unreachable
            if entry and entry.get("stocks"):
                return [_dict_to_meta(item) for item in entry["stocks"]]

    if index_name == "Nifty 50":
        return [_dict_to_meta(item) for item in FALLBACK_NIFTY_50]
    if index_name == "Nifty Next 50":
        return [_dict_to_meta(item) for item in FALLBACK_NIFTY_NEXT_50]

    # For Nifty 500 offline fallback, combine Nifty 50 + Nifty Next 50
    combined: List[Dict[str, str]] = []
    seen = set()
    for item in FALLBACK_NIFTY_50 + FALLBACK_NIFTY_NEXT_50:
        if item["symbol"] not in seen:
            seen.add(item["symbol"])
            combined.append(item)
    return [_dict_to_meta(item) for item in combined]


def build_sector_lookup(universe_stocks: Optional[List[StockMeta]] = None) -> Dict[str, str]:
    """Map NSE symbol -> sector using fallback tables and optional loaded universe."""
    lookup: Dict[str, str] = {}
    for item in FALLBACK_NIFTY_50 + FALLBACK_NIFTY_NEXT_50:
        lookup[item["symbol"]] = item["sector"]
    if universe_stocks:
        for meta in universe_stocks:
            lookup[meta.symbol] = meta.sector
    return lookup


def _dict_to_meta(item: Dict[str, str]) -> StockMeta:
    symbol = item["symbol"].strip().upper()
    return StockMeta(
        symbol=symbol,
        yf_ticker=to_yf_ticker(symbol),
        name=item.get("name", symbol),
        sector=item.get("sector", "Other"),
    )
