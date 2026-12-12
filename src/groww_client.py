"""Groww Trading API integration for syncing Demat holdings and open positions."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import requests

GROWW_API_BASE = "https://api.groww.in/v1"


@dataclass
class GrowwHolding:
    symbol: str
    isin: str
    quantity: int
    t1_quantity: int
    average_price: float
    pledge_quantity: int
    source_type: str  # Holding | Position


@dataclass
class GrowwMargin:
    clear_cash: float
    cnc_balance_available: float
    mis_balance_available: float
    net_margin_used: float
    collateral_available: float


class GrowwAuthError(RuntimeError):
    """Raised when Groww authentication or token generation fails."""


def generate_access_token(api_key: str, api_secret: str, timeout: int = 10) -> str:
    """Exchange Groww API Key + API Secret for a daily access token."""
    if not api_key.strip() or not api_secret.strip():
        raise GrowwAuthError("Both Groww API Key and API Secret are required.")

    timestamp = str(int(time.time()))
    checksum = hashlib.sha256((api_secret.strip() + timestamp).encode("utf-8")).hexdigest()

    headers = {
        "Authorization": f"Bearer {api_key.strip()}",
        "X-CHECKSUM": checksum,
        "X-TIMESTAMP": timestamp,
        "X-API-VERSION": "1.0",
        "Accept": "application/json",
        "Content-Type": "application/json",
    }
    resp = requests.post(f"{GROWW_API_BASE}/token/api/access", headers=headers, timeout=timeout)
    try:
        data = resp.json()
    except ValueError as exc:
        raise GrowwAuthError(f"Unexpected non-JSON response from Groww ({resp.status_code}).") from exc

    if resp.status_code >= 400 or data.get("status") == "FAILURE":
        msg = data.get("error", {}).get("message") or data.get("message") or resp.text
        raise GrowwAuthError(f"Groww token generation failed: {msg}")

    payload = data.get("payload") or data
    token = payload.get("access_token") or payload.get("token")
    if not token:
        raise GrowwAuthError("Groww response did not contain an access_token.")
    return str(token)


class GrowwClient:
    """Lightweight client for Groww Trade API holdings and positions."""

    def __init__(self, access_token: str, timeout: int = 10) -> None:
        if not access_token.strip():
            raise GrowwAuthError("Groww access token cannot be empty.")
        self.access_token = access_token.strip()
        self.timeout = timeout

    def _headers(self) -> Dict[str, str]:
        return {
            "Accept": "application/json",
            "Authorization": f"Bearer {self.access_token}",
            "X-API-VERSION": "1.0",
        }

    def fetch_holdings(self) -> List[GrowwHolding]:
        """Fetch Demat delivery holdings from Groww."""
        resp = requests.get(f"{GROWW_API_BASE}/holdings/user", headers=self._headers(), timeout=self.timeout)
        data = self._parse_response(resp, "holdings")
        raw_list = self._extract_list(data, "holdings")
        results: List[GrowwHolding] = []
        for item in raw_list:
            symbol = str(item.get("trading_symbol") or item.get("symbol") or "").strip().upper()
            if not symbol:
                continue
            qty = int(float(item.get("quantity") or 0))
            t1_qty = int(float(item.get("t1_quantity") or 0))
            avg_price = float(item.get("average_price") or item.get("avg_price") or 0.0)
            pledge_qty = int(float(item.get("pledge_quantity") or 0))
            results.append(
                GrowwHolding(
                    symbol=symbol,
                    isin=str(item.get("isin") or ""),
                    quantity=qty + t1_qty,
                    t1_quantity=t1_qty,
                    average_price=round(avg_price, 2),
                    pledge_quantity=pledge_qty,
                    source_type="Holding",
                )
            )
        return results

    def fetch_positions(self, segment: str = "CASH") -> List[GrowwHolding]:
        """Fetch open intraday/short-term positions from Groww."""
        resp = requests.get(
            f"{GROWW_API_BASE}/positions/user",
            headers=self._headers(),
            params={"segment": segment},
            timeout=self.timeout,
        )
        data = self._parse_response(resp, "positions")
        raw_list = self._extract_list(data, "positions")
        results: List[GrowwHolding] = []
        for item in raw_list:
            symbol = str(item.get("trading_symbol") or item.get("symbol") or "").strip().upper()
            qty = int(float(item.get("quantity") or item.get("net_quantity") or 0))
            if not symbol or qty == 0:
                continue
            avg_price = float(item.get("net_price") or item.get("buy_price") or item.get("average_price") or 0.0)
            results.append(
                GrowwHolding(
                    symbol=symbol,
                    isin=str(item.get("isin") or ""),
                    quantity=qty,
                    t1_quantity=0,
                    average_price=round(avg_price, 2),
                    pledge_quantity=0,
                    source_type="Position",
                )
            )
        return results

    def fetch_margin(self) -> GrowwMargin:
        """Fetch available cash and equity margin details from Groww."""
        resp = requests.get(f"{GROWW_API_BASE}/margins/detail/user", headers=self._headers(), timeout=self.timeout)
        data = self._parse_response(resp, "margin")
        payload = data.get("payload") or data
        eq = payload.get("equity_margin_details") or {}
        return GrowwMargin(
            clear_cash=round(float(payload.get("clear_cash") or 0.0), 2),
            cnc_balance_available=round(float(eq.get("cnc_balance_available") or payload.get("clear_cash") or 0.0), 2),
            mis_balance_available=round(float(eq.get("mis_balance_available") or 0.0), 2),
            net_margin_used=round(float(payload.get("net_margin_used") or 0.0), 2),
            collateral_available=round(float(payload.get("collateral_available") or 0.0), 2),
        )

    def sync_all(self) -> Tuple[List[GrowwHolding], Optional[str]]:
        """Fetch holdings and cash positions, returning combined list and optional warning."""
        holdings = self.fetch_holdings()
        warning: Optional[str] = None
        try:
            positions = self.fetch_positions(segment="CASH")
            existing = {h.symbol for h in holdings}
            for pos in positions:
                if pos.symbol not in existing:
                    holdings.append(pos)
        except Exception as exc:
            warning = f"Holdings synced; cash positions skipped ({exc})"
        return holdings, warning

    def sync_account(self) -> Tuple[List[GrowwHolding], Optional[GrowwMargin], Optional[str]]:
        """Fetch holdings, positions, and available equity margin details."""
        holdings, warning = self.sync_all()
        margin: Optional[GrowwMargin] = None
        try:
            margin = self.fetch_margin()
        except Exception as exc:
            margin_note = f"Margin fetch skipped ({exc})"
            warning = f"{warning}; {margin_note}" if warning else margin_note
        return holdings, margin, warning

    @staticmethod
    def _parse_response(resp: requests.Response, label: str) -> Dict[str, Any]:
        try:
            data = resp.json()
        except ValueError as exc:
            raise GrowwAuthError(f"Groww {label} returned non-JSON response ({resp.status_code}).") from exc

        if resp.status_code in (401, 403):
            raise GrowwAuthError("Groww access token is invalid or expired (tokens expire daily at 6:00 AM IST).")
        if resp.status_code >= 400 or data.get("status") == "FAILURE":
            msg = data.get("error", {}).get("message") or data.get("message") or resp.text
            raise GrowwAuthError(f"Groww {label} request failed: {msg}")
        return data

    @staticmethod
    def _extract_list(data: Dict[str, Any], key: str) -> List[Dict[str, Any]]:
        payload = data.get("payload")
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict):
            if isinstance(payload.get(key), list):
                return payload[key]
            for val in payload.values():
                if isinstance(val, list):
                    return val
        if isinstance(data.get(key), list):
            return data[key]
        return []
