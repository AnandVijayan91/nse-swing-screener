"""Phase 2 portfolio-risk analysis in plain language."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class PortfolioPosition:
    symbol: str
    sector: str
    quantity: int
    entry_price: float
    current_price: float
    stop_loss: float = 0.0
    source: str = "Tracker"

    @property
    def current_value(self) -> float:
        return max(0, self.quantity) * max(0.0, self.current_price)

    @property
    def open_risk(self) -> Optional[float]:
        if self.stop_loss <= 0:
            return None
        return max(0, self.quantity) * max(0.0, self.current_price - self.stop_loss)


@dataclass
class PortfolioSummary:
    capital: float
    invested_value: float
    cash_available: float
    open_risk: float
    unknown_risk_value: float
    position_count: int
    sector_values: Dict[str, float] = field(default_factory=dict)
    largest_sector: str = ""
    largest_sector_pct: float = 0.0
    max_total_risk: float = 0.0
    safety_status: str = "Safe"
    warnings: List[str] = field(default_factory=list)
    positions: List[PortfolioPosition] = field(default_factory=list)


@dataclass
class PortfolioFit:
    status: str
    normal_quantity: int
    safer_quantity: int
    reasons: List[str] = field(default_factory=list)


def summarize_portfolio(
    positions: List[PortfolioPosition],
    capital: float,
    risk_per_trade_pct: float,
    cash_available: Optional[float] = None,
) -> PortfolioSummary:
    capital = max(0.0, capital)
    invested = sum(p.current_value for p in positions)
    cash = max(0.0, capital - invested) if cash_available is None else max(0.0, cash_available)
    open_risk = sum(p.open_risk or 0.0 for p in positions)
    unknown = sum(p.current_value for p in positions if p.open_risk is None)
    sectors: Dict[str, float] = {}
    for p in positions:
        sectors[p.sector or "Other"] = sectors.get(p.sector or "Other", 0.0) + p.current_value
    largest_sector, largest_value = max(sectors.items(), key=lambda x: x[1], default=("", 0.0))
    largest_pct = largest_value / capital * 100 if capital else 0.0
    max_total_risk_pct = min(6.0, max(3.0, risk_per_trade_pct * 3.0))
    max_total_risk = capital * max_total_risk_pct / 100.0

    warnings: List[str] = []
    if largest_pct > 35:
        warnings.append(f"{largest_sector} is {largest_pct:.0f}% of your swing money")
    if open_risk > max_total_risk and max_total_risk:
        warnings.append(f"Total planned loss ₹{open_risk:,.0f} is above your safe limit ₹{max_total_risk:,.0f}")
    if len(positions) > 8:
        warnings.append(f"You have {len(positions)} open positions; too many can be hard to manage")
    if invested > capital and capital:
        warnings.append("Invested value is above the swing money set in Settings")
    if unknown:
        warnings.append(f"₹{unknown:,.0f} has no stop loss recorded, so its risk is unknown")

    if open_risk > max_total_risk * 1.25 or largest_pct > 50 or invested > capital * 1.1:
        status = "Too risky"
    elif warnings:
        status = "Be careful"
    else:
        status = "Safe"

    return PortfolioSummary(
        capital=capital,
        invested_value=invested,
        cash_available=cash,
        open_risk=open_risk,
        unknown_risk_value=unknown,
        position_count=len(positions),
        sector_values=sectors,
        largest_sector=largest_sector,
        largest_sector_pct=largest_pct,
        max_total_risk=max_total_risk,
        safety_status=status,
        warnings=warnings,
        positions=positions,
    )


def assess_candidate(
    summary: PortfolioSummary,
    symbol: str,
    sector: str,
    entry_price: float,
    stop_loss: float,
    normal_quantity: int,
    max_position_pct: float,
    correlation: Optional[float] = None,
) -> PortfolioFit:
    reasons: List[str] = []
    if entry_price <= 0 or normal_quantity <= 0:
        return PortfolioFit("Skip for now", normal_quantity, 0, ["No safe quantity fits your current settings"])

    caps = [normal_quantity]
    cash_qty = math.floor(summary.cash_available / entry_price)
    if cash_qty < normal_quantity:
        caps.append(cash_qty)
        reasons.append(f"Only ₹{summary.cash_available:,.0f} cash is available")

    existing_symbol_value = sum(p.current_value for p in summary.positions if p.symbol == symbol)
    single_room = summary.capital * max_position_pct / 100.0 - existing_symbol_value
    single_qty = math.floor(max(0.0, single_room) / entry_price)
    if single_qty < normal_quantity:
        caps.append(single_qty)
        reasons.append(f"You already have ₹{existing_symbol_value:,.0f} in {symbol}" if existing_symbol_value else "This would exceed your maximum money in one stock")

    sector_value = summary.sector_values.get(sector or "Other", 0.0)
    sector_room = summary.capital * 0.35 - sector_value
    sector_qty = math.floor(max(0.0, sector_room) / entry_price)
    if sector_qty < normal_quantity:
        caps.append(sector_qty)
        reasons.append(f"{sector} already uses {sector_value / summary.capital * 100:.0f}% of your swing money" if summary.capital else f"{sector} exposure is already high")

    risk_per_share = max(0.0, entry_price - stop_loss)
    if risk_per_share > 0:
        risk_room = summary.max_total_risk - summary.open_risk
        risk_qty = math.floor(max(0.0, risk_room) / risk_per_share)
        if risk_qty < normal_quantity:
            caps.append(risk_qty)
            reasons.append(f"Total open risk is ₹{summary.open_risk:,.0f}; safe limit is ₹{summary.max_total_risk:,.0f}")

    safer = max(0, min(caps))
    if correlation is not None and correlation >= 0.75 and safer:
        safer = max(0, safer // 2)
        reasons.append("This stock moves very similarly to your existing holdings, so quantity is halved")
    if len(summary.positions) >= 8 and not existing_symbol_value:
        reasons.append("You already have many open positions")

    if safer <= 0:
        status = "Skip for now"
    elif safer < normal_quantity:
        status = "Buy fewer shares"
    else:
        status = "Fits your portfolio"
        reasons.append("Cash, sector exposure, and total risk are within your limits")
    return PortfolioFit(status, normal_quantity, safer, reasons)


def average_correlation(candidate_symbol: str, positions: List[PortfolioPosition], frames: Dict) -> Optional[float]:
    """Average 60-day return correlation with existing positions, when data exists."""
    candidate = frames.get(candidate_symbol)
    if candidate is None or "Close" not in candidate:
        return None
    candidate_returns = candidate["Close"].pct_change().tail(60)
    values = []
    for position in positions:
        frame = frames.get(position.symbol)
        if frame is None or "Close" not in frame or position.symbol == candidate_symbol:
            continue
        joined = candidate_returns.to_frame("candidate").join(
            frame["Close"].pct_change().tail(60).to_frame("holding"), how="inner"
        ).dropna()
        if len(joined) >= 30:
            corr = joined["candidate"].corr(joined["holding"])
            if corr == corr:  # not NaN
                values.append(float(corr))
    return sum(values) / len(values) if values else None


def parse_manual_holdings(text: str) -> List[Dict[str, float | str]]:
    """Parse pasted holdings: SYMBOL, QUANTITY, AVERAGE PRICE[, STOP LOSS]."""
    holdings: List[Dict[str, float | str]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.lower().startswith(("symbol", "stock", "scrip")):
            continue
        parts = [part.strip() for part in line.replace("\t", ",").replace(";", ",").split(",")]
        if len(parts) == 1:
            parts = line.split()
        if len(parts) < 3:
            continue
        try:
            quantity = int(float(parts[1].replace(",", "")))
            average_price = float(parts[2].replace("₹", "").replace(",", ""))
            stop_loss = float(parts[3].replace("₹", "").replace(",", "")) if len(parts) > 3 and parts[3] else 0.0
        except ValueError:
            continue
        symbol = parts[0].upper().replace(".NS", "")
        if symbol and quantity > 0 and average_price > 0:
            holdings.append({
                "symbol": symbol,
                "quantity": quantity,
                "average_price": average_price,
                "stop_loss": stop_loss,
            })
    return holdings
