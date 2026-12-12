"""Exact NSE Equity Delivery & Groww cost calculator for swing trades."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TradeCostBreakdown:
    buy_value: float
    sell_value: float
    brokerage: float
    stt: float
    exchange_sebi: float
    stamp_duty: float
    dp_charge: float
    gst: float
    total_charges: float
    gross_pnl: float
    net_pnl: float
    breakeven_price: float
    charge_drag_pct: float


def _delivery_brokerage(order_value: float) -> float:
    if order_value <= 0:
        return 0.0
    return min(20.0, max(5.0, order_value * 0.001))


def calculate_groww_delivery_charges(
    entry_price: float,
    exit_price: float,
    quantity: int,
) -> TradeCostBreakdown:
    """Compute Groww NSE equity delivery charges, taxes, net P&L, and breakeven price."""
    if quantity <= 0 or entry_price <= 0 or exit_price <= 0:
        return TradeCostBreakdown(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    buy_val = entry_price * quantity
    sell_val = exit_price * quantity
    turnover = buy_val + sell_val

    brokerage = _delivery_brokerage(buy_val) + _delivery_brokerage(sell_val)
    stt = round(buy_val * 0.001) + round(sell_val * 0.001)
    stamp_duty = round(buy_val * 0.00015)
    exchange_sebi = turnover * (0.0000307 + 0.000001)
    dp_charge = 20.0 if sell_val >= 100.0 else 3.50
    gst = 0.18 * (brokerage + exchange_sebi + dp_charge)

    total_charges = brokerage + stt + stamp_duty + exchange_sebi + dp_charge + gst
    gross_pnl = sell_val - buy_val
    net_pnl = gross_pnl - total_charges
    breakeven_price = (buy_val + total_charges) / quantity
    charge_drag_pct = (total_charges / buy_val) * 100.0

    return TradeCostBreakdown(
        buy_value=round(buy_val, 2),
        sell_value=round(sell_val, 2),
        brokerage=round(brokerage, 2),
        stt=round(stt, 2),
        exchange_sebi=round(exchange_sebi, 2),
        stamp_duty=round(stamp_duty, 2),
        dp_charge=round(dp_charge, 2),
        gst=round(gst, 2),
        total_charges=round(total_charges, 2),
        gross_pnl=round(gross_pnl, 2),
        net_pnl=round(net_pnl, 2),
        breakeven_price=round(breakeven_price, 2),
        charge_drag_pct=round(charge_drag_pct, 2),
    )
