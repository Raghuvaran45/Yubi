"""Tests for centralized RiskManager state machine and order constraints."""

from __future__ import annotations

from market_maker.accounting import AccountingEngine
from market_maker.config import RiskConfig
from market_maker.execution import ExecutionEngine, OrderStatus
from market_maker.market_data import MarketDataEngine, QuoteUpdate, Side
from market_maker.risk_manager import OrderRequest, RiskManager, RiskState


def _make_market(mid: float = 100.0) -> tuple[MarketDataEngine, object]:
    md = MarketDataEngine(initial_price=mid)
    md.update_quote(QuoteUpdate(1, mid - 0.05, mid + 0.05, 20.0, 20.0), current_time=1)
    return md, md.snapshot()


def test_risk_manager_blocks_excess_inventory_and_constraints() -> None:
    rc = RiskConfig(
        max_abs_inventory=20.0,
        soft_inventory_ratio=0.5,
        max_quote_size=10.0,
        max_open_orders=4,
        max_order_notional=1500.0,
        max_permitted_spread_bps=100.0,
        max_session_loss=200.0,
        max_drawdown=250.0,
    )
    rm = RiskManager(rc)
    acc = AccountingEngine(initial_capital=10000.0)
    exe = ExecutionEngine("MM", acc)
    _, mkt = _make_market(100.0)

    snap = acc.mark_to_market(100.0, timestamp=1)
    rm.update_state(snap, mkt, [], timestamp=1)

    # Size > max_quote_size rejected
    assert not rm.validate_order(OrderRequest(Side.BUY, 99.9, 12.0), snap, mkt, []).approved
    # Notional > max_order_notional (100 * 16 > 1500) rejected
    assert not rm.validate_order(OrderRequest(Side.BUY, 160.0, 10.0), snap, mkt, []).approved

    # Worst-case inventory check including PENDING_CANCEL orders
    o1 = exe.create_order(Side.BUY, 99.9, 10.0, timestamp=1)
    exe.mark_cancel_requested(o1.order_id, timestamp=2)
    assert o1.status == OrderStatus.PENDING_CANCEL
    o2 = exe.create_order(Side.BUY, 99.8, 8.0, timestamp=2)

    # Current inv=0, open_buy=18; requesting +5 => 23 > 20 => rejected!
    dec = rm.validate_order(OrderRequest(Side.BUY, 99.7, 5.0), snap, mkt, exe.active_orders())
    assert dec.approved is False
    assert dec.reason == "MAX_INVENTORY_BUY_BREACH"


def test_risk_reduction_and_emergency_halt() -> None:
    rc = RiskConfig(
        max_abs_inventory=30.0,
        soft_inventory_ratio=0.5,
        max_quote_size=15.0,
        max_open_orders=6,
        max_order_notional=5000.0,
        max_permitted_spread_bps=200.0,
        max_session_loss=100.0,
        max_drawdown=120.0,
    )
    rm = RiskManager(rc)
    acc = AccountingEngine(initial_capital=10000.0)
    exe = ExecutionEngine("MM", acc)
    _, mkt = _make_market(100.0)

    # Build +18 long inventory (>= 0.5 * 30 = 15) -> enters RISK_REDUCTION
    acc.process_fill("F1", "O1", 1, Side.BUY, 100.0, 18.0, 0.0, 100.0)
    snap = acc.mark_to_market(100.0, timestamp=2)
    state = rm.update_state(snap, mkt, [], timestamp=2)
    assert state == RiskState.RISK_REDUCTION

    # Risk-increasing BUY must be blocked, risk-reducing SELL must be allowed
    assert rm.validate_order(OrderRequest(Side.BUY, 99.9, 5.0), snap, mkt, []).approved is False
    assert rm.validate_order(OrderRequest(Side.SELL, 100.1, 5.0), snap, mkt, []).approved is True

    # Mark down to trigger session loss halt (-18 * 8 = -144 <= -100)
    snap_loss = acc.mark_to_market(92.0, timestamp=3)
    o_open = exe.create_order(Side.SELL, 100.1, 5.0, timestamp=3)
    state_halt = rm.update_state(snap_loss, mkt, exe.active_orders(), timestamp=3)
    assert state_halt == RiskState.HALTED
    assert rm.validate_order(OrderRequest(Side.SELL, 92.1, 2.0), snap_loss, mkt, exe.active_orders()).approved is False
    assert o_open.order_id in rm.orders_to_cancel(snap_loss, exe.active_orders())
