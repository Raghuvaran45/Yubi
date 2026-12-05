"""Tests for ExecutionEngine lifecycle, cancel-in-flight exposure, and idempotency."""

from __future__ import annotations

import pytest

from market_maker.accounting import AccountingEngine
from market_maker.execution import (
    ExecutionEngine,
    OrderAckEvent,
    OrderCancelAckEvent,
    OrderFillEvent,
    OrderStatus,
)
from market_maker.market_data import Side


def test_order_lifecycle_and_cancel_not_immediate() -> None:
    acc = AccountingEngine(initial_capital=100000.0)
    exe = ExecutionEngine(agent_id="MM", accounting=acc)

    o = exe.create_order(Side.BUY, 99.95, 10.0, timestamp=1)
    assert o.status == OrderStatus.PENDING_NEW
    assert o.is_active is True
    assert exe.open_buy_qty() == pytest.approx(10.0)

    exe.process_event(OrderAckEvent("E1", o.order_id, timestamp=2))
    assert o.status == OrderStatus.OPEN

    # Request cancel: must remain active and exposed until OrderCancelAckEvent arrives.
    assert exe.mark_cancel_requested(o.order_id, timestamp=3) is True
    assert o.status == OrderStatus.PENDING_CANCEL
    assert o.is_active is True
    assert exe.open_buy_qty() == pytest.approx(10.0)

    # A fill arriving while cancel is in flight must still update inventory cleanly!
    assert exe.process_event(
        OrderFillEvent("E2", "F1", o.order_id, timestamp=3, side=Side.BUY, price=99.95, quantity=4.0, fee=0.02, mid_price_at_fill=100.0)
    ) is True
    assert acc.inventory == pytest.approx(4.0)
    assert o.remaining_quantity == pytest.approx(6.0)
    assert o.status == OrderStatus.PENDING_CANCEL

    # Now cancel confirmation arrives.
    assert exe.process_event(OrderCancelAckEvent("E3", o.order_id, timestamp=4)) is True
    assert o.status == OrderStatus.CANCELED
    assert o.is_active is False
    assert exe.open_buy_qty() == pytest.approx(0.0)


def test_duplicate_execution_events_ignored() -> None:
    acc = AccountingEngine(initial_capital=100000.0)
    exe = ExecutionEngine(agent_id="MM", accounting=acc)
    o = exe.create_order(Side.SELL, 100.05, 5.0, timestamp=1)
    exe.process_event(OrderAckEvent("E1", o.order_id, timestamp=2))

    fill_ev = OrderFillEvent("E2", "F1", o.order_id, timestamp=3, side=Side.SELL, price=100.05, quantity=5.0, fee=0.025, mid_price_at_fill=100.0)
    assert exe.process_event(fill_ev) is True
    assert exe.process_event(fill_ev) is False
    # Even a different event_id carrying the same fill_id must be rejected by accounting.
    dup_fill_ev = OrderFillEvent("E3", "F1", o.order_id, timestamp=3, side=Side.SELL, price=100.05, quantity=5.0, fee=0.025, mid_price_at_fill=100.0)
    assert exe.process_event(dup_fill_ev) is False
    assert acc.inventory == pytest.approx(-5.0)
