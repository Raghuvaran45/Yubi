"""Unit and property-based tests for AccountingEngine."""

from __future__ import annotations

from hypothesis import given, strategies as st
import pytest

from market_maker.accounting import AccountingEngine
from market_maker.market_data import Side


def test_long_partial_close_and_flip_accounting() -> None:
    acc = AccountingEngine(initial_capital=10000.0)

    assert acc.process_fill("F1", "O1", 1, Side.BUY, 100.0, 10.0, 0.5, 100.05)
    snap = acc.mark_to_market(102.0, timestamp=1)
    assert snap.inventory == pytest.approx(10.0)
    assert snap.realized_pnl == pytest.approx(0.0)
    assert snap.unrealized_pnl == pytest.approx(20.0)
    assert snap.total_fees == pytest.approx(0.5)
    assert snap.net_pnl == pytest.approx(19.5)
    assert snap.equity == pytest.approx(10019.5)

    # Partial close
    assert acc.process_fill("F2", "O2", 2, Side.SELL, 103.0, 4.0, 0.2, 102.9)
    snap = acc.mark_to_market(103.0, timestamp=2)
    assert snap.inventory == pytest.approx(6.0)
    assert snap.realized_pnl == pytest.approx(12.0)
    assert snap.unrealized_pnl == pytest.approx(18.0)
    assert snap.net_pnl == pytest.approx(29.3)
    assert snap.equity == pytest.approx(10029.3)

    # Flip across zero from +6 to -4
    assert acc.process_fill("F3", "O3", 3, Side.SELL, 101.0, 10.0, 0.3, 101.1)
    snap = acc.mark_to_market(99.0, timestamp=3)
    assert snap.inventory == pytest.approx(-4.0)
    assert snap.realized_pnl == pytest.approx(18.0)
    assert snap.unrealized_pnl == pytest.approx(8.0)
    assert snap.total_fees == pytest.approx(1.0)
    assert snap.net_pnl == pytest.approx(25.0)
    assert snap.equity == pytest.approx(10025.0)


def test_duplicate_fill_id_is_idempotent() -> None:
    acc = AccountingEngine(initial_capital=50000.0)
    assert acc.process_fill("DUP-1", "O1", 1, Side.BUY, 100.0, 5.0, 0.25, 100.02) is True
    assert acc.process_fill("DUP-1", "O1", 1, Side.BUY, 100.0, 5.0, 0.25, 100.02) is False

    snap = acc.mark_to_market(100.0, timestamp=1)
    assert snap.inventory == pytest.approx(5.0)
    assert snap.total_fees == pytest.approx(0.25)
    assert acc.duplicate_fill_count == 1


@given(
    fills=st.lists(
        st.tuples(
            st.sampled_from([Side.BUY, Side.SELL]),
            st.floats(min_value=50.0, max_value=150.0, allow_nan=False, allow_infinity=False),
            st.floats(min_value=0.1, max_value=20.0, allow_nan=False, allow_infinity=False),
            st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        ),
        min_size=1,
        max_size=40,
    ),
    mark_price=st.floats(min_value=50.0, max_value=150.0, allow_nan=False, allow_infinity=False),
)
def test_accounting_identity_property(fills, mark_price) -> None:
    initial = 100000.0
    acc = AccountingEngine(initial_capital=initial)
    for idx, (side, price, qty, fee) in enumerate(fills):
        acc.process_fill(f"F-{idx}", f"O-{idx}", idx, side, price, qty, fee, price)
        snap = acc.mark_to_market(mark_price, timestamp=idx)
        assert snap.equity == pytest.approx(snap.cash + snap.inventory * mark_price, abs=1e-6)
        assert snap.equity == pytest.approx(initial + snap.net_pnl, abs=1e-6)
        assert snap.net_pnl == pytest.approx(snap.realized_pnl + snap.unrealized_pnl - snap.total_fees, abs=1e-6)
