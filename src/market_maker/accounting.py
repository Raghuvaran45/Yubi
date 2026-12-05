"""Inventory, cash, and P&L accounting engine with strict consistency invariants."""

from __future__ import annotations

from dataclasses import dataclass

from market_maker.market_data import Side


@dataclass(frozen=True)
class FillRecord:
    fill_id: str
    order_id: str
    timestamp: int
    side: Side
    price: float
    quantity: float
    fee: float
    mid_price_at_fill: float
    spread_capture: float


@dataclass(frozen=True)
class AccountSnapshot:
    timestamp: int
    cash: float
    inventory: float
    avg_entry_price: float
    realized_pnl: float
    unrealized_pnl: float
    total_fees: float
    gross_pnl: float
    net_pnl: float
    equity: float
    peak_equity: float
    drawdown: float
    max_drawdown: float
    spread_capture: float
    inventory_holding_cost: float


class AccountingEngine:
    """Tracks cash, inventory, fees, and realized/unrealized P&L idempotently."""

    def __init__(
        self,
        initial_capital: float = 100000.0,
        holding_cost_bps_per_step: float = 0.0,
    ) -> None:
        if initial_capital <= 0:
            raise ValueError("initial_capital must be positive")
        self.initial_capital = float(initial_capital)
        self._holding_cost_rate = float(holding_cost_bps_per_step) * 1e-4

        self.cash = float(initial_capital)
        self.inventory = 0.0
        self.avg_entry_price = 0.0
        self.realized_pnl = 0.0
        self.total_fees = 0.0
        self.spread_capture = 0.0
        self.inventory_holding_cost = 0.0

        self._last_mark_price = 0.0
        self._last_mark_ts = 0
        self.peak_equity = float(initial_capital)
        self.max_drawdown = 0.0

        self._processed_fill_ids: set[str] = set()
        self.fills: list[FillRecord] = []
        self.duplicate_fill_count = 0

    def process_fill(
        self,
        fill_id: str,
        order_id: str,
        timestamp: int,
        side: Side,
        price: float,
        quantity: float,
        fee: float,
        mid_price_at_fill: float,
    ) -> bool:
        """Process an execution fill idempotently and update cash/inventory/P&L."""
        if fill_id in self._processed_fill_ids:
            self.duplicate_fill_count += 1
            return False

        if quantity <= 0 or price <= 0 or fee < 0:
            raise ValueError(f"Invalid fill parameters: qty={quantity}, price={price}, fee={fee}")

        self._processed_fill_ids.add(fill_id)
        signed_qty = float(side) * float(quantity)
        notional = float(price) * float(quantity)

        # Cash decreases on buys, increases on sells; fee always reduces cash once.
        self.cash -= float(side) * notional + float(fee)
        self.total_fees += float(fee)

        # Spread capture relative to mid price at fill time.
        # Maker buy below mid => (mid - price) > 0; Maker sell above mid => -(mid - price) > 0.
        capture = float(side) * (float(mid_price_at_fill) - float(price)) * float(quantity)
        self.spread_capture += capture

        self._update_position_and_realized(signed_qty, float(price))

        self.fills.append(
            FillRecord(
                fill_id=fill_id,
                order_id=order_id,
                timestamp=timestamp,
                side=side,
                price=float(price),
                quantity=float(quantity),
                fee=float(fee),
                mid_price_at_fill=float(mid_price_at_fill),
                spread_capture=capture,
            )
        )
        self._last_mark_price = float(mid_price_at_fill)
        return True

    def _update_position_and_realized(self, signed_qty: float, fill_price: float) -> None:
        prev_inv = self.inventory
        new_inv = prev_inv + signed_qty

        if abs(new_inv) < 1e-12:
            new_inv = 0.0

        if prev_inv == 0.0 or (prev_inv > 0 and signed_qty > 0) or (prev_inv < 0 and signed_qty < 0):
            # Opening or adding to existing position in the same direction.
            total_abs = abs(prev_inv) + abs(signed_qty)
            if total_abs > 0:
                self.avg_entry_price = (
                    abs(prev_inv) * self.avg_entry_price + abs(signed_qty) * fill_price
                ) / total_abs
            self.inventory = new_inv
            return

        # Reducing, closing, or flipping position.
        closed_qty = min(abs(prev_inv), abs(signed_qty))
        pos_sign = 1.0 if prev_inv > 0 else -1.0
        self.realized_pnl += closed_qty * (fill_price - self.avg_entry_price) * pos_sign

        if new_inv == 0.0:
            self.avg_entry_price = 0.0
        elif (prev_inv > 0 and new_inv < 0) or (prev_inv < 0 and new_inv > 0):
            # Position flipped across zero: remaining inventory is opened at fill_price.
            self.avg_entry_price = fill_price
        # Else partial close: avg_entry_price stays unchanged.

        self.inventory = new_inv

    def mark_to_market(self, mark_price: float, timestamp: int | None = None) -> AccountSnapshot:
        """Compute current unrealized P&L, equity, and drawdown at mark_price."""
        if mark_price <= 0:
            mark_price = self._last_mark_price if self._last_mark_price > 0 else 1.0
        self._last_mark_price = float(mark_price)

        if timestamp is not None and timestamp > self._last_mark_ts:
            elapsed = timestamp - self._last_mark_ts
            self.inventory_holding_cost += (
                abs(self.inventory) * float(mark_price) * self._holding_cost_rate * elapsed
            )
            self._last_mark_ts = timestamp

        unrealized = self.inventory * (float(mark_price) - self.avg_entry_price) if self.inventory != 0.0 else 0.0
        gross_pnl = self.realized_pnl + unrealized
        net_pnl = gross_pnl - self.total_fees
        equity = self.cash + self.inventory * float(mark_price)

        if equity > self.peak_equity:
            self.peak_equity = equity
        drawdown = max(0.0, self.peak_equity - equity)
        if drawdown > self.max_drawdown:
            self.max_drawdown = drawdown

        return AccountSnapshot(
            timestamp=self._last_mark_ts if timestamp is None else timestamp,
            cash=self.cash,
            inventory=self.inventory,
            avg_entry_price=self.avg_entry_price,
            realized_pnl=self.realized_pnl,
            unrealized_pnl=unrealized,
            total_fees=self.total_fees,
            gross_pnl=gross_pnl,
            net_pnl=net_pnl,
            equity=equity,
            peak_equity=self.peak_equity,
            drawdown=drawdown,
            max_drawdown=self.max_drawdown,
            spread_capture=self.spread_capture,
            inventory_holding_cost=self.inventory_holding_cost,
        )
