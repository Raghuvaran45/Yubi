"""Execution engine with unique order IDs, latency states, and idempotent events."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from market_maker.accounting import AccountingEngine
from market_maker.market_data import Side


class OrderStatus(StrEnum):
    PENDING_NEW = "PENDING_NEW"
    OPEN = "OPEN"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    PENDING_CANCEL = "PENDING_CANCEL"
    FILLED = "FILLED"
    CANCELED = "CANCELED"
    REJECTED = "REJECTED"


@dataclass
class Order:
    order_id: str
    agent_id: str
    side: Side
    price: float
    quantity: float
    filled_quantity: float = 0.0
    status: OrderStatus = OrderStatus.PENDING_NEW
    created_at: int = 0
    ack_at: int | None = None
    cancel_requested_at: int | None = None
    canceled_at: int | None = None
    last_update_at: int = 0

    @property
    def remaining_quantity(self) -> float:
        return max(0.0, self.quantity - self.filled_quantity)

    @property
    def is_active(self) -> bool:
        # PENDING_CANCEL orders remain exposed until cancel confirmation arrives.
        return self.status in (
            OrderStatus.PENDING_NEW,
            OrderStatus.OPEN,
            OrderStatus.PARTIALLY_FILLED,
            OrderStatus.PENDING_CANCEL,
        )


@dataclass(frozen=True)
class OrderAckEvent:
    event_id: str
    order_id: str
    timestamp: int


@dataclass(frozen=True)
class OrderRejectEvent:
    event_id: str
    order_id: str
    timestamp: int
    reason: str


@dataclass(frozen=True)
class OrderFillEvent:
    event_id: str
    fill_id: str
    order_id: str
    timestamp: int
    side: Side
    price: float
    quantity: float
    fee: float
    mid_price_at_fill: float


@dataclass(frozen=True)
class OrderCancelAckEvent:
    event_id: str
    order_id: str
    timestamp: int


ExecutionEvent = OrderAckEvent | OrderRejectEvent | OrderFillEvent | OrderCancelAckEvent


class ExecutionEngine:
    """Manages order lifecycle, outstanding exposure, and idempotent fill/cancel processing."""

    def __init__(self, agent_id: str, accounting: AccountingEngine) -> None:
        self.agent_id = agent_id
        self.accounting = accounting
        self._seq = 0
        self.orders: dict[str, Order] = {}
        self._active_orders: dict[str, Order] = {}
        self._processed_event_ids: set[str] = set()
        self.submitted_order_count = 0
        self.canceled_order_count = 0
        self.rejected_order_count = 0
        self.quote_to_fill_latencies: list[int] = []

    def create_order(self, side: Side, price: float, quantity: float, timestamp: int) -> Order:
        self._seq += 1
        order_id = f"ORD-{self.agent_id}-{self._seq:06d}"
        order = Order(
            order_id=order_id,
            agent_id=self.agent_id,
            side=side,
            price=float(price),
            quantity=float(quantity),
            status=OrderStatus.PENDING_NEW,
            created_at=timestamp,
            last_update_at=timestamp,
        )
        self.orders[order_id] = order
        self._active_orders[order_id] = order
        self.submitted_order_count += 1
        return order

    def mark_cancel_requested(self, order_id: str, timestamp: int) -> bool:
        """Mark an order as PENDING_CANCEL without assuming immediate cancellation."""
        order = self._active_orders.get(order_id)
        if order is None or not order.is_active:
            return False
        if order.status == OrderStatus.PENDING_CANCEL:
            return False
        order.status = OrderStatus.PENDING_CANCEL
        order.cancel_requested_at = timestamp
        order.last_update_at = timestamp
        return True

    def process_event(self, event: ExecutionEvent) -> bool:
        """Process an execution event idempotently."""
        if event.event_id in self._processed_event_ids:
            return False
        self._processed_event_ids.add(event.event_id)

        order = self.orders.get(event.order_id)
        if order is None:
            return False

        if isinstance(event, OrderAckEvent):
            if order.status == OrderStatus.PENDING_NEW:
                order.status = OrderStatus.OPEN
                order.ack_at = event.timestamp
                order.last_update_at = event.timestamp
            return True

        if isinstance(event, OrderRejectEvent):
            if order.is_active:
                order.status = OrderStatus.REJECTED
                order.last_update_at = event.timestamp
                self.rejected_order_count += 1
                self._active_orders.pop(order.order_id, None)
            return True

        if isinstance(event, OrderCancelAckEvent):
            if order.status in (
                OrderStatus.PENDING_NEW,
                OrderStatus.OPEN,
                OrderStatus.PARTIALLY_FILLED,
                OrderStatus.PENDING_CANCEL,
            ):
                order.status = OrderStatus.CANCELED
                order.canceled_at = event.timestamp
                order.last_update_at = event.timestamp
                self.canceled_order_count += 1
                self._active_orders.pop(order.order_id, None)
            return True

        if isinstance(event, OrderFillEvent):
            if order.status in (OrderStatus.FILLED, OrderStatus.CANCELED, OrderStatus.REJECTED):
                # Still guard accounting idempotently, do not corrupt terminal order state.
                return False

            accepted = self.accounting.process_fill(
                fill_id=event.fill_id,
                order_id=event.order_id,
                timestamp=event.timestamp,
                side=event.side,
                price=event.price,
                quantity=event.quantity,
                fee=event.fee,
                mid_price_at_fill=event.mid_price_at_fill,
            )
            if not accepted:
                return False

            order.filled_quantity = min(order.quantity, order.filled_quantity + event.quantity)
            order.last_update_at = event.timestamp
            self.quote_to_fill_latencies.append(max(0, event.timestamp - order.created_at))

            if order.remaining_quantity <= 1e-12:
                order.status = OrderStatus.FILLED
                self._active_orders.pop(order.order_id, None)
            elif order.status != OrderStatus.PENDING_CANCEL:
                order.status = OrderStatus.PARTIALLY_FILLED
            return True

        return False

    def active_orders(self) -> list[Order]:
        return list(self._active_orders.values())

    def open_buy_qty(self) -> float:
        return sum(o.remaining_quantity for o in self._active_orders.values() if o.side == Side.BUY)

    def open_sell_qty(self) -> float:
        return sum(o.remaining_quantity for o in self._active_orders.values() if o.side == Side.SELL)

    def active_order_count(self) -> int:
        return len(self._active_orders)
