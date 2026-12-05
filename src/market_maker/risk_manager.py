"""Centralized, non-bypassable inventory and risk manager."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import math

from market_maker.accounting import AccountSnapshot
from market_maker.config import RiskConfig
from market_maker.execution import Order
from market_maker.market_data import MarketState, Side


class RiskState(StrEnum):
    NORMAL = "NORMAL"
    RISK_REDUCTION = "RISK_REDUCTION"
    HALTED = "HALTED"


@dataclass(frozen=True)
class OrderRequest:
    side: Side
    price: float
    quantity: float


@dataclass(frozen=True)
class RiskDecision:
    approved: bool
    reason: str
    approved_quantity: float = 0.0


class RiskManager:
    """Validates every order and enforces hard inventory, exposure, and loss limits."""

    def __init__(self, config: RiskConfig) -> None:
        self.config = config
        self.state = RiskState.NORMAL
        self.halt_reason: str | None = None
        self.rejection_count = 0
        self.violation_count = 0
        self.state_transitions: list[tuple[int, RiskState, str]] = []

    def update_state(
        self,
        account: AccountSnapshot,
        market: MarketState,
        open_orders: list[Order],
        timestamp: int,
    ) -> RiskState:
        """Update operational risk state with explicit transitions."""
        if self.state == RiskState.HALTED:
            return self.state

        if account.net_pnl <= -self.config.max_session_loss:
            self._transition(timestamp, RiskState.HALTED, "MAX_SESSION_LOSS_BREACHED")
            return self.state

        if account.max_drawdown >= self.config.max_drawdown:
            self._transition(timestamp, RiskState.HALTED, "MAX_DRAWDOWN_BREACHED")
            return self.state

        soft_limit = self.config.soft_inventory_ratio * self.config.max_abs_inventory
        abs_inv = abs(account.inventory)

        if abs_inv >= self.config.max_abs_inventory:
            if abs_inv > self.config.max_abs_inventory + 1e-9:
                self.violation_count += 1
            self._transition(timestamp, RiskState.RISK_REDUCTION, "HARD_INVENTORY_LIMIT")
        elif abs_inv >= soft_limit:
            self._transition(timestamp, RiskState.RISK_REDUCTION, "SOFT_INVENTORY_LIMIT")
        elif self.state == RiskState.RISK_REDUCTION and abs_inv <= 0.85 * soft_limit:
            self._transition(timestamp, RiskState.NORMAL, "INVENTORY_RECOVERED")

        return self.state

    def _transition(self, timestamp: int, new_state: RiskState, reason: str) -> None:
        if new_state != self.state:
            self.state = new_state
            if new_state == RiskState.HALTED:
                self.halt_reason = reason
            self.state_transitions.append((timestamp, new_state, reason))

    def validate_order(
        self,
        request: OrderRequest,
        account: AccountSnapshot,
        market: MarketState,
        open_orders: list[Order],
        additional_pending_buy: float = 0.0,
        additional_pending_sell: float = 0.0,
        additional_order_count: int = 0,
    ) -> RiskDecision:
        """Validate a single new order or modification against all risk limits."""
        if self.state == RiskState.HALTED:
            return self._reject("EMERGENCY_HALT")

        if not (math.isfinite(request.price) and math.isfinite(request.quantity)):
            return self._reject("NON_FINITE_ORDER")
        if request.price <= 0.0 or request.quantity <= 0.0:
            return self._reject("NON_POSITIVE_PRICE_OR_QTY")

        if request.quantity > self.config.max_quote_size + 1e-9:
            return self._reject("MAX_QUOTE_SIZE_EXCEEDED")

        if request.price * request.quantity > self.config.max_order_notional + 1e-9:
            return self._reject("MAX_ORDER_NOTIONAL_EXCEEDED")

        if len(open_orders) + additional_order_count >= self.config.max_open_orders:
            return self._reject("MAX_OPEN_ORDERS_EXCEEDED")

        # Check single-order distance from mid to enforce maximum permitted spread.
        if market.mid_price > 0.0:
            half_spread_bps = abs(request.price - market.mid_price) / market.mid_price * 1e4
            if 2.0 * half_spread_bps > self.config.max_permitted_spread_bps + 1e-6:
                return self._reject("MAX_PERMITTED_SPREAD_EXCEEDED")

        open_buy = sum(o.remaining_quantity for o in open_orders if o.is_active and o.side == Side.BUY)
        open_sell = sum(o.remaining_quantity for o in open_orders if o.is_active and o.side == Side.SELL)
        open_buy += additional_pending_buy
        open_sell += additional_pending_sell

        inv = account.inventory
        qty = request.quantity

        # Hard worst-case inventory bound considering all active (incl. PENDING_CANCEL) orders.
        if request.side == Side.BUY:
            worst_case_inv = inv + open_buy + qty
            if worst_case_inv > self.config.max_abs_inventory + 1e-9:
                return self._reject("MAX_INVENTORY_BUY_BREACH")
        else:
            worst_case_inv = inv - open_sell - qty
            if worst_case_inv < -self.config.max_abs_inventory - 1e-9:
                return self._reject("MAX_INVENTORY_SELL_BREACH")

        # In RISK_REDUCTION, block all risk-increasing orders; allow only strictly risk-reducing orders.
        if self.state == RiskState.RISK_REDUCTION:
            if not self._is_strictly_risk_reducing(inv, request.side, qty, open_buy, open_sell):
                return self._reject("RISK_REDUCTION_BLOCKS_INCREASING_ORDER")

        return RiskDecision(approved=True, reason="OK", approved_quantity=qty)

    def validate_quote_pair(
        self,
        bid_price: float | None,
        ask_price: float | None,
    ) -> bool:
        """Ensure two-sided quotes are not crossed and respect maximum spread."""
        if bid_price is None or ask_price is None:
            return True
        if bid_price <= 0 or ask_price <= 0 or bid_price >= ask_price:
            return False
        mid = 0.5 * (bid_price + ask_price)
        spread_bps = (ask_price - bid_price) / mid * 1e4
        return spread_bps <= self.config.max_permitted_spread_bps + 1e-6

    def orders_to_cancel(
        self,
        account: AccountSnapshot,
        open_orders: list[Order],
    ) -> list[str]:
        """Return order IDs that must be canceled to enforce risk state."""
        to_cancel: list[str] = []
        if self.state == RiskState.HALTED:
            return [o.order_id for o in open_orders if o.is_active and o.cancel_requested_at is None]

        inv = account.inventory
        max_inv = self.config.max_abs_inventory

        if self.state == RiskState.RISK_REDUCTION:
            # Cancel orders on the risk-increasing side.
            for order in open_orders:
                if not order.is_active or order.cancel_requested_at is not None:
                    continue
                if inv > 0 and order.side == Side.BUY:
                    to_cancel.append(order.order_id)
                elif inv < 0 and order.side == Side.SELL:
                    to_cancel.append(order.order_id)
            return to_cancel

        # Even in NORMAL state, cancel orders if worst-case exposure would exceed hard limit.
        buy_exposure = inv
        for order in sorted(
            [o for o in open_orders if o.is_active and o.side == Side.BUY],
            key=lambda o: o.created_at,
        ):
            buy_exposure += order.remaining_quantity
            if buy_exposure > max_inv + 1e-9 and order.cancel_requested_at is None:
                to_cancel.append(order.order_id)

        sell_exposure = inv
        for order in sorted(
            [o for o in open_orders if o.is_active and o.side == Side.SELL],
            key=lambda o: o.created_at,
        ):
            sell_exposure -= order.remaining_quantity
            if sell_exposure < -max_inv - 1e-9 and order.cancel_requested_at is None:
                to_cancel.append(order.order_id)

        return to_cancel

    @staticmethod
    def _is_strictly_risk_reducing(
        inventory: float,
        side: Side,
        qty: float,
        open_buy: float,
        open_sell: float,
    ) -> bool:
        if inventory == 0.0:
            return False
        if inventory > 0.0:
            # Must be a SELL and not flip past zero into larger short.
            if side != Side.SELL:
                return False
            return (inventory - open_sell - qty) >= -0.5 * inventory
        else:
            if side != Side.BUY:
                return False
            return (inventory + open_buy + qty) <= -0.5 * inventory

    def _reject(self, reason: str) -> RiskDecision:
        self.rejection_count += 1
        return RiskDecision(approved=False, reason=reason, approved_quantity=0.0)
