"""Market data engine supporting simulated live events and historical replay."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum
import math
from typing import Iterable


class Side(IntEnum):
    BUY = 1
    SELL = -1


@dataclass(frozen=True)
class BookLevel:
    price: float
    quantity: float


@dataclass(frozen=True)
class QuoteUpdate:
    timestamp: int
    best_bid: float
    best_ask: float
    bid_qty: float
    ask_qty: float
    bids: tuple[BookLevel, ...] = ()
    asks: tuple[BookLevel, ...] = ()


@dataclass(frozen=True)
class TradeEvent:
    timestamp: int
    price: float
    quantity: float
    aggressor_side: Side
    trade_id: str = ""


@dataclass(frozen=True)
class MarketState:
    timestamp: int
    best_bid: float
    best_ask: float
    mid_price: float
    reference_price: float
    spread: float
    bid_qty: float
    ask_qty: float
    total_bid_depth: float
    total_ask_depth: float
    imbalance: float
    recent_price_change: float
    realized_volatility: float
    recent_signed_volume: float
    recent_trade_volume: float
    trade_intensity: float
    last_trade_price: float
    is_stale: bool
    stale_steps: int
    last_valid_timestamp: int
    outstanding_buy_qty: float = 0.0
    outstanding_sell_qty: float = 0.0
    inventory: float = 0.0
    recent_trades: tuple[TradeEvent, ...] = field(default_factory=tuple)


def _is_valid_number(value: float) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


class MarketDataEngine:
    """Maintains sanitized causal market state from quote and trade events."""

    def __init__(
        self,
        initial_price: float = 100.0,
        tick_size: float = 0.01,
        vol_ewma_alpha: float = 0.08,
        base_volatility: float = 0.0012,
        trade_window: int = 25,
        stale_data_max_age_steps: int = 5,
    ) -> None:
        self._tick_size = tick_size
        self._vol_alpha = vol_ewma_alpha
        self._stale_max_age = stale_data_max_age_steps
        self._trade_window = trade_window

        half_tick = max(tick_size, 1e-6)
        self._best_bid = initial_price - half_tick
        self._best_ask = initial_price + half_tick
        self._mid_price = initial_price
        self._prev_mid_price = initial_price
        self._bid_qty = 0.0
        self._ask_qty = 0.0
        self._total_bid_depth = 0.0
        self._total_ask_depth = 0.0
        self._imbalance = 0.0
        self._recent_price_change = 0.0
        self._realized_var = base_volatility ** 2
        self._last_trade_price = initial_price

        self._current_time = 0
        self._last_quote_ts = -1
        self._last_trade_ts = -1
        self._last_valid_timestamp = 0
        self._has_received_quote = False

        self._recent_trades: deque[TradeEvent] = deque(maxlen=trade_window)
        self._inventory = 0.0
        self._outstanding_buy_qty = 0.0
        self._outstanding_sell_qty = 0.0

        self.invalid_event_count = 0
        self.out_of_order_count = 0

    def update_quote(self, event: QuoteUpdate, current_time: int | None = None) -> bool:
        """Ingest a quote/book update; reject invalid or out-of-order updates safely."""
        if current_time is not None and current_time > self._current_time:
            self._current_time = current_time

        if not self._is_valid_quote(event):
            self.invalid_event_count += 1
            return False

        if event.timestamp < self._last_quote_ts:
            self.out_of_order_count += 1
            return False

        self._last_quote_ts = event.timestamp
        self._last_valid_timestamp = max(self._last_valid_timestamp, event.timestamp)
        self._current_time = max(self._current_time, event.timestamp)

        new_mid = 0.5 * (event.best_bid + event.best_ask)
        if self._has_received_quote and self._mid_price > 0:
            log_ret = math.log(new_mid / self._mid_price)
            self._realized_var = (1.0 - self._vol_alpha) * self._realized_var + self._vol_alpha * (log_ret ** 2)
            self._recent_price_change = new_mid - self._mid_price
        else:
            self._recent_price_change = 0.0

        self._prev_mid_price = self._mid_price
        self._best_bid = float(event.best_bid)
        self._best_ask = float(event.best_ask)
        self._mid_price = new_mid
        self._bid_qty = float(event.bid_qty)
        self._ask_qty = float(event.ask_qty)

        if event.bids:
            self._total_bid_depth = sum(lvl.quantity for lvl in event.bids if _is_valid_number(lvl.quantity) and lvl.quantity > 0)
        else:
            self._total_bid_depth = self._bid_qty

        if event.asks:
            self._total_ask_depth = sum(lvl.quantity for lvl in event.asks if _is_valid_number(lvl.quantity) and lvl.quantity > 0)
        else:
            self._total_ask_depth = self._ask_qty

        denom = self._bid_qty + self._ask_qty
        self._imbalance = (self._bid_qty - self._ask_qty) / denom if denom > 0 else 0.0
        self._has_received_quote = True
        return True

    def update_trade(self, event: TradeEvent, current_time: int | None = None) -> bool:
        """Ingest a trade print; reject invalid or out-of-order prints safely."""
        if current_time is not None and current_time > self._current_time:
            self._current_time = current_time

        if not self._is_valid_trade(event):
            self.invalid_event_count += 1
            return False

        if event.timestamp < self._last_trade_ts:
            self.out_of_order_count += 1
            return False

        self._last_trade_ts = event.timestamp
        self._last_valid_timestamp = max(self._last_valid_timestamp, event.timestamp)
        self._current_time = max(self._current_time, event.timestamp)
        self._last_trade_price = float(event.price)
        self._recent_trades.append(event)
        return True

    def update_position_view(
        self,
        inventory: float,
        outstanding_buy_qty: float,
        outstanding_sell_qty: float,
    ) -> None:
        self._inventory = float(inventory)
        self._outstanding_buy_qty = float(outstanding_buy_qty)
        self._outstanding_sell_qty = float(outstanding_sell_qty)

    def advance_time(self, current_time: int) -> MarketState:
        if current_time >= self._current_time:
            self._current_time = current_time
        return self.snapshot()

    def snapshot(self) -> MarketState:
        stale_steps = max(0, self._current_time - self._last_valid_timestamp)
        is_stale = (not self._has_received_quote) or (stale_steps > self._stale_max_age)

        signed_vol = sum(t.aggressor_side * t.quantity for t in self._recent_trades)
        total_vol = sum(t.quantity for t in self._recent_trades)

        recent_cutoff = max(0, self._current_time - 5)
        recent_count = sum(1 for t in self._recent_trades if t.timestamp >= recent_cutoff)
        trade_intensity = recent_count / 5.0

        return MarketState(
            timestamp=self._current_time,
            best_bid=self._best_bid,
            best_ask=self._best_ask,
            mid_price=self._mid_price,
            reference_price=self._mid_price,
            spread=max(0.0, self._best_ask - self._best_bid),
            bid_qty=self._bid_qty,
            ask_qty=self._ask_qty,
            total_bid_depth=self._total_bid_depth,
            total_ask_depth=self._total_ask_depth,
            imbalance=self._imbalance,
            recent_price_change=self._recent_price_change,
            realized_volatility=math.sqrt(max(self._realized_var, 1e-12)),
            recent_signed_volume=signed_vol,
            recent_trade_volume=total_vol,
            trade_intensity=trade_intensity,
            last_trade_price=self._last_trade_price,
            is_stale=is_stale,
            stale_steps=stale_steps,
            last_valid_timestamp=self._last_valid_timestamp,
            outstanding_buy_qty=self._outstanding_buy_qty,
            outstanding_sell_qty=self._outstanding_sell_qty,
            inventory=self._inventory,
            recent_trades=tuple(self._recent_trades),
        )

    def replay(self, events: Iterable[QuoteUpdate | TradeEvent]) -> list[MarketState]:
        """Replay a sequence of market events and return snapshots."""
        states: list[MarketState] = []
        for ev in events:
            if isinstance(ev, QuoteUpdate):
                self.update_quote(ev, current_time=ev.timestamp)
            elif isinstance(ev, TradeEvent):
                self.update_trade(ev, current_time=ev.timestamp)
            states.append(self.snapshot())
        return states

    @staticmethod
    def _is_valid_quote(event: QuoteUpdate) -> bool:
        if event.timestamp < 0:
            return False
        if not (
            _is_valid_number(event.best_bid)
            and _is_valid_number(event.best_ask)
            and _is_valid_number(event.bid_qty)
            and _is_valid_number(event.ask_qty)
        ):
            return False
        if event.best_bid <= 0.0 or event.best_ask <= event.best_bid:
            return False
        if event.bid_qty < 0.0 or event.ask_qty < 0.0:
            return False
        return True

    @staticmethod
    def _is_valid_trade(event: TradeEvent) -> bool:
        if event.timestamp < 0:
            return False
        if not (_is_valid_number(event.price) and _is_valid_number(event.quantity)):
            return False
        if event.price <= 0.0 or event.quantity <= 0.0:
            return False
        return True
