"""Limit order book, market regimes, participants, and event-driven simulator."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum
import heapq
import math
from typing import Callable, Protocol

import numpy as np

from market_maker.config import AppConfig
from market_maker.execution import (
    ExecutionEvent,
    OrderAckEvent,
    OrderCancelAckEvent,
    OrderFillEvent,
    OrderRejectEvent,
)
from market_maker.market_data import BookLevel, QuoteUpdate, Side, TradeEvent


class MarketRegime(StrEnum):
    NORMAL = "normal"
    HIGH_VOLATILITY = "high_volatility"
    LOW_LIQUIDITY = "low_liquidity"
    TRENDING = "trending"
    PRICE_JUMP = "price_jump"
    ADVERSARIAL_INFORMED = "adversarial_informed"
    LIQUIDITY_SHOCK = "liquidity_shock"


@dataclass
class RestingOrder:
    order_id: str
    owner_id: str
    side: Side
    price: float
    remaining_qty: float
    timestamp: int
    is_agent: bool = False


@dataclass(frozen=True)
class SimTrade:
    trade_id: str
    timestamp: int
    price: float
    quantity: float
    aggressor_side: Side
    taker_id: str


class LimitOrderBook:
    """Price-time priority limit order book supporting partial fills and cancellations."""

    def __init__(self, tick_size: float = 0.01) -> None:
        self.tick_size = tick_size
        self._bids: dict[float, deque[RestingOrder]] = {}
        self._asks: dict[float, deque[RestingOrder]] = {}
        self._order_index: dict[str, RestingOrder] = {}
        self._trade_seq = 0
        self._fill_seq = 0
        self._event_seq = 0

    def round_price(self, price: float) -> float:
        ticks = round(price / self.tick_size)
        return round(max(self.tick_size, ticks * self.tick_size), 8)

    def best_bid(self) -> float | None:
        self._prune_empty(self._bids)
        return max(self._bids.keys()) if self._bids else None

    def best_ask(self) -> float | None:
        self._prune_empty(self._asks)
        return min(self._asks.keys()) if self._asks else None

    def top_quantities(self) -> tuple[float, float]:
        bb = self.best_bid()
        ba = self.best_ask()
        bq = sum(o.remaining_qty for o in self._bids[bb]) if bb is not None else 0.0
        aq = sum(o.remaining_qty for o in self._asks[ba]) if ba is not None else 0.0
        return bq, aq

    def depth_levels(self, max_levels: int = 5) -> tuple[tuple[BookLevel, ...], tuple[BookLevel, ...]]:
        self._prune_empty(self._bids)
        self._prune_empty(self._asks)
        bid_prices = sorted(self._bids.keys(), reverse=True)[:max_levels]
        ask_prices = sorted(self._asks.keys())[:max_levels]
        bids = tuple(
            BookLevel(price=p, quantity=sum(o.remaining_qty for o in self._bids[p]))
            for p in bid_prices
        )
        asks = tuple(
            BookLevel(price=p, quantity=sum(o.remaining_qty for o in self._asks[p]))
            for p in ask_prices
        )
        return bids, asks

    def add_limit_order(
        self,
        order_id: str,
        owner_id: str,
        side: Side,
        price: float,
        quantity: float,
        timestamp: int,
        is_agent: bool,
        maker_fee_bps: float,
        taker_fee_bps: float,
        post_only: bool = False,
    ) -> tuple[list[SimTrade], list[ExecutionEvent]]:
        """Insert a limit order; reject if post_only crosses, else match/rest."""
        px = self.round_price(price)
        qty = float(quantity)
        if qty <= 0:
            return [], []

        trades: list[SimTrade] = []
        exec_events: list[ExecutionEvent] = []
        opposite_book = self._asks if side == Side.BUY else self._bids

        if post_only and opposite_book:
            best_opp = min(opposite_book.keys()) if side == Side.BUY else max(opposite_book.keys())
            crosses = (px >= best_opp - 1e-12) if side == Side.BUY else (px <= best_opp + 1e-12)
            if crosses:
                if is_agent:
                    self._event_seq += 1
                    exec_events.append(
                        OrderRejectEvent(
                            event_id=f"EV-{self._event_seq}",
                            order_id=order_id,
                            timestamp=timestamp,
                            reason="POST_ONLY_WOULD_CROSS",
                        )
                    )
                return [], exec_events

        if is_agent:
            self._event_seq += 1
            exec_events.append(
                OrderAckEvent(
                    event_id=f"EV-{self._event_seq}",
                    order_id=order_id,
                    timestamp=timestamp,
                )
            )

        mid_before = self.mid_price() or px

        # Check crossing against opposite book.
        while qty > 1e-12 and opposite_book:
            best_opp = min(opposite_book.keys()) if side == Side.BUY else max(opposite_book.keys())
            crosses = (px >= best_opp - 1e-12) if side == Side.BUY else (px <= best_opp + 1e-12)
            if not crosses:
                break

            level_q = opposite_book[best_opp]
            while level_q and qty > 1e-12:
                resting = level_q[0]
                fill_qty = min(qty, resting.remaining_qty)
                resting.remaining_qty -= fill_qty
                qty -= fill_qty

                self._trade_seq += 1
                trades.append(
                    SimTrade(
                        trade_id=f"TRD-{self._trade_seq}",
                        timestamp=timestamp,
                        price=resting.price,
                        quantity=fill_qty,
                        aggressor_side=side,
                        taker_id=owner_id,
                    )
                )

                if resting.is_agent:
                    fee = resting.price * fill_qty * maker_fee_bps * 1e-4
                    self._fill_seq += 1
                    self._event_seq += 1
                    exec_events.append(
                        OrderFillEvent(
                            event_id=f"EV-{self._event_seq}",
                            fill_id=f"FILL-{self._fill_seq}",
                            order_id=resting.order_id,
                            timestamp=timestamp,
                            side=resting.side,
                            price=resting.price,
                            quantity=fill_qty,
                            fee=fee,
                            mid_price_at_fill=mid_before,
                        )
                    )

                if is_agent:
                    fee = resting.price * fill_qty * taker_fee_bps * 1e-4
                    self._fill_seq += 1
                    self._event_seq += 1
                    exec_events.append(
                        OrderFillEvent(
                            event_id=f"EV-{self._event_seq}",
                            fill_id=f"FILL-{self._fill_seq}",
                            order_id=order_id,
                            timestamp=timestamp,
                            side=side,
                            price=resting.price,
                            quantity=fill_qty,
                            fee=fee,
                            mid_price_at_fill=mid_before,
                        )
                    )

                if resting.remaining_qty <= 1e-12:
                    level_q.popleft()
                    self._order_index.pop(resting.order_id, None)

            if not level_q:
                opposite_book.pop(best_opp, None)

        if qty > 1e-12:
            book = self._bids if side == Side.BUY else self._asks
            if px not in book:
                book[px] = deque()
            order = RestingOrder(
                order_id=order_id,
                owner_id=owner_id,
                side=side,
                price=px,
                remaining_qty=qty,
                timestamp=timestamp,
                is_agent=is_agent,
            )
            book[px].append(order)
            self._order_index[order_id] = order

        return trades, exec_events

    def execute_market_order(
        self,
        taker_id: str,
        side: Side,
        quantity: float,
        timestamp: int,
        maker_fee_bps: float,
        limit_price: float | None = None,
    ) -> tuple[list[SimTrade], list[ExecutionEvent]]:
        """Execute a market (or marketable IOC) order against resting liquidity."""
        qty = float(quantity)
        trades: list[SimTrade] = []
        exec_events: list[ExecutionEvent] = []
        opposite_book = self._asks if side == Side.BUY else self._bids

        while qty > 1e-12 and opposite_book:
            best_opp = min(opposite_book.keys()) if side == Side.BUY else max(opposite_book.keys())
            if limit_price is not None:
                if side == Side.BUY and best_opp > limit_price + 1e-12:
                    break
                if side == Side.SELL and best_opp < limit_price - 1e-12:
                    break

            mid_before = self.mid_price() or best_opp
            level_q = opposite_book[best_opp]
            while level_q and qty > 1e-12:
                resting = level_q[0]
                fill_qty = min(qty, resting.remaining_qty)
                resting.remaining_qty -= fill_qty
                qty -= fill_qty

                self._trade_seq += 1
                trades.append(
                    SimTrade(
                        trade_id=f"TRD-{self._trade_seq}",
                        timestamp=timestamp,
                        price=resting.price,
                        quantity=fill_qty,
                        aggressor_side=side,
                        taker_id=taker_id,
                    )
                )

                if resting.is_agent:
                    fee = resting.price * fill_qty * maker_fee_bps * 1e-4
                    self._fill_seq += 1
                    self._event_seq += 1
                    exec_events.append(
                        OrderFillEvent(
                            event_id=f"EV-{self._event_seq}",
                            fill_id=f"FILL-{self._fill_seq}",
                            order_id=resting.order_id,
                            timestamp=timestamp,
                            side=resting.side,
                            price=resting.price,
                            quantity=fill_qty,
                            fee=fee,
                            mid_price_at_fill=mid_before,
                        )
                    )

                if resting.remaining_qty <= 1e-12:
                    level_q.popleft()
                    self._order_index.pop(resting.order_id, None)

            if not level_q:
                opposite_book.pop(best_opp, None)

        return trades, exec_events

    def cancel_order(self, order_id: str, timestamp: int) -> ExecutionEvent | None:
        order = self._order_index.pop(order_id, None)
        if order is None:
            return None
        book = self._bids if order.side == Side.BUY else self._asks
        level_q = book.get(order.price)
        if level_q is not None:
            try:
                level_q.remove(order)
            except ValueError:
                pass
            if not level_q:
                book.pop(order.price, None)

        if order.is_agent:
            self._event_seq += 1
            return OrderCancelAckEvent(
                event_id=f"EV-{self._event_seq}",
                order_id=order_id,
                timestamp=timestamp,
            )
        return None

    def cancel_owner_orders(self, owner_id: str) -> None:
        to_remove = [oid for oid, o in self._order_index.items() if o.owner_id == owner_id]
        for oid in to_remove:
            self.cancel_order(oid, timestamp=0)

    def mid_price(self) -> float | None:
        bb = self.best_bid()
        ba = self.best_ask()
        if bb is None or ba is None:
            return None
        return 0.5 * (bb + ba)

    def snapshot(self, timestamp: int, fallback_price: float) -> QuoteUpdate:
        bb = self.best_bid()
        ba = self.best_ask()
        if bb is None and ba is None:
            bb = self.round_price(fallback_price - self.tick_size)
            ba = self.round_price(fallback_price + self.tick_size)
        elif bb is None:
            bb = self.round_price(ba - 2 * self.tick_size)
        elif ba is None:
            ba = self.round_price(bb + 2 * self.tick_size)
        bq, aq = self.top_quantities()
        bids, asks = self.depth_levels(5)
        return QuoteUpdate(
            timestamp=timestamp,
            best_bid=bb,
            best_ask=ba,
            bid_qty=bq,
            ask_qty=aq,
            bids=bids,
            asks=asks,
        )

    @staticmethod
    def _prune_empty(book: dict[float, deque[RestingOrder]]) -> None:
        empty = [p for p, q in book.items() if not q]
        for p in empty:
            book.pop(p, None)


@dataclass(frozen=True)
class AdversaryAction:
    kind: str  # "MARKET_ORDER" | "WITHDRAW_LIQUIDITY"
    side: Side = Side.BUY
    quantity: float = 0.0
    limit_price: float | None = None


@dataclass(frozen=True)
class AdversaryContext:
    timestamp: int
    best_bid: float | None
    best_ask: float | None
    mid_price: float
    future_price: float
    recent_trades: tuple[SimTrade, ...]
    agent_inventory_estimate: float


class Adversary(Protocol):
    name: str

    def act(self, ctx: AdversaryContext, rng: np.random.Generator) -> list[AdversaryAction]:
        ...


@dataclass(order=True)
class _LatencyItem:
    deliver_at: int
    seq: int
    kind: str = field(compare=False)  # "SUBMIT" | "CANCEL"
    payload: dict = field(compare=False)


class MarketSimulator:
    """Configurable event-driven market simulator with regimes, latency, and adversaries."""

    def __init__(
        self,
        config: AppConfig,
        regime: MarketRegime | str = MarketRegime.NORMAL,
        seed: int = 42,
        adversaries: list[Adversary] | None = None,
    ) -> None:
        self.config = config
        self.regime = MarketRegime(regime)
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.adversaries = list(adversaries or [])

        self.lob = LimitOrderBook(tick_size=config.simulation.tick_size)
        self.horizon = config.simulation.horizon_steps
        self.lookahead = config.market.informed_lookahead_steps

        self.true_prices = self._generate_price_path()
        self.current_step = 0
        self._bg_seq = 0
        self._latency_seq = 0
        self._latency_queue: list[_LatencyItem] = []
        self._recent_trades: deque[SimTrade] = deque(maxlen=50)

        # Seed initial background order book.
        self._replenish_background_book(step=0, shock_drop=False)

    def _generate_price_path(self) -> np.ndarray:
        n = self.horizon + self.lookahead + 10
        p0 = self.config.simulation.initial_price
        base_vol = self.config.market.base_volatility
        prices = np.empty(n, dtype=np.float64)
        prices[0] = p0

        drift = 0.0
        vol = base_vol
        jump_prob = 0.0
        jump_std = 0.0

        if self.regime == MarketRegime.HIGH_VOLATILITY:
            vol = base_vol * 2.8
        elif self.regime == MarketRegime.TRENDING:
            direction = 1.0 if self.rng.random() < 0.5 else -1.0
            drift = direction * base_vol * 0.15
        elif self.regime == MarketRegime.PRICE_JUMP:
            vol = base_vol * 1.1
            jump_prob = 0.025
            jump_std = base_vol * 8.0
        elif self.regime == MarketRegime.ADVERSARIAL_INFORMED:
            vol = base_vol * 1.5
            jump_prob = 0.015
            jump_std = base_vol * 4.5
        elif self.regime == MarketRegime.LIQUIDITY_SHOCK:
            vol = base_vol * 1.8
            jump_prob = 0.02
            jump_std = base_vol * 5.0

        for t in range(1, n):
            # In trending regime, occasionally flip trend to mimic regime shifts.
            if self.regime == MarketRegime.TRENDING and t % 300 == 0:
                drift = -drift
            ret = drift + vol * self.rng.standard_normal()
            if jump_prob > 0.0 and self.rng.random() < jump_prob:
                ret += jump_std * self.rng.standard_normal()
            prices[t] = max(self.config.simulation.tick_size * 10, prices[t - 1] * math.exp(ret))

        return prices

    def submit_agent_order(self, order_id: str, agent_id: str, side: Side, price: float, quantity: float, step: int) -> None:
        deliver_at = step + self.config.simulation.submit_latency_steps
        self._latency_seq += 1
        heapq.heappush(
            self._latency_queue,
            _LatencyItem(
                deliver_at=deliver_at,
                seq=self._latency_seq,
                kind="SUBMIT",
                payload={
                    "order_id": order_id,
                    "agent_id": agent_id,
                    "side": side,
                    "price": price,
                    "quantity": quantity,
                },
            ),
        )

    def cancel_agent_order(self, order_id: str, step: int) -> None:
        deliver_at = step + self.config.simulation.cancel_latency_steps
        self._latency_seq += 1
        heapq.heappush(
            self._latency_queue,
            _LatencyItem(
                deliver_at=deliver_at,
                seq=self._latency_seq,
                kind="CANCEL",
                payload={"order_id": order_id},
            ),
        )

    def step(
        self,
        step: int,
        agent_inventory_estimate: float = 0.0,
    ) -> tuple[QuoteUpdate, list[TradeEvent], list[ExecutionEvent]]:
        """Advance market by one discrete step and return market & execution events."""
        self.current_step = step
        true_px = float(self.true_prices[step])
        future_px = float(self.true_prices[min(step + self.lookahead, len(self.true_prices) - 1)])

        exec_events: list[ExecutionEvent] = []
        step_trades: list[SimTrade] = []

        # 1. Process latency queue items ready at this step in strict (deliver_at, seq) order.
        while self._latency_queue and self._latency_queue[0].deliver_at <= step:
            item = heapq.heappop(self._latency_queue)
            if item.kind == "CANCEL":
                ev = self.lob.cancel_order(item.payload["order_id"], timestamp=step)
                if ev is not None:
                    exec_events.append(ev)
            elif item.kind == "SUBMIT":
                p = item.payload
                trades, evs = self.lob.add_limit_order(
                    order_id=p["order_id"],
                    owner_id=p["agent_id"],
                    side=p["side"],
                    price=p["price"],
                    quantity=p["quantity"],
                    timestamp=step,
                    is_agent=True,
                    maker_fee_bps=self.config.simulation.maker_fee_bps,
                    taker_fee_bps=self.config.simulation.taker_fee_bps,
                    post_only=True,
                )
                step_trades.extend(trades)
                exec_events.extend(evs)

        # 2. Determine if liquidity shock hits this step.
        shock_active = self.regime == MarketRegime.LIQUIDITY_SHOCK and (step % 150 in range(10, 20))
        if shock_active:
            self.lob.cancel_owner_orders("BG_LP")

        # 3. Replenish passive post-only background liquidity around true_px.
        self._replenish_background_book(step=step, shock_drop=shock_active)

        # 4. Spread-sensitive uninformed order flow.
        bb = self.lob.best_bid()
        ba = self.lob.best_ask()
        spread = (ba - bb) if (bb is not None and ba is not None) else self.config.market.background_spread_ticks * self.config.simulation.tick_size
        base_rate = self.config.market.uninformed_arrival_rate
        if self.regime == MarketRegime.LOW_LIQUIDITY:
            base_rate *= 0.65
        elif self.regime == MarketRegime.HIGH_VOLATILITY:
            base_rate *= 1.35

        eff_spread = max(0.0, spread - 2.0 * self.config.simulation.tick_size)
        lam = base_rate * math.exp(-self.config.market.spread_sensitivity_kappa * eff_spread)
        n_uninformed = int(self.rng.poisson(lam))

        for _ in range(n_uninformed):
            side = Side.BUY if self.rng.random() < 0.5 else Side.SELL
            qty = max(1.0, float(round(self.rng.exponential(5.0) + 1.0, 2)))
            trades, evs = self.lob.execute_market_order(
                taker_id="UNINFORMED",
                side=side,
                quantity=qty,
                timestamp=step,
                maker_fee_bps=self.config.simulation.maker_fee_bps,
            )
            step_trades.extend(trades)
            exec_events.extend(evs)

        # 5. Informed trader flow (snipes stale quotes when future true price diverges).
        informed_prob = self.config.market.informed_arrival_prob
        if self.regime == MarketRegime.ADVERSARIAL_INFORMED:
            informed_prob = min(0.65, informed_prob * 2.4)
        elif self.regime == MarketRegime.PRICE_JUMP:
            informed_prob = min(0.50, informed_prob * 1.7)

        if self.rng.random() < informed_prob:
            bb = self.lob.best_bid()
            ba = self.lob.best_ask()
            fee_edge = true_px * self.config.simulation.taker_fee_bps * 1e-4
            if ba is not None and future_px - ba > fee_edge + self.config.simulation.tick_size:
                qty = max(2.0, float(round(self.rng.exponential(self.config.market.informed_size_mean), 2)))
                trades, evs = self.lob.execute_market_order(
                    taker_id="INFORMED",
                    side=Side.BUY,
                    quantity=qty,
                    timestamp=step,
                    maker_fee_bps=self.config.simulation.maker_fee_bps,
                    limit_price=self.lob.round_price(future_px - fee_edge),
                )
                step_trades.extend(trades)
                exec_events.extend(evs)
            elif bb is not None and bb - future_px > fee_edge + self.config.simulation.tick_size:
                qty = max(2.0, float(round(self.rng.exponential(self.config.market.informed_size_mean), 2)))
                trades, evs = self.lob.execute_market_order(
                    taker_id="INFORMED",
                    side=Side.SELL,
                    quantity=qty,
                    timestamp=step,
                    maker_fee_bps=self.config.simulation.maker_fee_bps,
                    limit_price=self.lob.round_price(future_px + fee_edge),
                )
                step_trades.extend(trades)
                exec_events.extend(evs)

        # 6. Pluggable adversarial traders.
        if self.adversaries:
            ctx = AdversaryContext(
                timestamp=step,
                best_bid=self.lob.best_bid(),
                best_ask=self.lob.best_ask(),
                mid_price=self.lob.mid_price() or true_px,
                future_price=future_px,
                recent_trades=tuple(self._recent_trades),
                agent_inventory_estimate=agent_inventory_estimate,
            )
            for adv in self.adversaries:
                actions = adv.act(ctx, self.rng)
                for act in actions:
                    if act.kind == "WITHDRAW_LIQUIDITY":
                        self.lob.cancel_owner_orders("BG_LP")
                    elif act.kind == "MARKET_ORDER" and act.quantity > 0:
                        trades, evs = self.lob.execute_market_order(
                            taker_id=adv.name,
                            side=act.side,
                            quantity=act.quantity,
                            timestamp=step,
                            maker_fee_bps=self.config.simulation.maker_fee_bps,
                            limit_price=act.limit_price,
                        )
                        step_trades.extend(trades)
                        exec_events.extend(evs)

        for tr in step_trades:
            self._recent_trades.append(tr)

        quote_update = self.lob.snapshot(timestamp=step, fallback_price=true_px)
        trade_events = [
            TradeEvent(
                timestamp=tr.timestamp,
                price=tr.price,
                quantity=tr.quantity,
                aggressor_side=tr.aggressor_side,
                trade_id=tr.trade_id,
            )
            for tr in step_trades
        ]
        return quote_update, trade_events, exec_events

    def _replenish_background_book(self, step: int, shock_drop: bool) -> None:
        self.lob.cancel_owner_orders("BG_LP")
        if shock_drop:
            return

        true_px = float(self.true_prices[step])
        tick = self.config.simulation.tick_size
        bg_half_ticks = max(2, self.config.market.background_spread_ticks // 2)
        levels = self.config.market.background_levels
        level_size = self.config.market.background_level_size

        if self.regime == MarketRegime.LOW_LIQUIDITY:
            bg_half_ticks += 3
            levels = max(2, levels - 2)
            level_size *= 0.35
        elif self.regime == MarketRegime.HIGH_VOLATILITY:
            bg_half_ticks += 2
            level_size *= 0.7

        for lvl in range(levels):
            bid_px = self.lob.round_price(true_px - (bg_half_ticks + lvl) * tick)
            ask_px = self.lob.round_price(true_px + (bg_half_ticks + lvl) * tick)
            qty_b = max(1.0, round(level_size * (0.7 + 0.6 * self.rng.random()), 2))
            qty_a = max(1.0, round(level_size * (0.7 + 0.6 * self.rng.random()), 2))

            self._bg_seq += 1
            self.lob.add_limit_order(
                order_id=f"BG-{self._bg_seq}",
                owner_id="BG_LP",
                side=Side.BUY,
                price=bid_px,
                quantity=qty_b,
                timestamp=step,
                is_agent=False,
                maker_fee_bps=0.0,
                taker_fee_bps=0.0,
                post_only=True,
            )
            self._bg_seq += 1
            self.lob.add_limit_order(
                order_id=f"BG-{self._bg_seq}",
                owner_id="BG_LP",
                side=Side.SELL,
                price=ask_px,
                quantity=qty_a,
                timestamp=step,
                is_agent=False,
                maker_fee_bps=0.0,
                taker_fee_bps=0.0,
                post_only=True,
            )
