"""Adaptive and baseline market-making strategies and centralized agent runner."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Protocol

from market_maker.accounting import AccountSnapshot, AccountingEngine
from market_maker.config import AppConfig
from market_maker.execution import ExecutionEngine, ExecutionEvent, Order
from market_maker.fair_value import FairValueEstimate, FairValueEstimator
from market_maker.market_data import MarketDataEngine, MarketState, QuoteUpdate, Side, TradeEvent
from market_maker.market_simulator import MarketSimulator
from market_maker.risk_manager import OrderRequest, RiskManager, RiskState
from market_maker.toxicity import ToxicityEngine, ToxicityRegime, ToxicityState


@dataclass(frozen=True)
class QuotePlan:
    bid_price: float | None
    bid_size: float
    ask_price: float | None
    ask_size: float
    cancel_all: bool = False
    reason: str = "NORMAL"
    reservation_price: float = 0.0
    fair_value: float = 0.0


class QuotingStrategy(Protocol):
    name: str

    def compute_quotes(
        self,
        market: MarketState,
        account: AccountSnapshot,
        fair_value: FairValueEstimate,
        toxicity: ToxicityState,
        risk_state: RiskState,
    ) -> QuotePlan:
        ...


def _round_to_tick(price: float, tick_size: float, mode: str = "nearest") -> float:
    if tick_size <= 0:
        return price
    ratio = price / tick_size
    if mode == "floor":
        ticks = math.floor(ratio + 1e-9)
    elif mode == "ceil":
        ticks = math.ceil(ratio - 1e-9)
    else:
        ticks = round(ratio)
    return round(max(tick_size, ticks * tick_size), 8)


class BaselineFixedSpreadStrategy:
    """Naive fixed-spread benchmark strategy with no inventory or toxicity adaptation."""

    name = "BaselineFixedSpread"

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def compute_quotes(
        self,
        market: MarketState,
        account: AccountSnapshot,
        fair_value: FairValueEstimate,
        toxicity: ToxicityState,
        risk_state: RiskState,
    ) -> QuotePlan:
        if risk_state == RiskState.HALTED:
            return QuotePlan(
                bid_price=None,
                bid_size=0.0,
                ask_price=None,
                ask_size=0.0,
                cancel_all=True,
                reason="HALTED",
                reservation_price=market.mid_price,
                fair_value=market.mid_price,
            )

        tick = self.config.simulation.tick_size
        half_spread = self.config.strategy.baseline_half_spread_ticks * tick
        mid = market.mid_price if market.mid_price > 0 else fair_value.fair_value
        bid_px = _round_to_tick(mid - half_spread, tick, mode="floor")
        ask_px = _round_to_tick(mid + half_spread, tick, mode="ceil")
        if ask_px <= bid_px:
            ask_px = round(bid_px + tick, 8)
        sz = self.config.strategy.baseline_quote_size

        return QuotePlan(
            bid_price=bid_px,
            bid_size=sz,
            ask_price=ask_px,
            ask_size=sz,
            cancel_all=False,
            reason="BASELINE_FIXED",
            reservation_price=mid,
            fair_value=mid,
        )


class AdaptiveMarketMakerStrategy:
    """Avellaneda-Stoikov inspired strategy with volatility, liquidity, and toxicity adaptation."""

    def __init__(self, config: AppConfig, enable_toxicity: bool = True) -> None:
        self.config = config
        self.enable_toxicity = enable_toxicity
        self.name = "AdaptiveAdversarialMM" if enable_toxicity else "InventoryOnlyMM"

    def compute_quotes(
        self,
        market: MarketState,
        account: AccountSnapshot,
        fair_value: FairValueEstimate,
        toxicity: ToxicityState,
        risk_state: RiskState,
    ) -> QuotePlan:
        if risk_state == RiskState.HALTED:
            return QuotePlan(
                bid_price=None,
                bid_size=0.0,
                ask_price=None,
                ask_size=0.0,
                cancel_all=True,
                reason="HALTED",
                reservation_price=fair_value.fair_value,
                fair_value=fair_value.fair_value,
            )

        sc = self.config.strategy
        rc = self.config.risk
        tick = self.config.simulation.tick_size

        s_t = fair_value.fair_value
        q_t = account.inventory
        sigma_price = fair_value.volatility * s_t
        sigma_sq = sigma_price ** 2

        # 1. Avellaneda-Stoikov reservation price: r(t) = S(t) - q(t) * gamma * sigma^2(t) * tau
        # augmented with bounded inventory-utilization urgency as |q| approaches risk limit.
        inv_ratio = q_t / max(rc.max_abs_inventory, 1.0)
        reservation_price = s_t - q_t * sc.gamma * sigma_sq * sc.horizon_tau - inv_ratio * 3.0 * tick

        # 2. Optimal base half-spread from A-S + dynamic volatility, liquidity, and toxicity multipliers.
        as_half_spread = 0.5 * sc.gamma * sigma_sq * sc.horizon_tau + (1.0 / sc.gamma) * math.log(
            1.0 + sc.gamma / max(sc.kappa, 1e-6)
        )

        vol_ratio = fair_value.volatility / max(self.config.market.base_volatility, 1e-6)
        vol_adj = 1.0 + sc.volatility_spread_mult * max(0.0, vol_ratio - 1.0)

        top_depth = market.bid_qty + market.ask_qty
        ref_depth = max(sc.base_quote_size * 2.0, 1.0)
        depth_depletion = max(0.0, 1.0 - min(1.0, top_depth / ref_depth))
        liq_adj = 1.0 + sc.liquidity_spread_mult * depth_depletion

        tox_score = toxicity.toxicity_score if self.enable_toxicity else 0.0
        tox_dir = toxicity.threat_direction if self.enable_toxicity else 0.0
        tox_regime = toxicity.regime if self.enable_toxicity else ToxicityRegime.LOW

        tox_adj = 1.0 + sc.toxicity_spread_mult * tox_score
        stale_adj = 1.5 if market.is_stale else 1.0

        # Ensure spread at least covers maker fees plus minimum ticks.
        min_fee_half = s_t * self.config.simulation.maker_fee_bps * 1e-4
        raw_half = max(as_half_spread, min_fee_half + sc.min_half_spread_ticks * tick)
        dynamic_half = raw_half * vol_adj * liq_adj * tox_adj * stale_adj

        min_half = sc.min_half_spread_ticks * tick
        max_half = sc.max_half_spread_ticks * tick
        dynamic_half = min(max_half, max(min_half, dynamic_half))

        # 3. Directional toxicity skew: protect threatened side from informed order flow.
        # threat_direction > 0 => buy flow threatens ask => push ask higher;
        # threat_direction < 0 => sell flow threatens bid => push bid lower.
        skew_ticks = sc.toxicity_skew_mult * tox_score * tox_dir * 6.0
        bid_extra = max(0.0, -skew_ticks) * tick
        ask_extra = max(0.0, skew_ticks) * tick

        bid_px = _round_to_tick(reservation_price - dynamic_half - bid_extra, tick, mode="floor")
        ask_px = _round_to_tick(reservation_price + dynamic_half + ask_extra, tick, mode="ceil")
        if ask_px <= bid_px:
            mid_tick = _round_to_tick(reservation_price, tick)
            bid_px = _round_to_tick(mid_tick - tick, tick, mode="floor")
            ask_px = _round_to_tick(mid_tick + tick, tick, mode="ceil")

        # 4. Dynamic quote sizing based on inventory utilization, toxicity, and stale state.
        inv_util = abs(q_t) / max(rc.max_abs_inventory, 1.0)
        tox_size_scale = max(0.2, 1.0 - 0.75 * tox_score)
        stale_scale = 0.5 if market.is_stale else 1.0
        base_sz = sc.base_quote_size * tox_size_scale * stale_scale

        bid_scale = 1.0
        ask_scale = 1.0
        if q_t > 0:
            # Long inventory: taper bid size, keep/boost ask size to unwind.
            bid_scale = max(0.0, 1.0 - max(0.0, inv_util - 0.2) / max(1.0 - 0.2, 0.1))
            ask_scale = min(1.5, 1.0 + 0.4 * inv_util)
        elif q_t < 0:
            ask_scale = max(0.0, 1.0 - max(0.0, inv_util - 0.2) / max(1.0 - 0.2, 0.1))
            bid_scale = min(1.5, 1.0 + 0.4 * inv_util)

        # Directional toxicity size throttling on threatened side.
        if tox_dir > 0.2:
            ask_scale *= max(0.2, 1.0 - 0.6 * tox_score)
        elif tox_dir < -0.2:
            bid_scale *= max(0.2, 1.0 - 0.6 * tox_score)

        bid_sz = round(min(rc.max_quote_size, max(sc.min_quote_size, base_sz * bid_scale)), 2) if bid_scale > 0.1 else 0.0
        ask_sz = round(min(rc.max_quote_size, max(sc.min_quote_size, base_sz * ask_scale)), 2) if ask_scale > 0.1 else 0.0

        # 5. Regime-level protective overrides.
        final_bid: float | None = bid_px if bid_sz > 0 else None
        final_ask: float | None = ask_px if ask_sz > 0 else None
        reason = "ADAPTIVE_NORMAL"

        if risk_state == RiskState.RISK_REDUCTION:
            reason = "RISK_REDUCTION"
            if q_t > 0:
                final_bid = None
                bid_sz = 0.0
            elif q_t < 0:
                final_ask = None
                ask_sz = 0.0

        if tox_regime == ToxicityRegime.TOXIC:
            reason = "TOXIC_PROTECTION"
            # Cancel/pull the threatened side under extreme toxicity, keep passive unwind side wide.
            if tox_score >= 0.78:
                if tox_dir >= 0.15:
                    final_ask = None
                    ask_sz = 0.0
                elif tox_dir <= -0.15:
                    final_bid = None
                    bid_sz = 0.0
                else:
                    return QuotePlan(
                        bid_price=None,
                        bid_size=0.0,
                        ask_price=None,
                        ask_size=0.0,
                        cancel_all=True,
                        reason="TOXIC_PULL_ALL",
                        reservation_price=reservation_price,
                        fair_value=s_t,
                    )

        return QuotePlan(
            bid_price=final_bid,
            bid_size=bid_sz,
            ask_price=final_ask,
            ask_size=ask_sz,
            cancel_all=False,
            reason=reason,
            reservation_price=reservation_price,
            fair_value=s_t,
        )


@dataclass(frozen=True)
class StepRecord:
    timestamp: int
    mid_price: float
    true_price: float
    fair_value: float
    reservation_price: float
    bid_quote: float | None
    ask_quote: float | None
    inventory: float
    cash: float
    realized_pnl: float
    unrealized_pnl: float
    gross_pnl: float
    net_pnl: float
    total_fees: float
    equity: float
    drawdown: float
    spread_capture: float
    inventory_holding_cost: float
    toxicity_score: float
    flow_toxicity_score: float
    markout_reaction_score: float
    toxicity_regime: str
    risk_state: str
    is_stale: bool


class MarketMakerAgent:
    """Complete event-driven trading agent enforcing risk and execution invariants."""

    def __init__(
        self,
        agent_id: str,
        config: AppConfig,
        strategy: QuotingStrategy,
    ) -> None:
        self.agent_id = agent_id
        self.config = config
        self.strategy = strategy

        self.market_data = MarketDataEngine(
            initial_price=config.simulation.initial_price,
            tick_size=config.simulation.tick_size,
            vol_ewma_alpha=config.fair_value.vol_ewma_alpha,
            base_volatility=config.market.base_volatility,
            trade_window=config.toxicity.window_size,
            stale_data_max_age_steps=config.market.stale_data_max_age_steps,
        )
        self.fair_value_engine = FairValueEstimator(
            config=config.fair_value,
            initial_price=config.simulation.initial_price,
            base_volatility=config.market.base_volatility,
        )
        self.toxicity_engine = ToxicityEngine(
            config=config.toxicity,
            base_volatility=config.market.base_volatility,
        )
        self.accounting = AccountingEngine(
            initial_capital=config.simulation.initial_capital,
            holding_cost_bps_per_step=config.risk.holding_cost_bps_per_step,
        )
        self.execution = ExecutionEngine(agent_id=agent_id, accounting=self.accounting)
        self.risk_manager = RiskManager(config=config.risk)
        self.history: list[StepRecord] = []

    def on_step(
        self,
        step: int,
        quote_update: QuoteUpdate | None,
        trade_events: list[TradeEvent],
        exec_events: list[ExecutionEvent],
        simulator: MarketSimulator | None = None,
        true_price: float = 0.0,
    ) -> QuotePlan:
        """Process all events up to step and emit risk-validated orders/cancellations."""
        # 1. Process execution events (acks, fills, cancels) idempotently FIRST.
        for ev in exec_events:
            self.execution.process_event(ev)

        # 2. Update market data safely.
        if quote_update is not None:
            self.market_data.update_quote(quote_update, current_time=step)
        for tr in trade_events:
            self.market_data.update_trade(tr, current_time=step)

        self.market_data.update_position_view(
            inventory=self.accounting.inventory,
            outstanding_buy_qty=self.execution.open_buy_qty(),
            outstanding_sell_qty=self.execution.open_sell_qty(),
        )
        market_state = self.market_data.advance_time(step)

        # 3. Mark to market & update risk state.
        account_snap = self.accounting.mark_to_market(market_state.mid_price, timestamp=step)
        active_orders = self.execution.active_orders()
        risk_state = self.risk_manager.update_state(account_snap, market_state, active_orders, timestamp=step)

        # 4. Update causal fair value and toxicity estimates.
        fv_est = self.fair_value_engine.update(market_state)
        tox_state = self.toxicity_engine.update(market_state, self.accounting.fills)

        # 5. Cancel orders mandated by risk manager (cannot be bypassed).
        mandatory_cancels = set(self.risk_manager.orders_to_cancel(account_snap, active_orders))
        for oid in mandatory_cancels:
            if self.execution.mark_cancel_requested(oid, timestamp=step) and simulator is not None:
                simulator.cancel_agent_order(oid, step=step)

        # 6. Compute desired quotes from strategy.
        plan = self.strategy.compute_quotes(market_state, account_snap, fv_est, tox_state, risk_state)

        if plan.cancel_all or risk_state == RiskState.HALTED:
            for o in active_orders:
                if o.order_id not in mandatory_cancels and o.cancel_requested_at is None:
                    if self.execution.mark_cancel_requested(o.order_id, timestamp=step) and simulator is not None:
                        simulator.cancel_agent_order(o.order_id, step=step)
            self._record_step(step, market_state, account_snap, fv_est, tox_state, risk_state, plan, true_price)
            return plan

        if not self.risk_manager.validate_quote_pair(plan.bid_price, plan.ask_price):
            plan = QuotePlan(
                bid_price=None,
                bid_size=0.0,
                ask_price=None,
                ask_size=0.0,
                cancel_all=True,
                reason="RISK_PAIR_REJECTED",
                reservation_price=plan.reservation_price,
                fair_value=plan.fair_value,
            )

        # 7. Manage quote replacement cleanly while respecting pending-cancel exposure.
        self._sync_side_quote(
            side=Side.BUY,
            target_price=plan.bid_price,
            target_size=plan.bid_size,
            step=step,
            market_state=market_state,
            account_snap=account_snap,
            simulator=simulator,
        )
        self._sync_side_quote(
            side=Side.SELL,
            target_price=plan.ask_price,
            target_size=plan.ask_size,
            step=step,
            market_state=market_state,
            account_snap=account_snap,
            simulator=simulator,
        )

        self._record_step(step, market_state, account_snap, fv_est, tox_state, risk_state, plan, true_price)
        return plan

    def _sync_side_quote(
        self,
        side: Side,
        target_price: float | None,
        target_size: float,
        step: int,
        market_state: MarketState,
        account_snap: AccountSnapshot,
        simulator: MarketSimulator | None,
    ) -> None:
        tick = self.config.simulation.tick_size
        thresh = self.config.strategy.requote_threshold_ticks * tick
        active_side = [o for o in self.execution.active_orders() if o.side == side]

        if target_price is None or target_size <= 0.0:
            for o in active_side:
                if o.cancel_requested_at is None:
                    if self.execution.mark_cancel_requested(o.order_id, timestamp=step) and simulator is not None:
                        simulator.cancel_agent_order(o.order_id, step=step)
            return

        # Keep an existing non-canceling order if price and size are within hysteresis threshold.
        live_non_canceling = [o for o in active_side if o.cancel_requested_at is None]
        if len(live_non_canceling) == 1:
            existing = live_non_canceling[0]
            price_diff = abs(existing.price - target_price)
            size_diff = abs(existing.remaining_quantity - target_size)
            if price_diff < thresh - 1e-9 and size_diff <= 0.25 * max(target_size, 1.0):
                return

        # Cancel stale orders on this side.
        for o in live_non_canceling:
            if self.execution.mark_cancel_requested(o.order_id, timestamp=step) and simulator is not None:
                simulator.cancel_agent_order(o.order_id, step=step)

        # Submit new order ONLY if RiskManager approves it even WITH pending-cancel orders still active!
        active_all = self.execution.active_orders()
        req = OrderRequest(side=side, price=target_price, quantity=target_size)
        decision = self.risk_manager.validate_order(req, account_snap, market_state, active_all)
        if decision.approved:
            order = self.execution.create_order(side=side, price=target_price, quantity=decision.approved_quantity, timestamp=step)
            if simulator is not None:
                simulator.submit_agent_order(
                    order_id=order.order_id,
                    agent_id=self.agent_id,
                    side=side,
                    price=order.price,
                    quantity=order.quantity,
                    step=step,
                )

    def _record_step(
        self,
        step: int,
        market: MarketState,
        account: AccountSnapshot,
        fv: FairValueEstimate,
        tox: ToxicityState,
        risk_state: RiskState,
        plan: QuotePlan,
        true_price: float,
    ) -> None:
        self.history.append(
            StepRecord(
                timestamp=step,
                mid_price=market.mid_price,
                true_price=true_price if true_price > 0 else market.mid_price,
                fair_value=fv.fair_value,
                reservation_price=plan.reservation_price,
                bid_quote=plan.bid_price,
                ask_quote=plan.ask_price,
                inventory=account.inventory,
                cash=account.cash,
                realized_pnl=account.realized_pnl,
                unrealized_pnl=account.unrealized_pnl,
                gross_pnl=account.gross_pnl,
                net_pnl=account.net_pnl,
                total_fees=account.total_fees,
                equity=account.equity,
                drawdown=account.drawdown,
                spread_capture=account.spread_capture,
                inventory_holding_cost=account.inventory_holding_cost,
                toxicity_score=tox.toxicity_score,
                flow_toxicity_score=tox.flow_toxicity_score,
                markout_reaction_score=tox.markout_reaction_score,
                toxicity_regime=tox.regime.value,
                risk_state=risk_state.value,
                is_stale=market.is_stale,
            )
        )
