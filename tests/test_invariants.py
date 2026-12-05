"""Automated verification of the 10 mandatory engineering invariants."""

from __future__ import annotations

import math

import numpy as np
import pytest

from market_maker.config import AppConfig, SimulationConfig, load_config
from market_maker.execution import OrderFillEvent
from market_maker.market_data import QuoteUpdate, Side
from market_maker.market_simulator import MarketRegime, MarketSimulator
from market_maker.risk_manager import OrderRequest, RiskState
from market_maker.strategy import AdaptiveMarketMakerStrategy, MarketMakerAgent
from market_maker.tournament import (
    InformedTraderAdversary,
    LiquidityShockAdversary,
    run_episode,
)


def _test_config(horizon: int = 300) -> AppConfig:
    base = AppConfig()
    return AppConfig(
        simulation=SimulationConfig(horizon_steps=horizon),
        market=base.market,
        fair_value=base.fair_value,
        toxicity=base.toxicity,
        strategy=base.strategy,
        risk=base.risk,
    )


def test_invariant_1_inventory_never_exceeds_hard_limits() -> None:
    cfg = _test_config(350)
    for regime in (MarketRegime.TRENDING, MarketRegime.ADVERSARIAL_INFORMED, MarketRegime.LIQUIDITY_SHOCK):
        agent, _ = run_episode(
            cfg,
            lambda c: AdaptiveMarketMakerStrategy(c),
            regime=regime,
            seed=777,
            adversaries=[InformedTraderAdversary(trigger_prob=0.6, order_size=25.0)],
        )
        for rec in agent.history:
            assert abs(rec.inventory) <= cfg.risk.max_abs_inventory + 1e-9
        assert agent.risk_manager.violation_count == 0


def test_invariant_2_no_risk_increasing_orders_after_emergency_halt() -> None:
    cfg = _test_config(250)
    agent = MarketMakerAgent("MM", cfg, AdaptiveMarketMakerStrategy(cfg))
    # Force an emergency loss breach
    agent.accounting.process_fill("F-LOSS", "O-LOSS", 1, Side.BUY, 100.0, 50.0, 0.0, 100.0)
    agent.on_step(2, QuoteUpdate(2, 60.0, 60.1, 10.0, 10.0), [], [])
    assert agent.risk_manager.state == RiskState.HALTED

    snap = agent.accounting.mark_to_market(60.0, timestamp=2)
    mkt = agent.market_data.snapshot()
    assert agent.risk_manager.validate_order(OrderRequest(Side.BUY, 60.0, 2.0), snap, mkt, []).approved is False
    assert agent.risk_manager.validate_order(OrderRequest(Side.SELL, 60.1, 2.0), snap, mkt, []).approved is False
    assert agent.execution.active_order_count() == 0


def test_invariant_3_duplicate_fills_never_double_count() -> None:
    cfg = _test_config(50)
    agent = MarketMakerAgent("MM", cfg, AdaptiveMarketMakerStrategy(cfg))
    o = agent.execution.create_order(Side.BUY, 99.95, 10.0, timestamp=1)
    fill = OrderFillEvent("EV-1", "FILL-DUP", o.order_id, 2, Side.BUY, 99.95, 5.0, 0.025, 100.0)
    dup_same_ev = OrderFillEvent("EV-1", "FILL-DUP", o.order_id, 2, Side.BUY, 99.95, 5.0, 0.025, 100.0)
    dup_diff_ev = OrderFillEvent("EV-2", "FILL-DUP", o.order_id, 2, Side.BUY, 99.95, 5.0, 0.025, 100.0)

    agent.on_step(2, QuoteUpdate(2, 99.95, 100.05, 10.0, 10.0), [], [fill, dup_same_ev, dup_diff_ev])
    assert agent.accounting.inventory == pytest.approx(5.0)
    assert agent.accounting.total_fees == pytest.approx(0.025)


def test_invariant_4_cash_inventory_pnl_consistency_across_episode() -> None:
    cfg = _test_config(300)
    agent, _ = run_episode(cfg, lambda c: AdaptiveMarketMakerStrategy(c), MarketRegime.PRICE_JUMP, seed=555)
    for rec in agent.history:
        assert rec.equity == pytest.approx(rec.cash + rec.inventory * rec.mid_price, abs=1e-6)
        assert rec.equity == pytest.approx(cfg.simulation.initial_capital + rec.net_pnl, abs=1e-6)
        assert rec.net_pnl == pytest.approx(rec.realized_pnl + rec.unrealized_pnl - rec.total_fees, abs=1e-6)


def test_invariant_5_zero_lookahead_bias() -> None:
    cfg = _test_config(120)
    cutoff = 60

    sim_a = MarketSimulator(cfg, regime=MarketRegime.NORMAL, seed=999)
    sim_b = MarketSimulator(cfg, regime=MarketRegime.NORMAL, seed=999)
    # Dramatically perturb future true prices after cutoff in sim_b only!
    sim_b.true_prices[cutoff + 1 :] *= 1.5

    agent_a = MarketMakerAgent("MM", cfg, AdaptiveMarketMakerStrategy(cfg))
    agent_b = MarketMakerAgent("MM", cfg, AdaptiveMarketMakerStrategy(cfg))

    for step in range(cutoff):
        qa, ta, ea = sim_a.step(step, agent_a.accounting.inventory)
        qb, tb, eb = sim_b.step(step, agent_b.accounting.inventory)
        pa = agent_a.on_step(step, qa, ta, ea, simulator=sim_a)
        pb = agent_b.on_step(step, qb, tb, eb, simulator=sim_b)
        assert pa == pb
        assert agent_a.history[-1] == agent_b.history[-1]


def test_invariant_6_quotes_never_violate_price_qty_constraints() -> None:
    cfg = _test_config(300)
    agent, _ = run_episode(cfg, lambda c: AdaptiveMarketMakerStrategy(c), MarketRegime.HIGH_VOLATILITY, seed=321)
    for o in agent.execution.orders.values():
        assert math.isfinite(o.price) and o.price > 0
        assert math.isfinite(o.quantity) and 0 < o.quantity <= cfg.risk.max_quote_size + 1e-9
        assert o.price * o.quantity <= cfg.risk.max_order_notional + 1e-9
    for rec in agent.history:
        if rec.bid_quote is not None and rec.ask_quote is not None:
            assert rec.bid_quote < rec.ask_quote
            spread_bps = (rec.ask_quote - rec.bid_quote) / (0.5 * (rec.bid_quote + rec.ask_quote)) * 1e4
            assert spread_bps <= cfg.risk.max_permitted_spread_bps + 1e-6


def test_invariant_7_cancellation_never_assumes_immediate_completion() -> None:
    cfg = _test_config(30)
    sim = MarketSimulator(cfg, regime=MarketRegime.NORMAL, seed=11)
    agent = MarketMakerAgent("MM", cfg, AdaptiveMarketMakerStrategy(cfg))

    o = agent.execution.create_order(Side.BUY, 99.98, 5.0, timestamp=0)
    sim.submit_agent_order(o.order_id, "MM", Side.BUY, 99.98, 5.0, step=0)
    # Step 1: order activates at exchange (submit_latency=1)
    q1, t1, e1 = sim.step(1, 0.0)
    for ev in e1:
        agent.execution.process_event(ev)

    # Request cancel at step 1 (cancel_latency=1 => arrives at step 2)
    remaining_before_cancel = o.remaining_quantity
    assert remaining_before_cancel > 0
    agent.execution.mark_cancel_requested(o.order_id, timestamp=1)
    sim.cancel_agent_order(o.order_id, step=1)
    # Immediately after requesting cancel, order must still count toward open exposure!
    assert o.is_active is True
    assert agent.execution.open_buy_qty() == pytest.approx(remaining_before_cancel)

    # Step 2: cancel ack arrives from simulator
    _, _, e2 = sim.step(2, 0.0)
    for ev in e2:
        agent.execution.process_event(ev)
    assert o.is_active is False
    assert agent.execution.open_buy_qty() == pytest.approx(0.0)


def test_invariant_8_operational_under_stale_missing_and_invalid_data() -> None:
    cfg = _test_config(40)
    agent = MarketMakerAgent("MM", cfg, AdaptiveMarketMakerStrategy(cfg))
    agent.on_step(0, QuoteUpdate(0, 99.96, 100.04, 15.0, 15.0), [], [])
    for step in range(1, 20):
        bad_q = None if step % 2 == 0 else QuoteUpdate(step, float("nan"), -5.0, 0.0, 0.0)
        plan = agent.on_step(step, bad_q, [], [])
        assert math.isfinite(plan.fair_value) and plan.fair_value > 0


def test_invariant_9_stability_under_extreme_stress_config() -> None:
    stress_cfg = load_config("config/stress.yaml")
    fast_stress = AppConfig(
        simulation=SimulationConfig(
            horizon_steps=300,
            submit_latency_steps=stress_cfg.simulation.submit_latency_steps,
            cancel_latency_steps=stress_cfg.simulation.cancel_latency_steps,
        ),
        market=stress_cfg.market,
        fair_value=stress_cfg.fair_value,
        toxicity=stress_cfg.toxicity,
        strategy=stress_cfg.strategy,
        risk=stress_cfg.risk,
    )
    agent, metrics = run_episode(
        fast_stress,
        lambda c: AdaptiveMarketMakerStrategy(c),
        regime=MarketRegime.LIQUIDITY_SHOCK,
        seed=888,
        adversaries=[LiquidityShockAdversary(), InformedTraderAdversary()],
    )
    assert len(agent.history) == 300
    assert metrics.risk_violations == 0
    assert all(math.isfinite(h.equity) for h in agent.history)


def test_invariant_10_bit_for_bit_reproducibility() -> None:
    cfg = _test_config(200)
    a1, m1 = run_episode(cfg, lambda c: AdaptiveMarketMakerStrategy(c), MarketRegime.ADVERSARIAL_INFORMED, seed=2026)
    a2, m2 = run_episode(cfg, lambda c: AdaptiveMarketMakerStrategy(c), MarketRegime.ADVERSARIAL_INFORMED, seed=2026)
    assert m1 == m2
    assert a1.history == a2.history
