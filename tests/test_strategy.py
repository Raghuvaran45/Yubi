"""Tests for AdaptiveMarketMakerStrategy, FairValueEstimator, and MarketDataEngine edge cases."""

from __future__ import annotations

import math

from market_maker.accounting import AccountingEngine
from market_maker.config import AppConfig
from market_maker.fair_value import FairValueEstimator
from market_maker.market_data import MarketDataEngine, QuoteUpdate, Side, TradeEvent
from market_maker.risk_manager import RiskState
from market_maker.strategy import AdaptiveMarketMakerStrategy, MarketMakerAgent
from market_maker.toxicity import ToxicityRegime, ToxicityState


def test_adaptive_strategy_quotes_two_sided_and_skews_for_inventory() -> None:
    cfg = AppConfig()
    strat = AdaptiveMarketMakerStrategy(cfg)
    md = MarketDataEngine(initial_price=100.0)
    md.update_quote(QuoteUpdate(1, 99.96, 100.04, 20.0, 20.0), current_time=1)
    mkt = md.snapshot()

    fv = FairValueEstimator(cfg.fair_value).update(mkt)
    tox_low = ToxicityState(1, 0.1, 0.1, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, ToxicityRegime.LOW)

    acc_flat = AccountingEngine(100000.0).mark_to_market(100.0, timestamp=1)
    plan_flat = strat.compute_quotes(mkt, acc_flat, fv, tox_low, RiskState.NORMAL)
    assert plan_flat.bid_price is not None and plan_flat.ask_price is not None
    assert plan_flat.bid_price < plan_flat.ask_price
    assert plan_flat.bid_size > 0 and plan_flat.ask_size > 0

    # Long inventory should lower reservation price, bid price, and bid size.
    acc_eng = AccountingEngine(100000.0)
    acc_eng.process_fill("F1", "O1", 1, Side.BUY, 100.0, 40.0, 0.0, 100.0)
    acc_long = acc_eng.mark_to_market(100.0, timestamp=2)
    plan_long = strat.compute_quotes(mkt, acc_long, fv, tox_low, RiskState.NORMAL)
    assert plan_long.reservation_price < plan_flat.reservation_price
    assert plan_long.bid_size < plan_flat.bid_size


def test_toxicity_widens_spread_and_skews_threatened_side() -> None:
    cfg = AppConfig()
    strat = AdaptiveMarketMakerStrategy(cfg)
    md = MarketDataEngine(initial_price=100.0)
    md.update_quote(QuoteUpdate(1, 99.96, 100.04, 20.0, 20.0), current_time=1)
    mkt = md.snapshot()
    fv = FairValueEstimator(cfg.fair_value).update(mkt)
    acc = AccountingEngine(100000.0).mark_to_market(100.0, timestamp=1)

    tox_low = ToxicityState(1, 0.05, 0.05, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0, ToxicityRegime.LOW)
    tox_high = ToxicityState(1, 0.72, 0.75, 0.60, 0.80, 0.85, 0.7, 0.6, 0.8, ToxicityRegime.TOXIC)

    plan_calm = strat.compute_quotes(mkt, acc, fv, tox_low, RiskState.NORMAL)
    plan_tox = strat.compute_quotes(mkt, acc, fv, tox_high, RiskState.NORMAL)

    assert plan_calm.bid_price is not None and plan_calm.ask_price is not None
    assert plan_tox.bid_price is not None and plan_tox.ask_price is not None
    assert (plan_tox.ask_price - plan_tox.bid_price) > (plan_calm.ask_price - plan_calm.bid_price)
    # Positive threat_direction => ask pushed up and ask_size reduced
    assert plan_tox.ask_price > plan_calm.ask_price
    assert plan_tox.ask_size < plan_calm.ask_size


def test_invalid_stale_and_out_of_order_market_data_handling() -> None:
    cfg = AppConfig()
    agent = MarketMakerAgent("MM", cfg, AdaptiveMarketMakerStrategy(cfg))

    # Valid initial update
    plan0 = agent.on_step(1, QuoteUpdate(1, 99.95, 100.05, 15.0, 15.0), [], [])
    assert plan0.bid_price is not None and plan0.ask_price is not None

    # Invalid crossed quote, NaN quote, out-of-order quote
    agent.on_step(2, QuoteUpdate(2, 100.10, 100.00, 10.0, 10.0), [], [])
    agent.on_step(3, QuoteUpdate(3, math.nan, 100.05, 10.0, 10.0), [], [])
    agent.on_step(4, QuoteUpdate(0, 99.90, 100.10, 10.0, 10.0), [], [])

    assert agent.market_data.invalid_event_count == 2
    assert agent.market_data.out_of_order_count == 1

    # Advance time past stale_data_max_age_steps with missing updates (None)
    for step in range(5, 15):
        plan = agent.on_step(step, None, [], [])
        assert plan.bid_price is None or math.isfinite(plan.bid_price)
        assert plan.ask_price is None or math.isfinite(plan.ask_price)
    assert agent.history[-1].is_stale is True
