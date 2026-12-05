"""Tests for adversarial traders, market regimes, and pluggable tournament runner."""

from __future__ import annotations

import numpy as np

from market_maker.config import AppConfig, SimulationConfig
from market_maker.market_data import Side
from market_maker.market_simulator import AdversaryAction, AdversaryContext, MarketRegime
from market_maker.strategy import AdaptiveMarketMakerStrategy
from market_maker.tournament import (
    InformedTraderAdversary,
    InventoryExploitationAdversary,
    LiquidityShockAdversary,
    MomentumAdversary,
    TournamentRunner,
    TournamentScenario,
    run_episode,
)


def _fast_config() -> AppConfig:
    base = AppConfig()
    return AppConfig(
        simulation=SimulationConfig(
            horizon_steps=200,
            dev_seeds=(101,),
            eval_seeds=(201,),
            tournament_seeds=(301,),
        ),
        market=base.market,
        fair_value=base.fair_value,
        toxicity=base.toxicity,
        strategy=base.strategy,
        risk=base.risk,
    )


def test_all_seven_regimes_run_cleanly() -> None:
    cfg = _fast_config()
    for regime in MarketRegime:
        agent, metrics = run_episode(
            cfg,
            lambda c: AdaptiveMarketMakerStrategy(c),
            regime=regime,
            seed=42,
        )
        assert len(agent.history) == cfg.simulation.horizon_steps
        assert metrics.risk_violations == 0


def test_custom_adversary_can_be_plugged_into_tournament() -> None:
    class CustomPulseAdversary:
        name = "CustomPulseAdversary"

        def act(self, ctx: AdversaryContext, rng: np.random.Generator) -> list[AdversaryAction]:
            if ctx.timestamp % 25 == 0:
                return [AdversaryAction(kind="MARKET_ORDER", side=Side.BUY, quantity=8.0)]
            return []

    cfg = _fast_config()
    runner = TournamentRunner(cfg)
    runner.register_agent("AdaptiveMM", lambda c: AdaptiveMarketMakerStrategy(c))
    runner.register_scenario(
        TournamentScenario(
            name="CustomPulse",
            regime=MarketRegime.NORMAL,
            adversary_factory=lambda: [
                CustomPulseAdversary(),
                InformedTraderAdversary(),
                InventoryExploitationAdversary(),
                MomentumAdversary(),
                LiquidityShockAdversary(),
            ],
        )
    )
    detail_df, lb_df = runner.run(seeds=(301,))
    assert len(detail_df) == 1
    assert lb_df.iloc[0]["scenario"] == "CustomPulse"
    assert lb_df.iloc[0]["total_risk_violations"] == 0
