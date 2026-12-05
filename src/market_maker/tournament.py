"""Pluggable adversarial traders and multi-agent tournament runner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from market_maker.config import AppConfig
from market_maker.market_data import Side
from market_maker.market_simulator import (
    Adversary,
    AdversaryAction,
    AdversaryContext,
    MarketRegime,
    MarketSimulator,
)
from market_maker.metrics import EpisodeMetrics, compute_episode_metrics
from market_maker.strategy import (
    AdaptiveMarketMakerStrategy,
    BaselineFixedSpreadStrategy,
    MarketMakerAgent,
    QuotingStrategy,
)


class InformedTraderAdversary:
    """Trades aggressively in the direction of upcoming price changes."""

    name = "InformedTraderAdversary"

    def __init__(self, trigger_prob: float = 0.45, order_size: float = 15.0, min_edge_ticks: int = 2) -> None:
        self.trigger_prob = trigger_prob
        self.order_size = order_size
        self.min_edge_ticks = min_edge_ticks

    def act(self, ctx: AdversaryContext, rng: np.random.Generator) -> list[AdversaryAction]:
        if rng.random() > self.trigger_prob:
            return []
        edge = ctx.future_price - ctx.mid_price
        if ctx.best_ask is not None and ctx.future_price - ctx.best_ask > 0.02 * self.min_edge_ticks:
            qty = max(2.0, float(round(self.order_size * (0.6 + rng.random()), 2)))
            return [
                AdversaryAction(
                    kind="MARKET_ORDER",
                    side=Side.BUY,
                    quantity=qty,
                    limit_price=ctx.future_price,
                )
            ]
        if ctx.best_bid is not None and ctx.best_bid - ctx.future_price > 0.02 * self.min_edge_ticks:
            qty = max(2.0, float(round(self.order_size * (0.6 + rng.random()), 2)))
            return [
                AdversaryAction(
                    kind="MARKET_ORDER",
                    side=Side.SELL,
                    quantity=qty,
                    limit_price=ctx.future_price,
                )
            ]
        return []


class InventoryExploitationAdversary:
    """Pushes inventory into the market maker's overloaded side to force adverse fills."""

    name = "InventoryExploitationAdversary"

    def __init__(self, threshold_inventory: float = 12.0, burst_size: float = 14.0) -> None:
        self.threshold_inventory = threshold_inventory
        self.burst_size = burst_size

    def act(self, ctx: AdversaryContext, rng: np.random.Generator) -> list[AdversaryAction]:
        inv = ctx.agent_inventory_estimate
        if abs(inv) < self.threshold_inventory or rng.random() > 0.35:
            return []
        # If agent is long (inv > 0), sell aggressively into its bid to push it deeper long
        # or drive price down against its long inventory.
        side = Side.SELL if inv > 0 else Side.BUY
        qty = max(2.0, float(round(self.burst_size * (0.7 + 0.6 * rng.random()), 2)))
        return [AdversaryAction(kind="MARKET_ORDER", side=side, quantity=qty)]


class MomentumAdversary:
    """Detects short-term trade momentum and sweeps resting quotes in trend direction."""

    name = "MomentumAdversary"

    def __init__(self, lookback_trades: int = 8, imbalance_threshold: float = 0.55, size: float = 12.0) -> None:
        self.lookback_trades = lookback_trades
        self.imbalance_threshold = imbalance_threshold
        self.size = size

    def act(self, ctx: AdversaryContext, rng: np.random.Generator) -> list[AdversaryAction]:
        recent = ctx.recent_trades[-self.lookback_trades :]
        if len(recent) < 4:
            return []
        signed = sum(float(t.aggressor_side) * t.quantity for t in recent)
        total = sum(t.quantity for t in recent)
        if total <= 0:
            return []
        imb = signed / total
        if abs(imb) < self.imbalance_threshold or rng.random() > 0.40:
            return []
        side = Side.BUY if imb > 0 else Side.SELL
        qty = max(2.0, float(round(self.size * (0.6 + 0.8 * rng.random()), 2)))
        return [AdversaryAction(kind="MARKET_ORDER", side=side, quantity=qty)]


class LiquidityShockAdversary:
    """Triggers periodic liquidity withdrawals coupled with directional sweeps."""

    name = "LiquidityShockAdversary"

    def __init__(self, period_steps: int = 120, shock_duration: int = 6, sweep_size: float = 18.0) -> None:
        self.period_steps = period_steps
        self.shock_duration = shock_duration
        self.sweep_size = sweep_size

    def act(self, ctx: AdversaryContext, rng: np.random.Generator) -> list[AdversaryAction]:
        phase = ctx.timestamp % self.period_steps
        if phase >= self.shock_duration:
            return []
        actions = [AdversaryAction(kind="WITHDRAW_LIQUIDITY")]
        if phase == 0 or rng.random() < 0.5:
            side = Side.BUY if ctx.future_price >= ctx.mid_price else Side.SELL
            actions.append(
                AdversaryAction(
                    kind="MARKET_ORDER",
                    side=side,
                    quantity=self.sweep_size,
                )
            )
        return actions


def run_episode(
    config: AppConfig,
    strategy_factory: Callable[[AppConfig], QuotingStrategy],
    regime: MarketRegime | str,
    seed: int,
    adversaries: list[Adversary] | None = None,
    split: str = "eval",
    agent_id: str = "MM",
) -> tuple[MarketMakerAgent, EpisodeMetrics]:
    """Run a single deterministic simulation episode and return agent + metrics."""
    sim = MarketSimulator(
        config=config,
        regime=regime,
        seed=seed,
        adversaries=adversaries,
    )
    strategy = strategy_factory(config)
    agent = MarketMakerAgent(agent_id=agent_id, config=config, strategy=strategy)

    for step in range(config.simulation.horizon_steps):
        quote_upd, trades, exec_evs = sim.step(
            step=step,
            agent_inventory_estimate=agent.accounting.inventory,
        )
        agent.on_step(
            step=step,
            quote_update=quote_upd,
            trade_events=trades,
            exec_events=exec_evs,
            simulator=sim,
            true_price=float(sim.true_prices[step]),
        )

    metrics = compute_episode_metrics(agent, config=config, regime=str(regime), seed=seed, split=split)
    return agent, metrics


@dataclass(frozen=True)
class TournamentScenario:
    name: str
    regime: MarketRegime
    adversary_factory: Callable[[], list[Adversary]]


class TournamentRunner:
    """Evaluates registered agents across multiple adversarial tournament scenarios."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._agent_factories: dict[str, Callable[[AppConfig], QuotingStrategy]] = {}
        self._scenarios: list[TournamentScenario] = []

    def register_agent(self, name: str, factory: Callable[[AppConfig], QuotingStrategy]) -> None:
        self._agent_factories[name] = factory

    def register_scenario(self, scenario: TournamentScenario) -> None:
        self._scenarios.append(scenario)

    @classmethod
    def default_tournament(cls, config: AppConfig) -> TournamentRunner:
        runner = cls(config)
        runner.register_agent("AdaptiveAdversarialMM", lambda c: AdaptiveMarketMakerStrategy(c))
        runner.register_agent("BaselineFixedSpread", lambda c: BaselineFixedSpreadStrategy(c))

        runner.register_scenario(
            TournamentScenario(
                name="InformedTrader",
                regime=MarketRegime.ADVERSARIAL_INFORMED,
                adversary_factory=lambda: [InformedTraderAdversary()],
            )
        )
        runner.register_scenario(
            TournamentScenario(
                name="InventoryExploitation",
                regime=MarketRegime.HIGH_VOLATILITY,
                adversary_factory=lambda: [InventoryExploitationAdversary()],
            )
        )
        runner.register_scenario(
            TournamentScenario(
                name="MomentumSweep",
                regime=MarketRegime.TRENDING,
                adversary_factory=lambda: [MomentumAdversary()],
            )
        )
        runner.register_scenario(
            TournamentScenario(
                name="LiquidityShock",
                regime=MarketRegime.LIQUIDITY_SHOCK,
                adversary_factory=lambda: [LiquidityShockAdversary()],
            )
        )
        runner.register_scenario(
            TournamentScenario(
                name="CombinedAdversarial",
                regime=MarketRegime.PRICE_JUMP,
                adversary_factory=lambda: [
                    InformedTraderAdversary(trigger_prob=0.30, order_size=12.0),
                    InventoryExploitationAdversary(threshold_inventory=15.0, burst_size=10.0),
                    MomentumAdversary(),
                ],
            )
        )
        return runner

    def run(self, seeds: tuple[int, ...] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Run all registered agents across all scenarios and seeds; return (detailed_df, leaderboard_df)."""
        eval_seeds = seeds or self.config.simulation.tournament_seeds
        rows: list[dict] = []

        for scenario in self._scenarios:
            for seed in eval_seeds:
                for agent_name, factory in self._agent_factories.items():
                    _, m = run_episode(
                        config=self.config,
                        strategy_factory=factory,
                        regime=scenario.regime,
                        seed=seed,
                        adversaries=scenario.adversary_factory(),
                        split="tournament",
                        agent_id=agent_name[:8],
                    )
                    rows.append(
                        {
                            "scenario": scenario.name,
                            "regime": scenario.regime.value,
                            "seed": seed,
                            "agent": agent_name,
                            "net_pnl": m.net_pnl,
                            "gross_pnl": m.gross_pnl,
                            "total_fees": m.total_fees,
                            "sharpe_ratio": m.sharpe_ratio,
                            "max_drawdown": m.max_drawdown,
                            "spread_capture": m.spread_capture,
                            "adverse_selection_loss": m.adverse_selection_loss,
                            "fill_rate": m.fill_rate,
                            "avg_abs_inventory": m.avg_abs_inventory,
                            "risk_violations": m.risk_violations,
                            "halted": int(m.halted),
                            "mean_toxicity": m.mean_toxicity_score,
                        }
                    )

        detailed_df = pd.DataFrame(rows)
        leaderboard_df = (
            detailed_df.groupby(["scenario", "agent"], as_index=False)
            .agg(
                mean_net_pnl=("net_pnl", "mean"),
                std_net_pnl=("net_pnl", "std"),
                mean_sharpe=("sharpe_ratio", "mean"),
                mean_max_drawdown=("max_drawdown", "mean"),
                mean_spread_capture=("spread_capture", "mean"),
                mean_adverse_loss=("adverse_selection_loss", "mean"),
                total_risk_violations=("risk_violations", "sum"),
                halt_count=("halted", "sum"),
            )
            .sort_values(["scenario", "mean_net_pnl"], ascending=[True, False])
        )
        return detailed_df, leaderboard_df
