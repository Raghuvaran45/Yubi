"""Benchmark aggregation, JSON/CSV serialization, and Matplotlib visualizations."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import platform
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from market_maker.config import AppConfig
from market_maker.market_simulator import MarketRegime
from market_maker.metrics import EpisodeMetrics, confidence_interval_95
from market_maker.strategy import (
    AdaptiveMarketMakerStrategy,
    BaselineFixedSpreadStrategy,
    MarketMakerAgent,
)
from market_maker.tournament import TournamentRunner, run_episode


BENCHMARK_REGIMES: tuple[MarketRegime, ...] = (
    MarketRegime.NORMAL,
    MarketRegime.HIGH_VOLATILITY,
    MarketRegime.LOW_LIQUIDITY,
    MarketRegime.TRENDING,
    MarketRegime.PRICE_JUMP,
    MarketRegime.ADVERSARIAL_INFORMED,
    MarketRegime.LIQUIDITY_SHOCK,
)


def run_benchmark_suite(
    config: AppConfig,
    include_dev: bool = True,
) -> tuple[pd.DataFrame, dict[str, MarketMakerAgent]]:
    """Run Adaptive, InventoryOnly ablation, and Baseline strategies across all regimes and seeds."""
    factories = {
        "AdaptiveAdversarialMM": lambda c: AdaptiveMarketMakerStrategy(c, enable_toxicity=True),
        "InventoryOnlyMM": lambda c: AdaptiveMarketMakerStrategy(c, enable_toxicity=False),
        "BaselineFixedSpread": lambda c: BaselineFixedSpreadStrategy(c),
    }

    splits: list[tuple[str, tuple[int, ...]]] = [("eval", config.simulation.eval_seeds)]
    if include_dev:
        splits.insert(0, ("dev", config.simulation.dev_seeds))

    rows: list[dict] = []
    sample_agents: dict[str, MarketMakerAgent] = {}

    for split_name, seeds in splits:
        for regime in BENCHMARK_REGIMES:
            for seed in seeds:
                for agent_name, factory in factories.items():
                    agent, m = run_episode(
                        config=config,
                        strategy_factory=factory,
                        regime=regime,
                        seed=seed,
                        adversaries=None,
                        split=split_name,
                        agent_id=agent_name[:8],
                    )
                    rows.append(asdict(m))
                    if (
                        split_name == "eval"
                        and regime == MarketRegime.ADVERSARIAL_INFORMED
                        and seed == config.simulation.eval_seeds[0]
                    ):
                        sample_agents[agent_name] = agent

    return pd.DataFrame(rows), sample_agents


def generate_plots(
    sample_agents: dict[str, MarketMakerAgent],
    output_dir: Path,
) -> None:
    """Create equity_curve.png, inventory_curve.png, and toxicity_analysis.png."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if not sample_agents:
        return

    # 1. Equity curve comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, agent in sample_agents.items():
        steps = [h.timestamp for h in agent.history]
        net_pnl = [h.net_pnl for h in agent.history]
        ax.plot(steps, net_pnl, label=name, linewidth=1.8)
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.9)
    ax.set_title("Net P&L Trajectory (Out-of-Sample Adversarial Informed Regime)")
    ax.set_xlabel("Simulation Step")
    ax.set_ylabel("Net P&L ($)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "equity_curve.png", dpi=150)
    plt.close(fig)

    # 2. Inventory curve comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, agent in sample_agents.items():
        steps = [h.timestamp for h in agent.history]
        inv = [h.inventory for h in agent.history]
        ax.plot(steps, inv, label=name, linewidth=1.5, alpha=0.9)
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.9)
    ax.set_title("Inventory Trajectory & Exposure Control")
    ax.set_xlabel("Simulation Step")
    ax.set_ylabel("Inventory (Units)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "inventory_curve.png", dpi=150)
    plt.close(fig)

    # 3. Toxicity analysis for Adaptive agent
    adaptive = sample_agents.get("AdaptiveAdversarialMM")
    if adaptive is not None:
        steps = [h.timestamp for h in adaptive.history]
        tox = [h.toxicity_score for h in adaptive.history]
        flow_tox = [h.flow_toxicity_score for h in adaptive.history]
        markout_tox = [h.markout_reaction_score for h in adaptive.history]
        spreads = [
            (h.ask_quote - h.bid_quote) if (h.ask_quote is not None and h.bid_quote is not None) else np.nan
            for h in adaptive.history
        ]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
        ax1.plot(steps, tox, label="Combined Toxicity Score", color="crimson", linewidth=1.6)
        ax1.plot(steps, flow_tox, label="Flow Toxicity (Causal)", color="darkorange", alpha=0.75, linewidth=1.1)
        ax1.plot(steps, markout_tox, label="Adverse Markout Reaction", color="steelblue", alpha=0.75, linewidth=1.1)
        ax1.axhline(adaptive.config.toxicity.enter_elevated, color="orange", linestyle=":", label="Elevated Threshold")
        ax1.axhline(adaptive.config.toxicity.enter_toxic, color="red", linestyle="--", label="Toxic Threshold")
        ax1.set_ylabel("Toxicity Score [0, 1]")
        ax1.set_title("Order-Flow Toxicity Detection & Dynamic Spread Response")
        ax1.legend(loc="upper right", fontsize=8)
        ax1.grid(alpha=0.3)

        ax2.plot(steps, spreads, label="Quoted Bid-Ask Spread ($)", color="navy", linewidth=1.4)
        ax2.set_xlabel("Simulation Step")
        ax2.set_ylabel("Quoted Spread ($)")
        ax2.legend(loc="upper right", fontsize=8)
        ax2.grid(alpha=0.3)

        fig.tight_layout()
        fig.savefig(output_dir / "toxicity_analysis.png", dpi=150)
        plt.close(fig)


def build_summary_dict(
    config: AppConfig,
    benchmark_df: pd.DataFrame,
    tournament_leaderboard_df: pd.DataFrame,
) -> dict:
    """Assemble structured JSON summary with confidence intervals and environment metadata."""
    eval_df = benchmark_df[benchmark_df["split"] == "eval"]
    dev_df = benchmark_df[benchmark_df["split"] == "dev"]

    def summarize_split(df: pd.DataFrame) -> dict:
        out: dict = {}
        for agent_name, grp in df.groupby("agent_name"):
            net_mean, net_std, net_ci = confidence_interval_95(grp["net_pnl"].tolist())
            sharpe_mean, sharpe_std, sharpe_ci = confidence_interval_95(grp["sharpe_ratio"].tolist())
            dd_mean, _, _ = confidence_interval_95(grp["max_drawdown"].tolist())
            out[str(agent_name)] = {
                "episodes": int(len(grp)),
                "net_pnl_mean": round(net_mean, 4),
                "net_pnl_std": round(net_std, 4),
                "net_pnl_95ci": round(net_ci, 4),
                "sharpe_mean": round(sharpe_mean, 4),
                "sharpe_std": round(sharpe_std, 4),
                "sharpe_95ci": round(sharpe_ci, 4),
                "max_drawdown_mean": round(dd_mean, 4),
                "spread_capture_mean": round(float(grp["spread_capture"].mean()), 4),
                "adverse_selection_loss_mean": round(float(grp["adverse_selection_loss"].mean()), 4),
                "markout_5_bps_mean": round(float(grp["markout_5_bps"].mean()), 4),
                "risk_violations_total": int(grp["risk_violations"].sum()),
                "halts_total": int(grp["halted"].sum()),
            }
        return out

    per_regime_eval = {}
    for (regime, agent_name), grp in eval_df.groupby(["regime", "agent_name"]):
        per_regime_eval.setdefault(str(regime), {})[str(agent_name)] = {
            "net_pnl_mean": round(float(grp["net_pnl"].mean()), 4),
            "net_pnl_std": round(float(grp["net_pnl"].std(ddof=1)), 4) if len(grp) > 1 else 0.0,
            "sharpe_mean": round(float(grp["sharpe_ratio"].mean()), 4),
            "max_drawdown_mean": round(float(grp["max_drawdown"].mean()), 4),
            "adverse_selection_loss_mean": round(float(grp["adverse_selection_loss"].mean()), 4),
        }

    return {
        "environment": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
        },
        "parameters": {
            "horizon_steps": config.simulation.horizon_steps,
            "initial_price": config.simulation.initial_price,
            "tick_size": config.simulation.tick_size,
            "initial_capital": config.simulation.initial_capital,
            "maker_fee_bps": config.simulation.maker_fee_bps,
            "taker_fee_bps": config.simulation.taker_fee_bps,
            "submit_latency_steps": config.simulation.submit_latency_steps,
            "cancel_latency_steps": config.simulation.cancel_latency_steps,
            "dev_seeds": list(config.simulation.dev_seeds),
            "eval_seeds": list(config.simulation.eval_seeds),
            "tournament_seeds": list(config.simulation.tournament_seeds),
        },
        "development_summary": summarize_split(dev_df) if not dev_df.empty else {},
        "out_of_sample_summary": summarize_split(eval_df),
        "out_of_sample_by_regime": per_regime_eval,
        "tournament_leaderboard": tournament_leaderboard_df.to_dict(orient="records"),
    }


def write_all_reports(
    config: AppConfig,
    benchmark_df: pd.DataFrame,
    tournament_detailed_df: pd.DataFrame,
    tournament_leaderboard_df: pd.DataFrame,
    sample_agents: dict[str, MarketMakerAgent],
    output_dir: str | Path = "results",
) -> dict:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    benchmark_df.to_csv(out_path / "benchmark.csv", index=False)
    tournament_detailed_df.to_csv(out_path / "tournament.csv", index=False)
    generate_plots(sample_agents, out_path)

    summary = build_summary_dict(config, benchmark_df, tournament_leaderboard_df)
    (out_path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
