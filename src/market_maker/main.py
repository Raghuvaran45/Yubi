"""End-to-end CLI entrypoint executing simulation, benchmark, tournament, and reporting."""

from __future__ import annotations

import argparse
from pathlib import Path

from market_maker.config import load_config
from market_maker.reporting import run_benchmark_suite, write_all_reports
from market_maker.tournament import TournamentRunner


def run_pipeline(config_path: str | Path = "config/default.yaml", output_dir: str | Path = "results") -> dict:
    config = load_config(config_path)

    print(f"[1/4] Running multi-regime benchmark (dev={len(config.simulation.dev_seeds)} seeds, eval={len(config.simulation.eval_seeds)} seeds)...")
    benchmark_df, sample_agents = run_benchmark_suite(config, include_dev=True)

    print(f"[2/4] Running adversarial tournament ({len(config.simulation.tournament_seeds)} seeds)...")
    tournament = TournamentRunner.default_tournament(config)
    tourney_detail_df, tourney_lb_df = tournament.run()

    print(f"[3/4] Generating reports and visualizations in {output_dir}/...")
    summary = write_all_reports(
        config=config,
        benchmark_df=benchmark_df,
        tournament_detailed_df=tourney_detail_df,
        tournament_leaderboard_df=tourney_lb_df,
        sample_agents=sample_agents,
        output_dir=output_dir,
    )

    print("[4/4] Performance Summary (Out-of-Sample):")
    for agent_name, stats in summary["out_of_sample_summary"].items():
        print(
            f"  - {agent_name:24s} | Net P&L: {stats['net_pnl_mean']:8.2f} +/- {stats['net_pnl_95ci']:6.2f} "
            f"| Sharpe: {stats['sharpe_mean']:6.2f} | MaxDD: {stats['max_drawdown_mean']:7.2f} "
            f"| Violations: {stats['risk_violations_total']}"
        )

    print("\nAdversarial Tournament Leaderboard (Mean Net P&L):")
    for _, row in tourney_lb_df.iterrows():
        print(
            f"  - {row['scenario']:22s} | {row['agent']:22s} | Net P&L: {row['mean_net_pnl']:8.2f} "
            f"| Sharpe: {row['mean_sharpe']:6.2f} | MaxDD: {row['mean_max_drawdown']:7.2f}"
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Adversarial Market-Making Agent Runner")
    parser.add_argument("--config", default="config/default.yaml", help="Path to YAML configuration file")
    parser.add_argument("--output-dir", default="results", help="Directory for benchmark outputs")
    args = parser.parse_args()
    run_pipeline(config_path=args.config, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
