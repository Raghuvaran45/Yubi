"""Run a single configurable simulation episode and print metrics."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from market_maker.config import load_config
from market_maker.market_simulator import MarketRegime
from market_maker.strategy import AdaptiveMarketMakerStrategy, BaselineFixedSpreadStrategy
from market_maker.tournament import run_episode


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single simulation episode")
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--regime", default=MarketRegime.NORMAL.value, choices=[r.value for r in MarketRegime])
    parser.add_argument("--seed", type=int, default=2001)
    parser.add_argument("--strategy", default="adaptive", choices=["adaptive", "baseline"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    factory = (
        (lambda c: AdaptiveMarketMakerStrategy(c, enable_toxicity=True))
        if args.strategy == "adaptive"
        else (lambda c: BaselineFixedSpreadStrategy(c))
    )
    _, metrics = run_episode(cfg, factory, regime=args.regime, seed=args.seed)
    print(json.dumps(asdict(metrics), indent=2))


if __name__ == "__main__":
    main()
