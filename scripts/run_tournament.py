"""Run the adversarial tournament and save results/tournament.csv."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from market_maker.config import load_config
from market_maker.tournament import TournamentRunner


def main() -> None:
    parser = argparse.ArgumentParser(description="Run adversarial market-making tournament")
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--output", default="results/tournament.csv")
    args = parser.parse_args()

    cfg = load_config(args.config)
    runner = TournamentRunner.default_tournament(cfg)
    detail_df, lb_df = runner.run()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    detail_df.to_csv(out, index=False)
    print(lb_df.to_string(index=False))


if __name__ == "__main__":
    main()
