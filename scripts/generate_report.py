"""Run full benchmark suite and generate CSV/JSON/PNG artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from market_maker.main import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate full benchmark and tournament report")
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()
    run_pipeline(config_path=args.config, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
