"""Step 1: Train foundational AAPL EAM and transfer fine-tuned EAMs."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mspm.artifacts import ArtifactStore
from mspm.pipeline import train_eam, train_eams
from mspm.utils.config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--ticker", help="Train a single ticker instead of all configured tickers")
    parser.add_argument("--steps", type=int, help="Override total environment steps")
    parser.add_argument("--workers", type=int, default=4, help="Parallel single-thread CPU workers")
    parser.add_argument("--no-activate", action="store_true", help="Register candidate without promoting active alias")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.ticker:
        foundation = None
        if args.ticker != config.eam.foundational_ticker:
            foundation = ArtifactStore(config.artifact_dir).active("eam", config.eam.foundational_ticker)
        eid = train_eam(config, args.ticker, foundation_id=foundation, steps=args.steps, activate=not args.no_activate)
        print(f"Registered EAM {args.ticker}: {eid}")
    else:
        trained = train_eams(config, workers=args.workers)
        for (ticker, seed), eid in sorted(trained.items()):
            print(f"Registered EAM {ticker} (seed={seed}): {eid}")


if __name__ == "__main__":
    main()
