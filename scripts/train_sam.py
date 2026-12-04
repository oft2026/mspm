"""Step 3: Train portfolio-level SAM ensemble (and optional No-EAM ablation)."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mspm.pipeline import train_sam
from mspm.utils.config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--portfolio", help="Specific portfolio name (default: all configured portfolios)")
    parser.add_argument("--episodes", type=int, help="Override training episodes")
    parser.add_argument("--with-ablation", action="store_true", help="Also train matched No-EAM baseline")
    parser.add_argument("--workers", type=int, default=4, help="Parallel single-thread CPU workers")
    args = parser.parse_args()

    config = load_config(args.config)
    targets = [args.portfolio] if args.portfolio else list(config.portfolios.keys())
    for name in targets:
        sam_id = train_sam(config, name, use_signals=True, episodes=args.episodes, workers=args.workers)
        print(f"Trained MSPM SAM ({name}): {sam_id}")
        if args.with_ablation:
            ab_id = train_sam(config, name, use_signals=False, episodes=args.episodes, workers=args.workers)
            print(f"Trained No-EAM SAM ({name}/no_eam): {ab_id}")


if __name__ == "__main__":
    main()
