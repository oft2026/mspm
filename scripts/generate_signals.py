"""Step 2: Generate causal stateful EAM signals and signal-comprised SAM datasets."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mspm.pipeline import generate_signals
from mspm.utils.config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--portfolio", action="append", help="Generate datasets for selected portfolio(s)")
    parser.add_argument("--end-date", default=None, help="Optional extended market end date (YYYY-MM-DD)")
    args = parser.parse_args()

    config = load_config(args.config)
    published = generate_signals(config, portfolios=args.portfolio, end_date=args.end_date)
    for port, info in published.items():
        print(f"Published {port}: seeds={list(info['seed_datasets'].keys())}, no_eam={info['no_eam_dataset']}")


if __name__ == "__main__":
    main()
