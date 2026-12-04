"""Step 4: Evaluate trained MSPM portfolios against No-EAM, CRP, and BAH baselines."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mspm.pipeline import backtest_portfolio
from mspm.utils.config import load_config


def _fmt_pct(val: float) -> str:
    return f"{val * 100.0:+.2f}%"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--portfolio", default=None)
    parser.add_argument("--start", default=None, help="Override backtest start date (YYYY-MM-DD)")
    parser.add_argument("--end", default=None, help="Override backtest end date (YYYY-MM-DD)")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    config = load_config(args.config)
    targets = [args.portfolio] if args.portfolio else list(config.portfolios.keys())
    for name in targets:
        res = backtest_portfolio(
            config,
            name,
            start_date=args.start,
            end_date=args.end,
            output_dir=args.output_dir,
        )
        m = res["mspm"]
        bah = res["bah"]
        crp = res["crp"]
        print(f"\n=== {name} ({', '.join(res['tickers'])}) | {res['start']} .. {res['end']} ({res['intervals']} days) ===")
        print(f"  MSPM (EAM+SAM)     : Net={_fmt_pct(m['NetReturn'])} | Sortino={m['Sortino']:.2f} | MDD={m['MaxDrawdown']*100:.2f}% | Turnover={m['AnnualTurnover']:.1f}x")
        if res["no_eam"] is not None:
            ne = res["no_eam"]
            print(f"  SAM (No-EAM)       : Net={_fmt_pct(ne['NetReturn'])} | Sortino={ne['Sortino']:.2f} | MDD={ne['MaxDrawdown']*100:.2f}% | Turnover={ne['AnnualTurnover']:.1f}x")
        print(f"  BAH                : Net={_fmt_pct(bah['NetReturn'])} | Sortino={bah['Sortino']:.2f} | MDD={bah['MaxDrawdown']*100:.2f}%")
        print(f"  CRP                : Net={_fmt_pct(crp['NetReturn'])} | Sortino={crp['Sortino']:.2f} | MDD={crp['MaxDrawdown']*100:.2f}%")
        print(f"  Saved plot         : {res['plot']}")


if __name__ == "__main__":
    main()
