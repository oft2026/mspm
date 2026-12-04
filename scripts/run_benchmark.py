"""One-command multi-window out-of-sample benchmark for MSPM Portfolios (a) and (b).

Trains foundational AAPL + transfer EAMs (2009-2015), composes causal signal panels,
trains matched MSPM (with EAM) and SAM (No-EAM) multi-seed ensembles (2016-2019),
and evaluates out-of-sample across 2020 and multi-year holdout windows.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mspm.pipeline import backtest_portfolio, generate_signals, train_eams, train_sam
from mspm.utils.config import load_config
from mspm.utils.io import write_json


DEFAULT_WINDOWS = (
    ("2020_paper", "2020-01-13", "2020-12-31", "2020 Paper Test (Jan 13–Dec 31)"),
    ("2020_full", "2020-01-01", "2020-12-31", "2020 Full Year"),
    ("2021_2023", "2021-01-01", "2023-12-31", "2021–2023 (Bull + Bear)"),
    ("2024_2025", "2024-01-01", "2025-12-31", "2024–2025 (2 Years)"),
    ("2026_ytd", "2026-01-01", "2026-10-30", "2026 (Jan–Oct)"),
    ("2020_2026", "2020-01-01", "2026-10-30", "2020–2026 Continuous (6.8 yrs)"),
)


def render_summary_chart(rows: list[dict], out_dir: Path, out_png: Path) -> None:
    """Render a 2x2 publication-style benchmark figure:
    Top row: Continuous 2020-2026 out-of-sample equity curves ($10k initial, 25 bps fees).
    Bottom row: Out-of-sample cumulative net returns across disjoint windows after 25 bps fees.
    """
    out_png.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.0), dpi=160)

    def _tot_pct(arr: np.ndarray) -> str:
        return f"{(arr[-1] / arr[0] - 1.0) * 100.0:+,.1f}%"

    for idx, (port, title) in enumerate([
        ("portfolio_a", "Portfolio (a): AAPL / AMD / GOOGL"),
        ("portfolio_b", "Portfolio (b): GOOGL / NVDA / TSLA"),
    ]):
        # Top panel: Continuous 2020-2026 out-of-sample wealth curve (following PLOS ONE Figs 7-8)
        ax_top = axes[0, idx]
        npz_files = list((out_dir / "2020_2026").glob(f"{port}_*_equity.npz"))
        if npz_files:
            led = np.load(npz_files[0])
            dts = pd.to_datetime(led["dates"])
            ax_top.plot(
                dts, led["mspm"] / 1e4,
                label=f"MSPM (EAM + SAM)  [{_tot_pct(led['mspm'])}]",
                color="#0f766e", linewidth=2.3,
            )
            if "no_eam" in led:
                ax_top.plot(
                    dts, led["no_eam"] / 1e4,
                    label=f"SAM (No-EAM)  [{_tot_pct(led['no_eam'])}]",
                    color="#3b82f6", linewidth=1.7, linestyle="-.",
                )
            ax_top.plot(
                dts, led["bah_4asset"] / 1e4,
                label=f"BAH (Paper 4-Asset)  [{_tot_pct(led['bah_4asset'])}]",
                color="#7c3aed", linewidth=1.5, linestyle="--",
            )
            ax_top.plot(
                dts, led["crp_4asset"] / 1e4,
                label=f"CRP (Paper 4-Asset)  [{_tot_pct(led['crp_4asset'])}]",
                color="#d97706", linewidth=1.4, linestyle=":",
            )
            ax_top.axvspan(pd.Timestamp("2022-01-01"), pd.Timestamp("2022-12-31"), color="#fee2e2", alpha=0.35, label="2022 Tech Bear")
        ax_top.set_title(f"{title} — 2020–2026 Out-of-Sample Wealth", fontsize=10.2, fontweight="bold")
        ax_top.set_ylabel("Normalized Portfolio Value ($1.0 = $10k)")
        ax_top.grid(True, linestyle=":", alpha=0.45)
        ax_top.legend(fontsize=8.1, loc="upper left")

        # Bottom panel: Multi-window out-of-sample cumulative net returns
        ax_bot = axes[1, idx]
        label_map = {
            "2020_paper": "2020\nPaper Test",
            "2020_full": "2020\nFull Year",
            "2021_2023": "2021–2023\n(Bull + Bear)",
            "2024_2025": "2024–2025\n(2 Years)",
        }
        avail_keys = set(df.loc[df["portfolio"] == port, "window_key"])
        win_keys = [k for k in ("2020_paper", "2020_full", "2021_2023", "2024_2025") if k in avail_keys]
        win_labels = [label_map[k] for k in win_keys]
        sub = df[(df["portfolio"] == port) & (df["window_key"].isin(win_keys))].set_index("window_key").loc[win_keys]
        x = np.arange(len(win_keys))
        w = 0.20
        b1 = ax_bot.bar(x - 1.5 * w, sub["mspm_net"] * 100, width=w, label="MSPM (EAM + SAM)", color="#0f766e")
        b2 = ax_bot.bar(x - 0.5 * w, sub["no_eam_net"] * 100, width=w, label="SAM (No-EAM)", color="#3b82f6")
        b3 = ax_bot.bar(x + 0.5 * w, sub["bah_4asset_net"] * 100, width=w, label="BAH (Paper 4-Asset)", color="#7c3aed")
        b4 = ax_bot.bar(x + 1.5 * w, sub["crp_4asset_net"] * 100, width=w, label="CRP (Paper 4-Asset)", color="#d97706")
        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels(win_labels, fontsize=9.0)
        ax_bot.set_ylabel("Cumulative Net Return (%, after 25 bps)")
        ax_bot.set_title(f"{title} — Out-of-Sample Window Returns", fontsize=10.6, fontweight="bold")
        ymax = max(sub[["mspm_net", "no_eam_net", "bah_4asset_net", "crp_4asset_net"]].max().max() * 100, 10.0)
        ax_bot.set_ylim(0, ymax * 1.20)
        ax_bot.grid(axis="y", linestyle=":", alpha=0.45)
        ax_bot.legend(fontsize=8.2, loc="upper right" if port == "portfolio_b" else "upper left")
        for bar in b1:
            val = bar.get_height()
            ax_bot.text(bar.get_x() + bar.get_width() / 2.0, val + ymax * 0.02, f"{val:+.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0f766e")

    fig.tight_layout(pad=1.6)
    fig.savefig(out_png)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/paper_massive.yaml")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--end-date", default="2026-10-30")
    parser.add_argument("--output-dir", default="results/paper_benchmark")
    parser.add_argument("--chart-path", default=None, help="Optional path to copy the summary figure")
    parser.add_argument("--reuse-eam", action="store_true", help="Reuse active EAM checkpoints already in artifacts")
    args = parser.parse_args()

    t0 = time.monotonic()
    config = load_config(args.config)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.reuse_eam:
        print("[1/4] Reusing active EAMs in artifact store...", flush=True)
    else:
        print(f"[1/4] Training EAMs ({config.data.provider}, seeds={config.sam.ensemble_seeds}, workers={args.workers})...", flush=True)
        train_eams(config, workers=args.workers, end_date=args.end_date)

    print("[2/4] Generating causal stateful EAM signals & portfolio panels...", flush=True)
    generate_signals(config, end_date=args.end_date)

    print(f"[3/4] Training MSPM and No-EAM SAM ensembles (workers={args.workers})...", flush=True)
    for port in config.portfolios:
        train_sam(config, port, use_signals=True, workers=args.workers)
        train_sam(config, port, use_signals=False, workers=args.workers)

    print("[4/4] Running multi-window deterministic out-of-sample evaluation...", flush=True)
    rows = []
    for w_key, w_start, w_end, w_label in DEFAULT_WINDOWS:
        if w_start > args.end_date:
            continue
        eff_end = min(w_end, args.end_date)
        for port in config.portfolios:
            res = backtest_portfolio(
                config,
                port,
                start_date=w_start,
                end_date=eff_end,
                output_dir=out_dir / w_key,
                include_no_eam=True,
            )
            m = res["mspm"]
            ne = res["no_eam"]
            b4 = res["bah_4asset"]
            c4 = res["crp_4asset"]
            row = {
                "window_key": w_key,
                "window_label": w_label,
                "portfolio": port,
                "tickers": "/".join(res["tickers"]),
                "intervals": res["intervals"],
                "start": res["start"],
                "end": res["end"],
                "mspm_net": m["NetReturn"],
                "mspm_gross": m["GrossReturn"],
                "mspm_sortino": m["Sortino"],
                "mspm_sharpe": m["Sharpe"],
                "mspm_mdd": m["MaxDrawdown"],
                "mspm_turnover": m["AnnualTurnover"],
                "mspm_fees_usd": m["FeesUSD"],
                "no_eam_net": ne["NetReturn"],
                "no_eam_sortino": ne["Sortino"],
                "no_eam_mdd": ne["MaxDrawdown"],
                "no_eam_turnover": ne["AnnualTurnover"],
                "eam_lift_pp": (m["NetReturn"] - ne["NetReturn"]) * 100.0,
                "bah_4asset_net": b4["NetReturn"],
                "crp_4asset_net": c4["NetReturn"],
            }
            rows.append(row)
            print(
                f"  {w_key:11s} | {port:11s} | MSPM={row['mspm_net']*100:+7.2f}% "
                f"(No-EAM {row['no_eam_net']*100:+7.2f}%, Lift {row['eam_lift_pp']:+6.2f}pp, "
                f"TO {row['mspm_turnover']:4.1f}x, MDD {row['mspm_mdd']*100:5.2f}%) | "
                f"BAH={row['bah_4asset_net']*100:+7.2f}% | CRP={row['crp_4asset_net']*100:+7.2f}%",
                flush=True,
            )

    summary_csv = out_dir / "summary.csv"
    pd.DataFrame(rows).to_csv(summary_csv, index=False)
    chart_out = out_dir / "mspm_results.png"
    render_summary_chart(rows, out_dir, chart_out)
    if args.chart_path:
        target_chart = Path(args.chart_path)
        target_chart.parent.mkdir(parents=True, exist_ok=True)
        target_chart.write_bytes(chart_out.read_bytes())
    write_json(out_dir / "summary.json", {"elapsed_seconds": time.monotonic() - t0, "rows": rows})
    print(f"\nCompleted in {time.monotonic() - t0:.1f}s -> {summary_csv}", flush=True)


if __name__ == "__main__":
    main()
