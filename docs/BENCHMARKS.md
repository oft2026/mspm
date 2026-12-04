# Benchmark Guide & Paper Comparison

This guide documents the chronological split protocol, benchmark conventions, multi-window out-of-sample results (`2020–2026`), comparison with the original paper, and local sentiment integration.

## 1. Chronological Split Protocol

Training, validation, and out-of-sample evaluation periods are disjoint:

| Stage | Calendar Period | Usage |
|---|---|---|
| **EAM Training** | `2009-01-01` – `2014-12-31` (`TSLA` from IPO `2010-06-29`) | Train foundational `AAPL` EAM (`25,000` steps) and fine-tune transfer EAMs (`20,000` steps) |
| **EAM Validation** | `2015-01-01` – `2015-12-31` | Deterministic checkpoint selection on single-stock net return and drawdown |
| **SAM Training** | `2016-01-01` – `2018-12-31` | Train portfolio EIIE GAE-PPO agents (`200` episodes, `window=40` for Portfolio (a), `window=80` for Portfolio (b)) using frozen EAMs |
| **SAM Validation** | `2019-01-01` – `2019-12-31` | Deterministic checkpoint selection under 25 bps one-way commissions |
| **Primary Test** | `2020-01-01` – `2020-12-31` (and `2020-01-13` – `2020-12-31`) | Frozen out-of-sample evaluation on the 2020 test year |
| **Extended Holdouts** | `2021–2023`, `2024–2025`, `2026-01..10` | Multi-year out-of-sample evaluation across subsequent bull, bear, and recovery periods |

Validation and test windows are pre-warmed using trailing historical bars prior to each split start date so that every trading day in the target period is settled using historical normalization.

## 2. Benchmark Conventions & Comparison with the Original Paper

- **Passive baseline convention (`BAH` & `CRP`)**: Following Table 3 of the original paper (`2020-01-13` to `2020-12-31`), `BAH` and `CRP` initialize equal weights across the portfolio's 4-asset universe `[Cash, Stock 1, Stock 2, Stock 3]`. Under 25 bps transaction costs on split-adjusted daily bars (`configs/paper_massive.yaml`), `BAH` and `CRP` yield `+45.75% / +45.99%` for Portfolio (a) and `+193.03% / +125.68%` for Portfolio (b), close to the passive benchmark values reported in Table 3 of the original paper (`+44.7% / +45.9%` and `+175.4% / +120.6%`). Running `configs/default.yaml` uses public `yfinance` bars (which include dividend adjustments) and produces similar relative rankings.
- **Risk & turnover controls**: This implementation applies concentration regularization (`max_concentration_hhi`), simplex geometric anchoring, an $L_1$ rebalance deadband (`rebalance_threshold = 0.035`), trailing-window EAM signal deviations (`pos_target - window_mean`), a separate 2015 EAM validation split, and 3-seed deterministic ensembling to moderate single-stock concentration, drawdowns, and annual turnover (around `5.5×–6.5×` under 25 bps commissions) across multi-year regimes.
- **Market & sentiment data**: The market price and news sentiment datasets used in the original paper are commercial subscription data and are not included in this repository. Default configurations use daily OHLCV bars without synthetic sentiment substitutes. When local news sentiment and buzz series are supplied (`Section 4`), the pipeline automatically enables the 10-channel gated multimodal EAM while keeping SAM's 7-channel input interface unchanged.

## 3. Multi-Window Out-of-Sample Results (`configs/paper_massive.yaml`)

Generated via `scripts/run_benchmark.py --config configs/paper_massive.yaml --workers 8`:

| Window | Portfolio | MSPM Net | No-EAM Net | EAM Lift | MSPM MDD | MSPM Sortino | Turnover | BAH | CRP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `2020_paper` (Jan 13–Dec 31) | `portfolio_a` | +65.06% | +51.99% | +13.07 pp | 30.71% | 2.05 | 6.5× | +45.75% | +45.99% |
| `2020_paper` (Jan 13–Dec 31) | `portfolio_b` | +222.03% | +135.27% | +86.76 pp | 42.93% | 3.65 | 5.8× | +193.03% | +125.68% |
| `2020_full` (Full Year) | `portfolio_a` | +73.56% | +59.97% | +13.59 pp | 30.72% | 2.19 | 6.4× | +52.61% | +52.36% |
| `2020_full` (Full Year) | `portfolio_b` | +276.03% | +181.94% | +94.09 pp | 43.26% | 4.00 | 6.1× | +223.45% | +139.52% |
| `2021_2023` (3 Years) | `portfolio_a` | +82.27% | +56.81% | +25.45 pp | 40.60% | 1.18 | 6.1× | +41.04% | +47.72% |
| `2021_2023` (3 Years) | `portfolio_b` | +91.37% | +81.38% | +9.99 pp | 57.65% | 1.12 | 5.6× | +85.75% | +78.51% |
| `2024_2025` (2 Years) | `portfolio_a` | +58.18% | +53.02% | +5.16 pp | 31.92% | 1.45 | 5.6× | +52.35% | +54.30% |
| `2024_2025` (2 Years) | `portfolio_b` | +106.28% | +111.42% | -5.14 pp | 38.26% | 1.79 | 6.1× | +120.00% | +116.47% |
| `2026_ytd` (Jan–Oct) | `portfolio_a` | +37.02% | +39.07% | -2.05 pp | 15.20% | 2.17 | 7.6× | +37.71% | +33.36% |
| `2026_ytd` (Jan–Oct) | `portfolio_b` | -10.77% | -2.35% | -8.42 pp | 24.12% | -0.41 | 6.2× | -3.17% | -1.26% |
| `2020_2026` (6.8 Years Continuous) | `portfolio_a` | +591.57% | +439.18% | +152.39 pp | 40.60% | 1.55 | 5.7× | +421.03% | +365.71% |
| `2020_2026` (6.8 Years Continuous) | `portfolio_b` | +1,333.32% | +1,045.91% | +287.41 pp | 57.65% | 1.75 | 5.5× | +1,255.02% | +819.06% |

## 4. Supplying Local Market & News Sentiment Data

To evaluate local daily market and news sentiment data aligned to market close cutoffs without lookahead:

1. Format each ticker's daily `pandas.DataFrame` indexed by `DatetimeIndex` (`Date`) with columns `Open`, `High`, `Low`, `Close`, `Adj Close`, `Volume`, `Sentiment` (scale `[-5, 5]`), and `NewsBuzz` (scale `[0, 10]` or nonnegative article counts; fill pre-coverage periods with `0.0`).
2. Save parquet files under git-ignored `data/raw/local/daily_v2/<TICKER>_<START>_<END>.parquet` (or any custom `data.cache_dir` with `data.provider: "local"`).
3. Run the standard pipeline (`train_eam.py` → `generate_signals.py` → `train_sam.py` → `backtest.py`, or `run_benchmark.py`). `mspm` automatically detects `Sentiment` and `NewsBuzz` and expands EAM to 10 channels with causal rolling normalization and gated multimodal adaptation, emitting the same standardized 3-channel signal stream to SAM.
