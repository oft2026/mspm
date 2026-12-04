# MSPM: Modularized and Scalable Multi-Agent Reinforcement Learning for Financial Portfolio Management

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An **unofficial** PyTorch implementation of the paper:

> Zhenhan Huang and Fumihide Tanaka. **MSPM: A modularized and scalable multi-agent reinforcement learning-based system for financial portfolio management.** *PLOS ONE*, 17(2): e0263689, 2022. [[Paper / DOI]](https://doi.org/10.1371/journal.pone.0263689)

![MSPM Multi-Window Out-of-Sample Benchmark](docs/assets/mspm_results.png)
*Out-of-sample benchmark on daily OHLCV data (without news sentiment) at 25 bps one-way stock commission.*

## Highlights

- **Modular Two-Tier Multi-Agent Design**: Decouples single-asset timing (**Evolving Agent Module, EAM**) from multi-asset capital allocation (**Strategic Agent Module, SAM**). New assets can be onboarded via foundational transfer learning (`AAPL` base EAM → target EAM) without retraining existing asset modules.
- **Causal Feature & Multimodal Sentiment Pipeline**: Close-anchored price normalization, trailing volume/trend features, optional causal news sentiment and buzz channels (`causal_sentiment_channels`), pre-warmed evaluation windows covering complete calendar periods, and a self-financing stock commission ledger (25 bps one-way on stock trades; zero commission on cash).
- **Two-Stage RL Modules**:
  - **EAM (`mspm/eam`)**: `LayerNorm` 1D Residual Dueling Double-DQN with continuous multi-round episodes, legal action masking, drawdown-from-peak state, transfer-tuned exploration schedules, and a gated multimodal sentiment adapter when news features are supplied.
  - **SAM (`mspm/sam`)**: `GroupNorm` EIIE temporal Conv2D Actor-Critic trained with GAE-PPO, bounded exploration variance, cash/stock gating on trailing-window EAM signal deviations, simplex geometric anchoring (`log(w_drifted)` pooling), an $L_1$ rebalance deadband (`rebalance_threshold`), deterministic evaluation, and multi-seed logit ensembling.
- **Immutable Artifact Registry (`mspm/artifacts`)**: Content-addressed `SQLite` + `SHA-256` store tracking lineage across market snapshots, EAM checkpoints, generated signals, SAM datasets, ensembles, and backtests, with impact analysis when individual EAMs are updated.

## Repository Structure

```text
mspm/
├── configs/
│   ├── default.yaml          # Default out-of-the-box config (public Yahoo Finance data)
│   └── paper_massive.yaml    # Split-adjusted daily OHLCV config (Massive API / local cache)
├── docs/
│   ├── ARCHITECTURE.md       # System design, feature contracts & RL formulation
│   ├── BENCHMARKS.md         # Split protocol, benchmark results & custom sentiment guide
│   └── assets/               # Multi-window benchmark figures
├── mspm/
│   ├── artifacts/            # Content-addressed SQLite + SHA-256 artifact registry
│   ├── data/                 # Market adapters (yfinance / Massive / local), causal features
│   ├── eam/                  # Tier 1: Dueling 1D ResNet Double-DQN & gated sentiment adapter
│   ├── sam/                  # Tier 2: GroupNorm EIIE GAE-PPO, simplex anchor & ensemble
│   ├── utils/                # Self-financing accounting, config schema & portfolio metrics
│   └── pipeline.py           # End-to-end training, signal composition & evaluation pipeline
├── scripts/
│   ├── train_eam.py          # Step 1: Train foundational AAPL & transfer EAMs
│   ├── generate_signals.py   # Step 2: Generate stateful signals & SAM panels
│   ├── train_sam.py          # Step 3: Train MSPM SAM ensemble (and optional No-EAM baseline)
│   ├── backtest.py           # Step 4: Out-of-sample backtest & allocation plots
│   ├── run_benchmark.py      # One-command 2020-2026 multi-window benchmark & ablation
│   └── registry.py           # Inspect artifact lineage & preview EAM replacement impact
└── tests/                    # Accounting, causality, EAM/SAM & offline CLI tests
```

## Installation

Requires **Python 3.11+**.

```bash
git clone https://github.com/oft2026/mspm.git
cd mspm
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -e .
```

## Quick Start

By default, `configs/default.yaml` uses public Yahoo Finance daily data (`yfinance`) and requires no API keys:

```bash
# Step 1: Train foundational AAPL EAM (2009-2014, val 2015) and transfer to portfolio stocks
.venv/bin/python scripts/train_eam.py --config configs/default.yaml --workers 4

# Step 2: Generate causal EAM signals and compose 3D signal-comprised SAM datasets
.venv/bin/python scripts/generate_signals.py --config configs/default.yaml

# Step 3: Train portfolio SAM ensembles (2016-2018, val 2019) + matched No-EAM baseline
.venv/bin/python scripts/train_sam.py --config configs/default.yaml --with-ablation --workers 4

# Step 4: Evaluate out-of-sample on 2020 against No-EAM, CRP, and BAH baselines
.venv/bin/python scripts/backtest.py --config configs/default.yaml
```

To run the multi-window benchmark across Portfolios **(a)** (`AAPL`, `AMD`, `GOOGL`) and **(b)** (`GOOGL`, `NVDA`, `TSLA`) in one command:

```bash
# Using public Yahoo Finance data (split + dividend adjusted):
.venv/bin/python scripts/run_benchmark.py --config configs/default.yaml --workers 8

# Or using split-adjusted Massive daily bars (matches the benchmark table below):
export MASSIVE_API_KEY="your_api_key_here"
.venv/bin/python scripts/run_benchmark.py --config configs/paper_massive.yaml --workers 8
```

## Benchmark Summary (OHLCV-Only, 2020–2026)

Evaluated out-of-sample on daily OHLCV data (without news sentiment) using pre-warmed windows, 3-seed deterministic ensembling (`seeds=[42, 43, 44]`), and 25 bps one-way stock transaction costs (`configs/paper_massive.yaml`):

| Out-of-Sample Window | Portfolio | MSPM (EAM + SAM) | SAM (No-EAM) | EAM Net Lift | Annual Turnover | Sortino | BAH¹ | CRP¹ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **2020 Paper Test (Jan 13–Dec 31)** | **(a)** AAPL/AMD/GOOGL | **+65.06%** | +51.99% | **+13.07 pp** | 6.5× | 2.05 | +45.75% | +45.99% |
| **2020 Paper Test (Jan 13–Dec 31)** | **(b)** GOOGL/NVDA/TSLA | **+222.03%** | +135.27% | **+86.76 pp** | 5.8× | 3.65 | +193.03% | +125.68% |
| **2020 Full Year** | **(a)** AAPL/AMD/GOOGL | **+73.56%** | +59.97% | **+13.59 pp** | 6.4× | 2.19 | +52.61% | +52.36% |
| **2020 Full Year** | **(b)** GOOGL/NVDA/TSLA | **+276.03%** | +181.94% | **+94.09 pp** | 6.1× | 4.00 | +223.45% | +139.52% |
| **2021–2023 (Bull + Bear)** | **(a)** AAPL/AMD/GOOGL | **+82.27%** | +56.81% | **+25.45 pp** | 6.1× | 1.18 | +41.04% | +47.72% |
| **2021–2023 (Bull + Bear)** | **(b)** GOOGL/NVDA/TSLA | **+91.37%** | +81.38% | **+9.99 pp** | 5.6× | 1.12 | +85.75% | +78.51% |
| **2024–2025 (2 Years)** | **(a)** AAPL/AMD/GOOGL | **+58.18%** | +53.02% | **+5.16 pp** | 5.6× | 1.45 | +52.35% | +54.30% |
| **2024–2025 (2 Years)** | **(b)** GOOGL/NVDA/TSLA | +106.28% | +111.42% | -5.14 pp | 6.1× | 1.79 | +120.00% | +116.47% |
| **2020–2026 Continuous (6.8 yrs)** | **(a)** AAPL/AMD/GOOGL | **+591.57%** | +439.18% | **+152.39 pp** | 5.7× | 1.55 | +421.03% | +365.71% |
| **2020–2026 Continuous (6.8 yrs)** | **(b)** GOOGL/NVDA/TSLA | **+1,333.32%** | +1,045.91% | **+287.41 pp** | 5.5× | 1.75 | +1,255.02% | +819.06% |

*¹ BAH and CRP initialize equal weights across the portfolio's 4-asset universe `[Cash, Stock 1, Stock 2, Stock 3]`, following the benchmark convention in Table 3 of the original paper.*

## Differences from the Original Paper

This is an independent implementation based on the methodology described in the original paper. Because of the differences below, exact return figures differ from those reported in the paper, while its core architectural findings (modular EAM–SAM decoupling, reusable foundational EAM transfer, and net outperformance over `No-EAM`, `BAH`, and `CRP`) hold even on daily OHLCV data alone across the 2020 benchmark and the full 2020–2026 horizon:

- **Market & sentiment data**: The market price and news sentiment datasets used in the original paper are commercial subscription data and are not included in this repository. Default configs use daily OHLCV bars (`yfinance` or `Massive`), while `provider: "local"` supports optional `Sentiment` and `NewsBuzz` columns via the 10-channel multimodal EAM (see [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)).
- **Risk & turnover controls**: This implementation adds portfolio concentration regularization (`max_concentration_hhi`), simplex geometric anchoring, an $L_1$ rebalance deadband (`rebalance_threshold`), 3-seed deterministic ensembling, and a separate 2015 EAM validation split (`2009–2014` train, `2015` val) to moderate single-stock concentration, drawdowns, and trading turnover (around `5.5×–6.5×` annually) across multi-year horizons.
- **Evaluation horizon**: Alongside the 2020 backtest period from the original paper, `scripts/run_benchmark.py` evaluates multi-year holdouts through October 2026.
- **Architecture & training details**: `LayerNorm` 1D residual Dueling Double-DQN blocks, `GroupNorm` EIIE convolutions, trailing-window EAM signal deviations (`pos_target - window_mean`), bounded exploration variance, and GAE-PPO schedules reflect design choices made in this implementation.

## Artifact Lineage & Testing

```bash
# Inspect registered models and preview downstream impact of updating a single EAM
.venv/bin/python scripts/registry.py list --active
.venv/bin/python scripts/registry.py impact --eam AMD

# Run the offline unit and end-to-end integration test suite
.venv/bin/python -m unittest discover -s tests -v
```

## Citation

```bibtex
@article{huang2022mspm,
  title   = {MSPM: A modularized and scalable multi-agent reinforcement learning-based system for financial portfolio management},
  author  = {Huang, Zhenhan and Tanaka, Fumihide},
  journal = {PLOS ONE},
  volume  = {17},
  number  = {2},
  pages   = {e0263689},
  year    = {2022},
  doi     = {10.1371/journal.pone.0263689}
}
```

## Disclaimer

> [!IMPORTANT]
> **For Academic Research and Educational Purposes Only (Not Financial Advice).**  
> This software and all accompanying benchmark results are provided for academic research and educational study. Nothing in this repository constitutes financial, investment, legal, or trading advice, nor a recommendation to buy or sell any security. Historical backtest performance, even with out-of-sample splits and transaction costs, does not guarantee future results. Quantitative trading carries substantial risk of loss; the contributors assume no liability for any financial losses or damages arising from the use of this code. This codebase was developed with AI-assisted engineering; please review and validate independently before any external use.

## License

This project is licensed under the [MIT License](LICENSE).
