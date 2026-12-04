# MSPM System Architecture & Numerical Design

This document describes the modular architecture, feature contracts, and reinforcement learning formulations in this unofficial PyTorch implementation of:

> Zhenhan Huang and Fumihide Tanaka. **MSPM: A modularized and scalable multi-agent reinforcement learning-based system for financial portfolio management.** *PLOS ONE*, 17(2): e0263689, 2022. ([DOI: 10.1371/journal.pone.0263689](https://doi.org/10.1371/journal.pone.0263689))

## 1. Two-Tier Modularized Architecture

Single-agent reinforcement learning portfolio models typically bind their input dimensions to a fixed set of assets. Adding, removing, or replacing an asset requires retraining the entire portfolio agent. MSPM decouples asset-level feature extraction from portfolio-level capital allocation through two modules:

```mermaid
flowchart LR
    subgraph Market["Daily Market & Optional News Data"]
        A1["Asset 1 OHLCV (+ Sentiment)"]
        A2["Asset m OHLCV (+ Sentiment)"]
    end
    subgraph EAM_Tier["Tier 1: Evolving Agent Modules (EAM)"]
        F["Foundational AAPL EAM<br/>(1D ResNet Dueling Double-DQN)"]
        E1["Asset 1 EAM"]
        E2["Asset m EAM"]
        F -. "Transfer Init" .-> E1
        F -. "Transfer Init" .-> E2
    end
    subgraph Signals["Causal Signal-Comprised Tensors"]
        S1["Stateful Signals<br/>(pos_target, buy_exec, close_exec)"]
        P["3D Profound State Panel<br/>(Features × Assets+Cash × Window)"]
    end
    subgraph SAM_Tier["Tier 2: Strategic Agent Module (SAM)"]
        SAM["EIIE GroupNorm Actor-Critic<br/>+ Simplex Geometric Anchor (PPO)"]
        ENS["Multi-Seed Logit-Pooled Allocation"]
    end
    A1 --> E1 --> S1
    A2 --> E2 --> S1
    S1 --> P --> SAM --> ENS
```

1. **Evolving Agent Module (EAM)**: Dedicated per-asset agent trained via Dueling Double-DQN on a 1D Residual Convolutional network (`EAMDuelingResNet`). A foundational EAM is first trained on `AAPL` (`2009–2014`, validated on `2015`) and transferred to initialize downstream stock EAMs, reducing per-asset training cost while reusing price-volume and sentiment representations.
2. **Strategic Agent Module (SAM)**: Portfolio-level allocator trained via GAE-PPO (`2016–2018`, validated on `2019`) on an Ensemble of Identical Independent Evaluators (`EIIEActorCritic`) consuming 3D signal-comprised state tensors and current drifted portfolio weights. Because heterogeneous news features are condensed inside each asset's EAM into standardized signal channels, SAM's 7-channel input interface stays unchanged whether underlying EAMs operate on OHLCV alone or OHLCV plus news sentiment.
3. **Content-Addressed Artifact Registry**: Market snapshots, EAM checkpoints, generated signals, SAM datasets, SAM ensembles, and backtest ledgers are stored immutably in `ArtifactStore` (`SQLite` + `SHA-256` manifests), supporting dependency tracking and impact analysis (`scripts/registry.py impact --eam <TICKER>`) when individual asset modules are updated.

## 2. Feature Engineering

Feature transformations in `mspm/data/features.py` are causal at decision close $t$ (settling over $t \to t+1$) and use pre-period historical warmup so that validation and test windows cover every trading session:

- **Close-Anchored Price Windows**: Within each rolling window $[t - L + 1, \dots, t]$, `Close`, `Open`, `High`, and `Low` are normalized relative to the current decision close $p_{i,t}^c$ ($x / p_{i,t}^c - 1$), providing scale-invariant price inputs across multi-year horizons.
- **Volume & Trend Regimes**: Trading volume is transformed via a trailing 60-day rolling z-score of $\ln(1 + V)$ using sessions $\le t$. EAM also receives a 50-day moving-average regime score $\tanh((p_t^c / \text{SMA}_{50,t} - 1) / 0.15)$.
- **Optional News Sentiment & Buzz Channels**: When `Sentiment` (scale $[-5, 5]$) and `NewsBuzz` (scale $[0, 10]$ or nonnegative counts) columns are present in market DataFrames, `causal_sentiment_channels` constructs two bounded $[-1, 1]$ series: (i) a 5-day causal EMA of scaled polarity blended with its deviation from the trailing 60-day active sentiment mean, and (ii) a trailing 60-day rolling z-score of $\ln(1 + \text{NewsBuzz})$ squashed via $\tanh(z / 2)$. Pre-coverage windows with all-zero sentiment output exact zeros.

## 3. EAM Formulation (Tier 1)

- **State & Legal Action Masking**: At day $t$, EAM observes the market window together with its live position indicator $h_t \in \{0, 1\}$ and trailing drawdown from the holding's peak close $\tanh(\min(0, p_t^c / p_{\text{peak},t} - 1) / 0.10)$. Tracking drawdown from the holding's peak close allows EAM to hold multi-month trends while exiting on trend reversals. Invalid actions (`Buy` while holding, `Close` while flat) are masked to $-\infty$ during action selection and Double-DQN target calculation.
- **Residual Dueling Network & Gated Multimodal Adapter**: `EAMDuelingResNet` processes the 8 price-volume-state channels through `LayerNorm` and `SiLU` residual blocks with skip connections of `[trend_t, have_position_t, peak_drawdown_t]` into the Dueling Value and Advantage streams. When 10-channel sentiment inputs are enabled, a 1D convolutional adapter processes `[sentiment, buzz, trend, have_position, peak_drawdown]` and adds a gated, zero-mean advantage residual on windows where news features are active, keeping the core OHLCV `LayerNorm` statistics unchanged on pre-coverage periods. During multimodal EAM training, sub-episodes balance full price history with active sentiment windows, and transfer EAMs use a `0.70` initial exploration rate over `14,000` decay steps by default.
- **Same-Day Stateful Signal Output**: EAM decisions at close $t$ emit three `[0, 1]` channels aligned to SAM's decision slice at close $t$: target holding state `pos_target`, entry pulse `buy_exec`, and exit pulse `close_exec`. Including `pos_target` preserves ongoing long exposure across multi-week holding periods in a `[0, 1]` representation.

## 4. SAM Formulation & Self-Financing Accounting (Tier 2)

- **Self-Financing Commission & Rebalance Deadband**: Portfolio weights $w_t \in \Delta^m$ cover cash (index `0`) plus $m$ equities. When $t \ge 1$ and the $L_1$ stock-weight deviation $\sum_{i=1}^m |w_{i,t}^{\text{prop}} - w_{i,t}^{\text{drift}}|$ falls below `rebalance_threshold`, the portfolio holds $w_t^{\text{drift}}$ without trading; otherwise it solves the self-financing retention factor $\mu_t = 1 - \beta \sum_{i=1}^m |\mu_t w_{i,t} - w_{i,t}^{\text{drift}}|$ (25 bps one-way on stock trades; cash carries zero commission).
- **GroupNorm EIIE, Signal Gating & Simplex Geometric Anchor**: `EIIEActorCritic` applies shared per-asset temporal convolutions `(1, 3) → (1, 12) → (1, L - 14)` with `GroupNorm(1, C)`, concatenating `w_drifted` and current-day EAM signals into the `1×1` scoring head with configurable logit bounds (`logit_cap`), decoupled cash/stock signal gates (`separate_cash_gate`), and trailing-window EAM signal deviations ($p_{i,t} - \bar{p}_{i,t-L+1:t}$) capturing regime shifts relative to each asset's recent holding rate. For $t \ge 1$, target logits are combined with $\ln(w_t^{\text{drift}})$ via convex log-space interpolation:

  $$\ell_t = \alpha \ln(\max(w_t^{\text{drift}}, 10^{-3})) + (1 - \alpha)\,\ell_\theta^{\text{target}}(s_t, w_t^{\text{drift}})$$

  This geometric pooling on the simplex preserves the stationary target allocation $\text{softmax}(\ell_\theta^{\text{target}})$ while moderating daily turnover under transaction costs.
- **GAE-PPO & Multi-Seed Ensemble**: Exploration standard deviations are bounded (`log_std` $\in [-3.0, -1.0]$), validation selection regulates concentration (`max_concentration_hhi`) and turnover (`max_annual_turnover`), evaluation uses the deterministic policy mean, and `SAMEnsemble` averages logits across seeds (`[42, 43, 44]`) to reduce single-run variance.
