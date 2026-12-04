from datetime import date
from dataclasses import dataclass, field
from omegaconf import OmegaConf


@dataclass
class DataConfig:
    provider: str = "yfinance"
    api_key_env: str = "MASSIVE_API_KEY"
    cache_dir: str = "data/raw"
    vol_lookback: int = 60
    trend_lookback: int = 50
    eam_train_start: str = "2009-01-01"
    eam_train_end: str = "2014-12-31"
    eam_val_start: str = "2015-01-01"
    eam_val_end: str = "2015-12-31"
    sam_train_start: str = "2016-01-01"
    sam_train_end: str = "2018-12-31"
    sam_val_start: str = "2019-01-01"
    sam_val_end: str = "2019-12-31"
    backtest_start: str = "2020-01-01"
    backtest_end: str = "2020-12-31"


@dataclass
class EAMConfig:
    window: int = 20
    width: int = 32
    num_blocks: int = 3
    num_actions: int = 3
    learning_rate: float = 2e-4
    gamma: float = 0.98
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 18000
    transfer_epsilon_start: float | None = None
    transfer_epsilon_decay_steps: int | None = None
    transfer_warmup_steps: int | None = None
    warmup_steps: int = 1500
    total_steps: int = 25000
    transfer_steps: int = 20000
    update_every: int = 4
    replay_buffer_size: int = 30000
    batch_size: int = 64
    target_update_freq: int = 500
    val_interval_steps: int = 2500
    episode_length: int = 252
    commission: float = 0.0025
    downside_penalty: float = 8.0
    foundational_ticker: str = "AAPL"


@dataclass
class SAMConfig:
    default_window: int = 50
    episodes: int = 200
    sub_episode_length: int = 252
    full_sweep_every: int = 5
    ppo_epochs: int = 6
    mini_batch_size: int = 64
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    entropy_coeff: float = 0.0002
    value_loss_coeff: float = 0.5
    max_grad_norm: float = 0.5
    log_std_init: float = -1.6
    log_std_min: float = -3.0
    log_std_max: float = -1.0
    val_interval: int = 10
    commission: float = 0.0025
    risk_window: int = 20
    risk_downside_coeff: float = 0.35
    use_anchor: bool = True
    anchor_max: float = 0.976
    rebalance_threshold: float = 0.035
    signal_innov_scale: float = 1.65
    logit_cap: float | None = None
    separate_cash_gate: bool | None = None
    max_concentration_hhi: float | None = None
    max_annual_turnover: float | None = None
    ensemble_seeds: list[int] = field(default_factory=lambda: [42, 43, 44])


@dataclass
class PortfolioConfig:
    tickers: list[str] = field(default_factory=list)
    window: int | None = None


@dataclass
class MSPMConfig:
    device: str = "cpu"
    artifact_dir: str = "artifacts"
    data: DataConfig = field(default_factory=DataConfig)
    eam: EAMConfig = field(default_factory=EAMConfig)
    sam: SAMConfig = field(default_factory=SAMConfig)
    portfolios: dict[str, PortfolioConfig] = field(default_factory=dict)
    initial_capital: float = 10000.0
    seed: int = 42

    def portfolio_window(self, portfolio_name: str) -> int:
        port = self.portfolios[portfolio_name]
        return int(port.window or self.sam.default_window)


def load_config(path: str = "configs/default.yaml") -> MSPMConfig:
    schema = OmegaConf.structured(MSPMConfig)
    file_cfg = OmegaConf.load(path)
    merged = OmegaConf.merge(schema, file_cfg)
    OmegaConf.set_struct(merged, True)
    config = OmegaConf.to_object(merged)
    validate_config(config)
    return config


def validate_config(config: MSPMConfig):
    dev = str(config.device).strip().lower()
    if dev != "auto":
        base_dev = dev.split(":", 1)[0]
        if base_dev not in {"cpu", "cuda", "mps"}:
            raise ValueError("device must be cpu, cuda, mps, or auto")
    if config.eam.num_actions != 3 or config.eam.window < 5 or config.eam.target_update_freq < 1:
        raise ValueError("EAM requires 3 actions, window >= 5, and positive target sync frequency")
    if config.sam.mini_batch_size < 2 or config.sam.episodes < 1:
        raise ValueError("SAM requires mini_batch_size >= 2 and episodes >= 1")
    if not 0.0 <= config.sam.rebalance_threshold < 1.0:
        raise ValueError("sam.rebalance_threshold must be in [0, 1)")
    data = config.data
    if data.provider not in {"massive", "yfinance", "local"}:
        raise ValueError("data.provider must be massive, yfinance, or local")
    periods = []
    for name in ("eam_train", "eam_val", "sam_train", "sam_val", "backtest"):
        start = date.fromisoformat(getattr(data, name + "_start"))
        end = date.fromisoformat(getattr(data, name + "_end"))
        if start > end:
            raise ValueError(f"{name}: start follows end")
        periods.append((start, end))
    eam_tr, eam_va, sam_tr, sam_va, test = periods
    if not (eam_tr[1] < eam_va[0] and eam_va[1] < sam_tr[0] and sam_tr[1] < sam_va[0] and sam_va[1] < test[0]):
        raise ValueError("EAM train, EAM val, SAM train, SAM val, and backtest periods must be ordered and disjoint")
    if not config.portfolios or any(not p.tickers or len(set(p.tickers)) != len(p.tickers)
                                   for p in config.portfolios.values()):
        raise ValueError("Portfolios require unique, nonempty ticker lists")
    for name in config.portfolios:
        if config.portfolio_window(name) < 16:
            raise ValueError(f"Portfolio {name} window must be >= 16 for EIIE temporal kernels (3, 12)")
