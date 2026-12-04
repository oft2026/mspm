"""Multi-asset portfolio Gymnasium environment for SAM."""
from __future__ import annotations

import math
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from mspm.utils.accounting import normalized_weights, rebalance_and_step


class SAMPortfolioEnv(gym.Env):
    """Self-financing multi-asset portfolio environment with cash at index 0."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        profound_states: np.ndarray,
        price_relatives: np.ndarray,
        commission: float = 0.0025,
        risk_downside_coeff: float = 0.35,
        risk_window: int = 20,
        initial_value: float = 10_000.0,
        rebalance_threshold: float = 0.0,
    ):
        super().__init__()
        self.profound_states = np.asarray(profound_states, dtype=np.float32)
        self.price_relatives = np.asarray(price_relatives, dtype=np.float64)
        if (self.profound_states.ndim != 4 or len(self.profound_states) == 0
                or self.price_relatives.ndim != 2
                or len(self.profound_states) != len(self.price_relatives)
                or self.profound_states.shape[2] != self.price_relatives.shape[1]
                or not np.isfinite(self.profound_states).all()
                or not np.isfinite(self.price_relatives).all()
                or (self.price_relatives <= 0).any()
                or not np.allclose(self.price_relatives[:, 0], 1.0)):
            raise ValueError("SAMPortfolioEnv requires aligned finite states and positive relatives with cash=1")
        if not np.isfinite(commission) or not 0 <= commission < 1:
            raise ValueError("Commission must be in [0, 1)")
        if not np.isfinite(rebalance_threshold) or not 0 <= rebalance_threshold < 1:
            raise ValueError("rebalance_threshold must be in [0, 1)")
        if not np.isfinite(initial_value) or initial_value <= 0:
            raise ValueError("Initial value must be strictly positive")

        self.commission = float(commission)
        self.risk_downside_coeff = float(risk_downside_coeff)
        self.risk_window = max(2, int(risk_window))
        self.initial_value = float(initial_value)
        self.rebalance_threshold = float(rebalance_threshold)
        self.num_steps = len(self.profound_states)
        self.num_assets_cash = self.price_relatives.shape[1]

        f, m_star, n = self.profound_states.shape[1:]
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(f, m_star, n), dtype=np.float32)
        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(m_star,), dtype=np.float32)

        self.current_step = 0
        self.portfolio_value = self.initial_value
        self.gross_value = self.initial_value
        self.current_weights = np.zeros(m_star, dtype=np.float64)
        self.current_weights[0] = 1.0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.current_step = 0
        self.portfolio_value = self.initial_value
        self.gross_value = self.initial_value
        self.current_weights = np.zeros(self.num_assets_cash, dtype=np.float64)
        self.current_weights[0] = 1.0
        return self.profound_states[0].copy(), {
            "current_weights": self.current_weights.copy(),
            "has_invested": False,
        }

    def step(self, target_weights: np.ndarray):
        if self.current_step >= self.num_steps:
            raise RuntimeError("Episode finished; call reset() before stepping")
        w_target = normalized_weights(target_weights)
        if self.current_step > 0 and self.rebalance_threshold > 0.0:
            if float(np.abs(w_target[1:] - self.current_weights[1:]).sum()) < self.rebalance_threshold:
                w_target = self.current_weights.copy()
        rel = self.price_relatives[self.current_step]
        res = rebalance_and_step(self.current_weights, w_target, rel, self.commission)

        start_r = max(0, self.current_step - self.risk_window + 1)
        hist_rel = self.price_relatives[start_r : self.current_step + 1]
        hist_log = np.log(np.clip(hist_rel @ w_target, 1e-12, None))
        downside_var = float(np.mean(np.minimum(hist_log, 0.0) ** 2))
        reward = 100.0 * (math.log(max(res.net_growth, 1e-12)) - self.risk_downside_coeff * downside_var)

        fee_usd = self.portfolio_value * res.transaction_cost
        self.portfolio_value *= res.net_growth
        self.gross_value *= res.gross_return
        self.current_weights = res.weights_after
        self.current_step += 1
        terminated = self.current_step >= self.num_steps
        next_obs = (
            self.profound_states[self.current_step].copy()
            if not terminated
            else self.profound_states[-1].copy()
        )
        return next_obs, float(reward), terminated, False, {
            "portfolio_value": self.portfolio_value,
            "gross_value": self.gross_value,
            "net_growth": res.net_growth,
            "gross_return": res.gross_return,
            "turnover": res.turnover,
            "transaction_cost": res.transaction_cost,
            "fee_usd": fee_usd,
            "executed_weights": w_target,
            "current_weights": self.current_weights.copy(),
            "has_invested": True,
        }
