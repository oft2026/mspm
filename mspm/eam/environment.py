"""Single-asset EAM Gymnasium environment with continuous multi-round episodes."""
from __future__ import annotations

import math
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from mspm.utils.accounting import rebalance_and_step

SKIP, BUY, CLOSE = 0, 1, 2


def legal_action_mask(have_position: bool) -> np.ndarray:
    """Legal EAM actions: [Skip, Buy, Close]. Cannot Buy when holding or Close when flat."""
    if have_position:
        return np.array([True, False, True], dtype=bool)
    return np.array([True, True, False], dtype=bool)


def encode_eam_observation(
    market_window: np.ndarray,
    have_position: bool,
    close_price: float,
    peak_price: float,
) -> np.ndarray:
    """Append [have_position, drawdown_from_peak] channels to a market window."""
    m_ch, win = market_window.shape
    obs = np.empty((m_ch + 2, win), dtype=np.float32)
    obs[:m_ch] = market_window
    if have_position and peak_price > 0:
        obs[m_ch] = 1.0
        dd = min(0.0, close_price / peak_price - 1.0)
        obs[m_ch + 1] = float(np.tanh(dd / 0.10))
    else:
        obs[m_ch] = 0.0
        obs[m_ch + 1] = 0.0
    return obs


def step_eam_transition(
    have_position: bool,
    peak_price: float,
    action: int,
    close_t: float,
    close_next: float,
    commission: float = 0.0025,
    downside_penalty: float = 8.0,
) -> dict:
    mask = legal_action_mask(have_position)
    if action not in (SKIP, BUY, CLOSE) or not mask[action]:
        raise ValueError(f"Illegal EAM action {action} for have_position={have_position}")

    next_pos = True if action == BUY else (False if action == CLOSE else have_position)
    if action == BUY:
        next_peak = max(close_t, close_next)
    elif action == CLOSE:
        next_peak = 0.0
    else:
        next_peak = max(peak_price, close_next) if next_pos else 0.0

    step = rebalance_and_step(
        np.array([1.0 - float(have_position), float(have_position)], dtype=np.float64),
        np.array([1.0 - float(next_pos), float(next_pos)], dtype=np.float64),
        np.array([1.0, close_next / close_t], dtype=np.float64),
        commission,
    )
    r_log = math.log(max(step.net_growth, 1e-12))
    downside = min(r_log, 0.0)
    reward = 100.0 * r_log - 100.0 * downside_penalty * (downside * downside)
    return {
        "next_have_position": next_pos,
        "next_peak_price": next_peak,
        "pos_target": 1.0 if next_pos else 0.0,
        "buy_exec": 1.0 if action == BUY else 0.0,
        "close_exec": 1.0 if action == CLOSE else 0.0,
        "net_growth": step.net_growth,
        "gross_return": step.gross_return,
        "transaction_cost": step.transaction_cost,
        "turnover": step.turnover,
        "reward": float(reward),
    }


class EAMTradingEnv(gym.Env):
    """Single-asset EAM environment with multi-round holdings and self-financing fees."""

    metadata = {"render_modes": []}
    SKIP, BUY, CLOSE = SKIP, BUY, CLOSE

    def __init__(
        self,
        market_windows: np.ndarray,
        close_prices: np.ndarray,
        first_valid_index: int = 0,
        commission: float = 0.0025,
        downside_penalty: float = 8.0,
        random_sub_episode: bool = False,
        episode_length: int = 252,
    ):
        super().__init__()
        self.market_windows = np.asarray(market_windows, dtype=np.float32)
        self.close_prices = np.asarray(close_prices, dtype=np.float64)
        if (self.market_windows.ndim != 3 or len(self.market_windows) < 2
                or self.close_prices.shape != (len(self.market_windows),)
                or not np.isfinite(self.market_windows).all()
                or not np.isfinite(self.close_prices).all()
                or (self.close_prices <= 0).any()):
            raise ValueError("EAMTradingEnv requires aligned, finite positive close prices and market windows")
        if not np.isfinite(commission) or not 0 <= commission < 1:
            raise ValueError("Commission must be in [0, 1)")

        self.first_valid_index = int(first_valid_index)
        self.last_index = len(self.close_prices) - 1
        if self.last_index <= self.first_valid_index:
            raise ValueError("Insufficient valid intervals after warmup")

        self.commission = float(commission)
        self.downside_penalty = float(downside_penalty)
        self.random_sub_episode = bool(random_sub_episode)
        self.episode_length = min(int(episode_length), self.last_index - self.first_valid_index)

        in_ch = self.market_windows.shape[1] + 2
        win = self.market_windows.shape[2]
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(in_ch, win), dtype=np.float32)
        self.action_space = spaces.Discrete(3)

        self.current_step = self.first_valid_index
        self.end_step = self.last_index
        self.have_position = False
        self.peak_price = 0.0
        self.portfolio_value = 1.0

    def action_mask(self) -> np.ndarray:
        return legal_action_mask(self.have_position)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if self.random_sub_episode and (self.last_index - self.first_valid_index) > self.episode_length:
            self.current_step = int(
                self.np_random.integers(self.first_valid_index, self.last_index - self.episode_length + 1)
            )
            self.end_step = self.current_step + self.episode_length
        else:
            self.current_step = self.first_valid_index
            self.end_step = self.last_index
        self.have_position = False
        self.peak_price = 0.0
        self.portfolio_value = 1.0
        obs = encode_eam_observation(
            self.market_windows[self.current_step],
            self.have_position,
            self.close_prices[self.current_step],
            self.peak_price,
        )
        return obs, {"action_mask": self.action_mask()}

    def step(self, action: int):
        if self.current_step >= self.end_step:
            raise RuntimeError("Episode finished; call reset() before stepping")
        mask = self.action_mask()
        effective = int(action) if mask[int(action)] else SKIP
        res = step_eam_transition(
            self.have_position,
            self.peak_price,
            effective,
            self.close_prices[self.current_step],
            self.close_prices[self.current_step + 1],
            self.commission,
            self.downside_penalty,
        )
        self.have_position = res["next_have_position"]
        self.peak_price = res["next_peak_price"]
        self.portfolio_value *= res["net_growth"]
        self.current_step += 1
        terminated = self.current_step >= self.end_step
        obs = encode_eam_observation(
            self.market_windows[self.current_step],
            self.have_position,
            self.close_prices[self.current_step],
            self.peak_price,
        )
        return obs, res["reward"], terminated, False, {
            "position_open": self.have_position,
            "effective_action": effective,
            "pos_target": res["pos_target"],
            "buy_exec": res["buy_exec"],
            "close_exec": res["close_exec"],
            "portfolio_value": self.portfolio_value,
            "transaction_cost": res["transaction_cost"],
            "net_growth": res["net_growth"],
            "action_mask": self.action_mask(),
        }
