"""Double-DQN EAM trainer, foundational transfer, and stateful signal generator."""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from mspm.data.features import build_eam_features
from mspm.eam.environment import (
    BUY,
    CLOSE,
    SKIP,
    encode_eam_observation,
    legal_action_mask,
    step_eam_transition,
)
from mspm.eam.network import EAMDuelingResNet, verify_eam_batch_invariance
from mspm.utils.accounting import rebalance_and_step
from mspm.utils.device import resolve_device, set_seed
from mspm.utils.io import atomic_save
from mspm.utils.metrics import max_drawdown, sortino_ratio


class _VectorReplayBuffer:
    def __init__(self, capacity: int, in_channels: int, window: int):
        self.capacity = capacity
        self.obs = np.zeros((capacity, in_channels, window), dtype=np.float32)
        self.act = np.zeros(capacity, dtype=np.int64)
        self.rew = np.zeros(capacity, dtype=np.float32)
        self.next_obs = np.zeros((capacity, in_channels, window), dtype=np.float32)
        self.next_legal = np.zeros((capacity, 3), dtype=bool)
        self.ptr = 0
        self.size = 0

    def add(self, obs: np.ndarray, act: int, rew: float, next_obs: np.ndarray, next_legal: np.ndarray):
        i = self.ptr
        self.obs[i] = obs
        self.act[i] = act
        self.rew[i] = rew
        self.next_obs[i] = next_obs
        self.next_legal[i] = next_legal
        self.ptr = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self,
        rng: np.random.Generator,
        batch_size: int,
        device: torch.device | None = None,
    ) -> dict[str, torch.Tensor]:
        idx = rng.integers(0, self.size, size=batch_size)
        batch = {
            "obs": torch.from_numpy(self.obs[idx]),
            "act": torch.from_numpy(self.act[idx]),
            "rew": torch.from_numpy(self.rew[idx]),
            "next_obs": torch.from_numpy(self.next_obs[idx]),
            "next_legal": torch.from_numpy(self.next_legal[idx]),
        }
        if device is not None and device.type != "cpu":
            return {k: v.to(device) for k, v in batch.items()}
        return batch


class EAMAgent:
    """Single-asset Evolving Agent Module (Double-DQN with Dueling 1D ResNet)."""

    kind = "eam"
    SKIP, BUY, CLOSE = SKIP, BUY, CLOSE

    def __init__(
        self,
        in_channels: int = 8,
        window: int = 20,
        width: int = 32,
        num_blocks: int = 3,
        learning_rate: float = 2e-4,
        gamma: float = 0.98,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay_steps: int = 18_000,
        warmup_steps: int = 1_500,
        update_every: int = 4,
        replay_buffer_size: int = 30_000,
        batch_size: int = 64,
        target_update_freq: int = 500,
        commission: float = 0.0025,
        downside_penalty: float = 8.0,
        vol_lookback: int = 60,
        trend_lookback: int = 50,
        seed: int = 42,
        device: str | torch.device = "cpu",
    ):
        self.device = resolve_device(device)
        self.spec = {
            "in_channels": int(in_channels),
            "window": int(window),
            "width": int(width),
            "num_blocks": int(num_blocks),
            "learning_rate": float(learning_rate),
            "gamma": float(gamma),
            "epsilon_start": float(epsilon_start),
            "epsilon_end": float(epsilon_end),
            "epsilon_decay_steps": int(epsilon_decay_steps),
            "warmup_steps": int(warmup_steps),
            "update_every": int(update_every),
            "replay_buffer_size": int(replay_buffer_size),
            "batch_size": int(batch_size),
            "target_update_freq": int(target_update_freq),
            "commission": float(commission),
            "downside_penalty": float(downside_penalty),
            "vol_lookback": int(vol_lookback),
            "trend_lookback": int(trend_lookback),
            "seed": int(seed),
        }
        set_seed(seed)
        self.online_net = EAMDuelingResNet(in_channels=in_channels, window=window, width=width, num_blocks=num_blocks)
        self.target_net = EAMDuelingResNet(in_channels=in_channels, window=window, width=width, num_blocks=num_blocks)
        self.target_net.load_state_dict(self.online_net.state_dict())
        verify_eam_batch_invariance(self.online_net, seed=seed)
        if self.device.type != "cpu":
            self.online_net.to(self.device)
            self.target_net.to(self.device)
        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=learning_rate)
        self.total_steps = 0
        self.gradient_updates = 0
        self.metadata: dict = {}

    def load_foundation_from(self, other: "EAMAgent") -> None:
        if (self.spec["window"], self.spec["width"], self.spec["num_blocks"]) != (
            other.spec["window"], other.spec["width"], other.spec["num_blocks"]
        ) or {self.spec["in_channels"], other.spec["in_channels"]} - {8, 10}:
            raise ValueError("Incompatible foundational EAM architecture")
        src_sd = other.online_net.state_dict()
        dst_sd = self.online_net.state_dict()
        for k, v in src_sd.items():
            if k in dst_sd and dst_sd[k].shape == v.shape:
                dst_sd[k] = v.to(dst_sd[k].device).clone()
        self.online_net.load_state_dict(dst_sd)
        self.target_net.load_state_dict(deepcopy(dst_sd))

    def select_action(self, obs: np.ndarray, have_position: bool) -> tuple[int, np.ndarray]:
        mask = legal_action_mask(have_position)
        self.online_net.eval()
        with torch.no_grad():
            obs_t = torch.from_numpy(obs[None])
            if self.device.type != "cpu":
                obs_t = obs_t.to(self.device)
            q = self.online_net(obs_t)[0].cpu().numpy()
        if not np.isfinite(q).all():
            raise FloatingPointError("Non-finite EAM Q-values")
        masked = np.where(mask, q, -1e9)
        return int(masked.argmax()), q

    def evaluate_period(self, prepared: dict, start_date: str, end_date: str) -> dict:
        dates = prepared["dates"]
        close = prepared["close"]
        mw = prepared["market_windows"]
        d0 = np.datetime64(start_date, "D")
        d1 = np.datetime64(end_date, "D")
        settle_idx = np.flatnonzero((dates >= d0) & (dates <= d1))
        if len(settle_idx) == 0:
            raise ValueError(f"No EAM dates in {start_date}..{end_date}")
        first_dec = max(int(prepared["first_valid_index"]), int(settle_idx[0]) - 1)
        last_settle = int(settle_idx[-1])
        if last_settle <= first_dec:
            raise ValueError(f"Insufficient EAM evaluation intervals in {start_date}..{end_date}")

        idx = np.arange(first_dec, last_settle + 1)
        have_pos = False
        peak_px = 0.0
        equity = np.ones(len(idx), dtype=np.float64)
        bah_eq = np.ones(len(idx), dtype=np.float64)
        opens = 0
        closes = 0
        exposure_days = 0
        rows = []

        for k in range(len(idx) - 1):
            t = int(idx[k])
            u = int(idx[k + 1])
            if have_pos:
                peak_px = max(peak_px, close[t])
            obs = encode_eam_observation(mw[t], have_pos, close[t], peak_px)
            act, q_vals = self.select_action(obs, have_pos)
            res = step_eam_transition(
                have_pos,
                peak_px,
                act,
                close[t],
                close[u],
                self.spec["commission"],
                self.spec["downside_penalty"],
            )
            if res["buy_exec"] > 0.5:
                opens += 1
            if res["close_exec"] > 0.5:
                closes += 1
            if res["pos_target"] > 0.5:
                exposure_days += 1
            equity[k + 1] = equity[k] * res["net_growth"]

            bah_step = rebalance_and_step(
                np.array([1.0 if k == 0 else 0.0, 0.0 if k == 0 else 1.0], dtype=np.float64),
                np.array([0.0, 1.0], dtype=np.float64),
                np.array([1.0, close[u] / close[t]], dtype=np.float64),
                self.spec["commission"],
            )
            bah_eq[k + 1] = bah_eq[k] * bah_step.net_growth

            rows.append({
                "Date": pd.Timestamp(dates[t]),
                "settlement_date": str(dates[u]),
                "action": act,
                "pos_target": res["pos_target"],
                "buy_exec": res["buy_exec"],
                "close_exec": res["close_exec"],
                "q_skip": float(q_vals[0]),
                "q_buy": float(q_vals[1]),
                "q_close": float(q_vals[2]),
                "net_growth": res["net_growth"],
            })
            have_pos = res["next_have_position"]
            peak_px = res["next_peak_price"]

        n_intervals = len(idx) - 1
        mdd = max_drawdown(equity)
        ann_log = math.log(max(equity[-1], 1e-12)) * (252.0 / n_intervals)
        exposure = exposure_days / n_intervals
        raw_score = ann_log - 0.5 * mdd
        score = raw_score if (1 <= opens <= 14 and exposure >= 0.35) else (raw_score - 0.30)
        return {
            "intervals": n_intervals,
            "first_decision": str(dates[idx[0]]),
            "last_settlement": str(dates[idx[-1]]),
            "net_return": float(equity[-1] - 1.0),
            "bah_net_return": float(bah_eq[-1] - 1.0),
            "max_drawdown": mdd,
            "sortino": sortino_ratio(equity),
            "opens": opens,
            "closes": closes,
            "exposure": exposure,
            "score": float(score),
            "rows": rows,
        }

    def fit(
        self,
        frame: pd.DataFrame,
        train_end: str,
        val_start: str,
        val_end: str,
        total_steps: int = 25_000,
        episode_length: int = 252,
        val_interval_steps: int = 2_500,
    ) -> dict:
        prepared = build_eam_features(
            frame,
            window=self.spec["window"],
            vol_lookback=self.spec["vol_lookback"],
            trend_lookback=self.spec["trend_lookback"],
        )
        expected_ch = prepared["market_windows"].shape[1] + 2
        if expected_ch != self.spec["in_channels"]:
            raise ValueError(f"Feature channel count {expected_ch} != EAM in_channels {self.spec['in_channels']}")
        return self._fit_core(prepared, train_end, val_start, val_end, total_steps, episode_length, val_interval_steps)

    def _fit_core(
        self,
        prepared: dict,
        train_end: str,
        val_start: str,
        val_end: str,
        total_steps: int = 25_000,
        episode_length: int = 252,
        val_interval_steps: int = 2_500,
    ) -> dict:
        dates = prepared["dates"]
        close = prepared["close"]
        mw = prepared["market_windows"]
        first_valid = int(prepared["first_valid_index"])
        train_idx = np.flatnonzero(dates <= np.datetime64(train_end, "D"))
        if len(train_idx) == 0:
            raise ValueError(f"No EAM training bars on or before {train_end}")
        last_train = int(train_idx[-1])
        sub_len = min(int(episode_length), last_train - first_valid)
        if sub_len < 16:
            raise ValueError("Insufficient training bars after warmup for EAM")

        set_seed(self.spec["seed"])
        rng = np.random.default_rng(self.spec["seed"])
        replay = _VectorReplayBuffer(self.spec["replay_buffer_size"], self.spec["in_channels"], self.spec["window"])
        warmup = min(self.spec["warmup_steps"], max(32, total_steps // 4))
        val_every = min(int(val_interval_steps), total_steps)
        first_sent = None
        if prepared["has_sentiment"]:
            active_idx = np.flatnonzero(
                (dates <= np.datetime64(train_end, "D"))
                & ((np.abs(mw[:, 6, -1]) + np.abs(mw[:, 7, -1])) > 1e-6)
            )
            if len(active_idx) >= 64:
                first_sent = max(first_valid, int(active_idx[0]))

        def reset_sub():
            if first_sent is not None and last_train - first_sent >= 64 and rng.random() < 0.5:
                min_tail = min(126, last_train - first_sent)
                s = int(rng.integers(first_sent, last_train - min_tail + 1))
                return s, min(last_train, s + sub_len), False, 0.0
            s = int(rng.integers(first_valid, last_train - sub_len + 1))
            return s, s + sub_len, False, 0.0

        t_cur, t_end, have_pos, peak_px = reset_sub()
        obs = encode_eam_observation(mw[t_cur], have_pos, close[t_cur], peak_px)
        best = None
        history = []
        losses = []

        for step in range(1, total_steps + 1):
            frac = min(1.0, step / max(1, self.spec["epsilon_decay_steps"]))
            eps = self.spec["epsilon_start"] + frac * (self.spec["epsilon_end"] - self.spec["epsilon_start"])
            mask = legal_action_mask(have_pos)
            if step <= warmup or rng.random() < eps:
                legal_idxs = np.flatnonzero(mask)
                act = int(legal_idxs[rng.integers(0, len(legal_idxs))])
            else:
                act, _ = self.select_action(obs, have_pos)

            res = step_eam_transition(
                have_pos,
                peak_px,
                act,
                close[t_cur],
                close[t_cur + 1],
                self.spec["commission"],
                self.spec["downside_penalty"],
            )
            t_next = t_cur + 1
            next_pos = res["next_have_position"]
            next_peak = res["next_peak_price"]
            next_obs = encode_eam_observation(mw[t_next], next_pos, close[t_next], next_peak)
            replay.add(obs, act, res["reward"], next_obs, legal_action_mask(next_pos))
            self.total_steps += 1

            if t_next >= t_end:
                t_cur, t_end, have_pos, peak_px = reset_sub()
                obs = encode_eam_observation(mw[t_cur], have_pos, close[t_cur], peak_px)
            else:
                t_cur, have_pos, peak_px, obs = t_next, next_pos, next_peak, next_obs

            if step > warmup and replay.size >= self.spec["batch_size"] and step % self.spec["update_every"] == 0:
                self.online_net.train()
                batch = replay.sample(rng, self.spec["batch_size"], device=self.device)
                q_pred = self.online_net(batch["obs"]).gather(1, batch["act"][:, None]).squeeze(1)
                with torch.no_grad():
                    next_best = (
                        self.online_net(batch["next_obs"])
                        .masked_fill(~batch["next_legal"], -1e9)
                        .argmax(dim=1, keepdim=True)
                    )
                    q_tgt = batch["rew"] + self.spec["gamma"] * (
                        self.target_net(batch["next_obs"]).gather(1, next_best).squeeze(1)
                    )
                loss = F.smooth_l1_loss(q_pred, q_tgt)
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.online_net.parameters(), 1.0)
                self.optimizer.step()
                self.gradient_updates += 1
                losses.append(float(loss.item()))

            if step % self.spec["target_update_freq"] == 0:
                self.target_net.load_state_dict(self.online_net.state_dict())

            if step % val_every == 0 or step == total_steps:
                val_res = self.evaluate_period(prepared, val_start, val_end)
                summary = {k: v for k, v in val_res.items() if k != "rows"}
                summary["step"] = step
                summary["updates"] = self.gradient_updates
                history.append(summary)
                if best is None or summary["score"] > best[0]:
                    best = (summary["score"], deepcopy(self.online_net.state_dict()), summary)

        self.online_net.load_state_dict(best[1])
        self.target_net.load_state_dict(best[1])
        self.online_net.eval()
        probe_net = deepcopy(self.online_net).cpu() if self.device.type != "cpu" else self.online_net
        verify_eam_batch_invariance(probe_net, seed=self.spec["seed"] + 100)
        return {
            "selected": best[2],
            "history": history,
            "mean_loss": float(np.mean(losses)) if losses else 0.0,
            "gradient_updates": self.gradient_updates,
        }

    def generate_signals(self, frame: pd.DataFrame, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        prepared = build_eam_features(
            frame,
            window=self.spec["window"],
            vol_lookback=self.spec["vol_lookback"],
            trend_lookback=self.spec["trend_lookback"],
        )
        dates = prepared["dates"]
        first_valid = int(prepared["first_valid_index"])
        s_date = start_date or str(dates[first_valid + 1])
        e_date = end_date or str(dates[-1])
        res = self.evaluate_period(prepared, s_date, e_date)
        return pd.DataFrame(res["rows"]).set_index("Date")

    def save(self, path: str | Path, metadata: dict | None = None) -> Path:
        meta = dict(self.metadata, **(metadata or {}))
        sd = (
            {k: v.cpu() for k, v in self.online_net.state_dict().items()}
            if self.device.type != "cpu"
            else self.online_net.state_dict()
        )
        payload = {
            "format": "mspm.eam.v1",
            "spec": self.spec,
            "weights": sd,
            "total_steps": self.total_steps,
            "gradient_updates": self.gradient_updates,
            "metadata": meta,
        }
        return atomic_save(payload, path)

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str | torch.device = "cpu") -> "EAMAgent":
        raw = torch.load(path, map_location="cpu", weights_only=True)
        if raw.get("format") != "mspm.eam.v1":
            raise ValueError(f"Unsupported EAM checkpoint format in {path}")
        agent = cls(**raw["spec"], device=device)
        agent.online_net.load_state_dict(raw["weights"])
        agent.target_net.load_state_dict(raw["weights"])
        agent.online_net.eval()
        agent.total_steps = int(raw.get("total_steps", 0))
        agent.gradient_updates = int(raw.get("gradient_updates", 0))
        agent.metadata = dict(raw.get("metadata", {}))
        return agent
