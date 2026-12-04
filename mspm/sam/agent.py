"""GAE-PPO SAM trainer, validation selector, and multi-seed simplex ensemble."""
from __future__ import annotations

from copy import deepcopy
import inspect
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mspm.data.dataset import PortfolioDataset
from mspm.sam.environment import SAMPortfolioEnv
from mspm.sam.network import EIIEActorCritic, verify_sam_batch_invariance
from mspm.utils.device import resolve_device, set_seed
from mspm.utils.io import atomic_save
from mspm.utils.metrics import compute_all_metrics, max_drawdown


def _compute_gae(rewards: np.ndarray, values: np.ndarray, last_val: float, gamma: float, lam: float):
    n = len(rewards)
    adv = np.zeros(n, dtype=np.float32)
    gae = 0.0
    for t in range(n - 1, -1, -1):
        next_v = last_val if t == n - 1 else float(values[t + 1])
        delta = float(rewards[t]) + gamma * next_v - float(values[t])
        gae = delta + gamma * lam * gae
        adv[t] = gae
    return adv, adv + values.astype(np.float32)


class SAMAgent:
    """Single-seed Strategic Agent Module (GroupNorm EIIE + GAE-PPO)."""

    kind = "sam"

    def __init__(
        self,
        in_channels: int = 7,
        num_assets: int = 3,
        window: int = 50,
        use_signals: bool = True,
        use_anchor: bool = True,
        anchor_max: float = 0.976,
        logit_cap: float = 3.5,
        separate_cash_gate: bool = True,
        signal_innov_scale: float = 1.65,
        rebalance_threshold: float = 0.035,
        max_concentration_hhi: float = 0.68,
        max_annual_turnover: float = 9.0,
        learning_rate: float = 3e-4,
        min_learning_rate: float = 3e-5,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        entropy_coeff: float = 0.0002,
        value_loss_coeff: float = 0.5,
        max_grad_norm: float = 0.5,
        ppo_epochs: int = 6,
        mini_batch_size: int = 64,
        log_std_init: float = -1.6,
        log_std_min: float = -3.0,
        log_std_max: float = -1.0,
        commission: float = 0.0025,
        risk_window: int = 20,
        risk_downside_coeff: float = 0.35,
        initial_capital: float = 10_000.0,
        seed: int = 42,
        device: str | torch.device = "cpu",
    ):
        self.device = resolve_device(device)
        self.spec = {
            "in_channels": int(in_channels),
            "num_assets": int(num_assets),
            "window": int(window),
            "use_signals": bool(use_signals),
            "use_anchor": bool(use_anchor),
            "anchor_max": float(anchor_max),
            "logit_cap": float(logit_cap),
            "separate_cash_gate": bool(separate_cash_gate),
            "signal_innov_scale": float(signal_innov_scale),
            "rebalance_threshold": float(rebalance_threshold),
            "max_concentration_hhi": float(max_concentration_hhi),
            "max_annual_turnover": float(max_annual_turnover),
            "learning_rate": float(learning_rate),
            "min_learning_rate": float(min_learning_rate),
            "gamma": float(gamma),
            "gae_lambda": float(gae_lambda),
            "clip_epsilon": float(clip_epsilon),
            "entropy_coeff": float(entropy_coeff),
            "value_loss_coeff": float(value_loss_coeff),
            "max_grad_norm": float(max_grad_norm),
            "ppo_epochs": int(ppo_epochs),
            "mini_batch_size": int(mini_batch_size),
            "log_std_init": float(log_std_init),
            "log_std_min": float(log_std_min),
            "log_std_max": float(log_std_max),
            "commission": float(commission),
            "risk_window": int(risk_window),
            "risk_downside_coeff": float(risk_downside_coeff),
            "initial_capital": float(initial_capital),
            "seed": int(seed),
        }
        set_seed(seed * 100 + window)
        self.model = EIIEActorCritic(
            in_channels=in_channels,
            num_assets_cash=num_assets + 1,
            window=window,
            use_signals=use_signals,
            use_anchor=use_anchor,
            anchor_max=anchor_max,
            logit_cap=logit_cap,
            separate_cash_gate=separate_cash_gate,
            signal_innov_scale=signal_innov_scale,
            log_std_init=log_std_init,
            log_std_min=log_std_min,
            log_std_max=log_std_max,
        )
        verify_sam_batch_invariance(self.model, seed=seed)
        if self.device.type != "cpu":
            self.model.to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.adam_steps = 0
        self.max_step0_ratio_err = 0.0
        self.metadata: dict = {}

    def _to_dev(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor if self.device.type == "cpu" else tensor.to(self.device)

    def get_logits(self, state: np.ndarray, current_weights: np.ndarray, has_invested: bool) -> torch.Tensor:
        self.model.eval()
        with torch.no_grad():
            return self.model.actor_logits(
                self._to_dev(torch.from_numpy(np.asarray(state, dtype=np.float32)[None])),
                self._to_dev(torch.from_numpy(np.asarray(current_weights, dtype=np.float32)[None])),
                self._to_dev(torch.tensor([1.0 if has_invested else 0.0], dtype=torch.float32)),
            )

    def get_allocation(self, state: np.ndarray, current_weights: np.ndarray, has_invested: bool = True) -> np.ndarray:
        logits = self.get_logits(state, current_weights, has_invested)
        weights = torch.softmax(logits, dim=-1)[0].cpu().numpy().astype(np.float64)
        weights = weights / weights.sum()
        thresh = float(self.spec.get("rebalance_threshold", 0.0))
        if has_invested and thresh > 0.0:
            cur = np.asarray(current_weights, dtype=np.float64)
            cur = cur / cur.sum()
            if float(np.abs(weights[1:] - cur[1:]).sum()) < thresh:
                return cur
        return weights

    def evaluate_dataset(
        self,
        dataset: PortfolioDataset,
        commission: float | None = None,
        initial_capital: float | None = None,
    ) -> dict:
        comm = self.spec["commission"] if commission is None else float(commission)
        cap = self.spec["initial_capital"] if initial_capital is None else float(initial_capital)
        env = SAMPortfolioEnv(
            dataset.states,
            dataset.price_relatives,
            commission=comm,
            risk_downside_coeff=self.spec["risk_downside_coeff"],
            risk_window=self.spec["risk_window"],
            initial_value=cap,
            rebalance_threshold=self.spec.get("rebalance_threshold", 0.0),
        )
        obs, info = env.reset()
        equity = [env.portfolio_value]
        gross_eq = [env.gross_value]
        allocations = []
        turnovers = []
        fees_usd = []
        self.model.eval()
        with torch.no_grad():
            eff_all = self._to_dev(torch.from_numpy(dataset.states))
            if not self.model.use_signals:
                eff_all = eff_all.clone()
                eff_all[:, 4:, :, :] = 0.0
            h_all = self.model.actor_conv(eff_all)
            t = 0
            while True:
                logits = self.model.actor_logits_from_conv(
                    h_all[t : t + 1],
                    eff_all[t : t + 1],
                    self._to_dev(torch.from_numpy(np.asarray(info["current_weights"], dtype=np.float32)[None])),
                    self._to_dev(torch.tensor([1.0 if info["has_invested"] else 0.0], dtype=torch.float32)),
                )
                w = torch.softmax(logits, dim=-1)[0].cpu().numpy().astype(np.float64)
                w = w / w.sum()
                obs, _, terminated, truncated, info = env.step(w)
                equity.append(info["portfolio_value"])
                gross_eq.append(info["gross_value"])
                allocations.append(info["executed_weights"])
                turnovers.append(info["turnover"])
                fees_usd.append(info["fee_usd"])
                t += 1
                if terminated or truncated:
                    break

        eq_arr = np.asarray(equity, dtype=np.float64)
        gr_arr = np.asarray(gross_eq, dtype=np.float64)
        w_arr = np.asarray(allocations, dtype=np.float64)
        to_arr = np.asarray(turnovers, dtype=np.float64)
        fee_arr = np.asarray(fees_usd, dtype=np.float64)
        metrics = compute_all_metrics(eq_arr)
        n_steps = len(to_arr)
        ann_to = float(to_arr.sum() * (252.0 / n_steps))
        hhi_stocks = float(np.mean(np.sum(w_arr[:, 1:] ** 2, axis=1)))
        ann_log = math.log(max(eq_arr[-1] / cap, 1e-12)) * (252.0 / n_steps)
        hhi_cap = self.spec.get("max_concentration_hhi", 0.68)
        hhi_pen = 0.18 * max(0.0, hhi_stocks - hhi_cap) if hhi_cap < 1.0 else 0.0
        to_cap = self.spec.get("max_annual_turnover", 0.0)
        to_pen = 0.012 * max(0.0, ann_to - to_cap) if to_cap > 0.0 else 0.0
        score = ann_log - 0.5 * metrics["MaxDrawdown"] - hhi_pen - to_pen
        return {
            "intervals": n_steps,
            "metrics": {
                **metrics,
                "GrossReturn": float(gr_arr[-1] / cap - 1.0),
                "AnnualTurnover": ann_to,
                "FeesUSD": float(fee_arr.sum()),
            },
            "score": float(score),
            "equity": eq_arr,
            "gross_equity": gr_arr,
            "allocations": w_arr,
            "turnovers": to_arr,
            "fees_usd": fee_arr,
        }

    def fit(
        self,
        train_dataset: PortfolioDataset,
        val_dataset: PortfolioDataset,
        episodes: int = 200,
        sub_episode_length: int = 252,
        full_sweep_every: int = 5,
        val_interval: int = 10,
    ) -> dict:
        n_train = len(train_dataset.states)
        sub_len = min(int(sub_episode_length), n_train)
        val_every = min(int(val_interval), episodes)
        m_star = self.spec["num_assets"] + 1
        win = self.spec["window"]
        rng = np.random.default_rng(self.spec["seed"] * 100 + win)

        best = None
        history = []
        for ep in range(1, episodes + 1):
            prog = (ep - 1) / max(1, episodes - 1)
            lr_now = self.spec["learning_rate"] + (
                self.spec["min_learning_rate"] - self.spec["learning_rate"]
            ) * prog
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr_now

            if ep % max(1, full_sweep_every) == 0 or sub_len == n_train:
                s_idx, e_idx = 0, n_train
            else:
                s_idx = int(rng.integers(0, n_train - sub_len + 1))
                e_idx = s_idx + sub_len
            ep_len = e_idx - s_idx

            sub_env = SAMPortfolioEnv(
                train_dataset.states[s_idx:e_idx],
                train_dataset.price_relatives[s_idx:e_idx],
                commission=self.spec["commission"],
                risk_downside_coeff=self.spec["risk_downside_coeff"],
                risk_window=self.spec["risk_window"],
                initial_value=self.spec["initial_capital"],
                rebalance_threshold=self.spec.get("rebalance_threshold", 0.0),
            )
            obs, info = sub_env.reset()
            obs_buf = np.empty((ep_len, self.spec["in_channels"], m_star, win), dtype=np.float32)
            w_buf = np.empty((ep_len, m_star), dtype=np.float32)
            inv_buf = np.empty(ep_len, dtype=np.float32)
            z_buf = np.empty((ep_len, m_star), dtype=np.float32)
            lp_buf = np.empty(ep_len, dtype=np.float32)
            val_buf = np.empty(ep_len, dtype=np.float32)
            rew_buf = np.empty(ep_len, dtype=np.float32)

            self.model.eval()
            with torch.no_grad():
                end_ext = e_idx + (1 if e_idx < n_train else 0)
                eff_slice = self._to_dev(torch.from_numpy(train_dataset.states[s_idx:end_ext]))
                if not self.model.use_signals:
                    eff_slice = eff_slice.clone()
                    eff_slice[:, 4:, :, :] = 0.0
                h_all = self.model.actor_conv(eff_slice[:ep_len])
                hc_all = self.model.critic_conv(eff_slice)
                std_vec = self.model.std()

                for i in range(ep_len):
                    cur_w = info["current_weights"]
                    inv_flag = 1.0 if info["has_invested"] else 0.0
                    cw_th = self._to_dev(torch.from_numpy(cur_w[None].astype(np.float32)))
                    iv_th = self._to_dev(torch.tensor([inv_flag], dtype=torch.float32))
                    logits = self.model.actor_logits_from_conv(
                        h_all[i : i + 1], eff_slice[i : i + 1], cw_th, iv_th
                    )
                    dist = torch.distributions.Normal(logits, std_vec)
                    z_t = dist.sample()
                    lp_t = dist.log_prob(z_t).sum(dim=-1)
                    w_t = torch.softmax(z_t, dim=-1)
                    v_t = self.model.critic_value_from_conv(hc_all[i : i + 1], eff_slice[i : i + 1], cw_th)
                    next_obs, rew, _, _, info = sub_env.step(w_t[0].cpu().numpy())
                    obs_buf[i] = obs
                    w_buf[i] = cur_w.astype(np.float32)
                    inv_buf[i] = inv_flag
                    z_buf[i] = z_t[0].cpu().numpy()
                    lp_buf[i] = float(lp_t[0].item())
                    val_buf[i] = float(v_t[0].item())
                    rew_buf[i] = rew
                    obs = next_obs

                if e_idx < n_train:
                    last_v = float(self.model.critic_value_from_conv(
                        hc_all[ep_len : ep_len + 1],
                        eff_slice[ep_len : ep_len + 1],
                        self._to_dev(torch.from_numpy(info["current_weights"][None].astype(np.float32))),
                    )[0].item())
                else:
                    last_v = 0.0

            adv, ret = _compute_gae(rew_buf, val_buf, last_v, self.spec["gamma"], self.spec["gae_lambda"])
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            obs_th = self._to_dev(torch.from_numpy(obs_buf))
            w_th = self._to_dev(torch.from_numpy(w_buf))
            inv_th = self._to_dev(torch.from_numpy(inv_buf))
            z_th = self._to_dev(torch.from_numpy(z_buf))
            old_lp_th = self._to_dev(torch.from_numpy(lp_buf))
            adv_th = self._to_dev(torch.from_numpy(adv))
            ret_th = self._to_dev(torch.from_numpy(ret))

            with torch.no_grad():
                chk_lp, _, _ = self.model.evaluate_actions(obs_th, w_th, inv_th, z_th)
                r0_err = float((torch.exp(chk_lp - old_lp_th) - 1.0).abs().max().item())
                if not np.isfinite(r0_err) or r0_err > 5e-4:
                    raise AssertionError(f"PPO step-0 ratio mismatch: {r0_err}")
                self.max_step0_ratio_err = max(self.max_step0_ratio_err, r0_err)

            self.model.train()
            mb = self.spec["mini_batch_size"]
            for _ in range(self.spec["ppo_epochs"]):
                perm = rng.permutation(ep_len)
                for j in range(0, ep_len, mb):
                    b_idx = perm[j : j + mb]
                    if len(b_idx) < 2:
                        continue
                    idx_t = self._to_dev(torch.from_numpy(b_idx))
                    lp, v_pred, ent = self.model.evaluate_actions(
                        obs_th[idx_t], w_th[idx_t], inv_th[idx_t], z_th[idx_t]
                    )
                    ratios = torch.exp(lp - old_lp_th[idx_t])
                    surr1 = ratios * adv_th[idx_t]
                    surr2 = torch.clamp(ratios, 1.0 - self.spec["clip_epsilon"], 1.0 + self.spec["clip_epsilon"]) * adv_th[idx_t]
                    p_loss = -torch.min(surr1, surr2).mean()
                    v_loss = F.mse_loss(v_pred, ret_th[idx_t])
                    loss = p_loss + self.spec["value_loss_coeff"] * v_loss - self.spec["entropy_coeff"] * ent.mean()
                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.spec["max_grad_norm"])
                    self.optimizer.step()
                    with torch.no_grad():
                        self.model.log_std.clamp_(self.spec["log_std_min"], self.spec["log_std_max"])
                    self.adam_steps += 1

            if ep % val_every == 0 or ep == episodes:
                val_res = self.evaluate_dataset(val_dataset)
                rec = {
                    "episode": ep,
                    "adam_steps": self.adam_steps,
                    "score": val_res["score"],
                    **val_res["metrics"],
                }
                history.append(rec)
                if best is None or rec["score"] > best[0]:
                    best = (rec["score"], deepcopy(self.model.state_dict()), rec)

        self.model.load_state_dict(best[1])
        self.model.eval()
        return {
            "selected": best[2],
            "history": history,
            "adam_steps": self.adam_steps,
            "max_step0_ratio_err": self.max_step0_ratio_err,
        }

    def save(self, path: str | Path, metadata: dict | None = None) -> Path:
        meta = dict(self.metadata, **(metadata or {}))
        sd = (
            {k: v.cpu() for k, v in self.model.state_dict().items()}
            if self.device.type != "cpu"
            else self.model.state_dict()
        )
        payload = {
            "format": "mspm.sam.v1",
            "spec": self.spec,
            "weights": sd,
            "adam_steps": self.adam_steps,
            "max_step0_ratio_err": self.max_step0_ratio_err,
            "metadata": meta,
        }
        return atomic_save(payload, path)

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str | torch.device = "cpu") -> "SAMAgent":
        raw = torch.load(path, map_location="cpu", weights_only=True)
        if raw.get("format") != "mspm.sam.v1":
            raise ValueError(f"Unsupported SAM checkpoint format in {path}")
        allowed = set(inspect.signature(cls.__init__).parameters) - {"self", "device"}
        spec = {k: v for k, v in raw["spec"].items() if k in allowed}
        if "cash_sig_gate" in raw["weights"] and raw["weights"]["cash_sig_gate"] is not None:
            spec.setdefault("separate_cash_gate", True)
        else:
            spec["separate_cash_gate"] = False
        agent = cls(**spec, device=device)
        agent.model.load_state_dict(raw["weights"])
        agent.model.eval()
        agent.adam_steps = int(raw.get("adam_steps", 0))
        agent.max_step0_ratio_err = float(raw.get("max_step0_ratio_err", 0.0))
        agent.metadata = dict(raw.get("metadata", {}))
        return agent


class SAMEnsemble:
    """Simplex geometric opinion pool (logit average) across multiple SAM seeds."""

    def __init__(self, members: list[SAMAgent], metadata: dict | None = None):
        if not members:
            raise ValueError("SAMEnsemble requires at least one SAMAgent")
        self.members = members
        self.metadata = dict(metadata or {})

    def evaluate_datasets(
        self,
        member_datasets: list[PortfolioDataset],
        commission: float | None = None,
        initial_capital: float | None = None,
    ) -> dict:
        if len(member_datasets) != len(self.members):
            raise ValueError("member_datasets count must match ensemble members")
        ref = member_datasets[0]
        for ds in member_datasets[1:]:
            np.testing.assert_array_equal(ref.dates, ds.dates)
            np.testing.assert_allclose(ref.price_relatives, ds.price_relatives, rtol=0, atol=1e-12)

        base_spec = self.members[0].spec
        comm = base_spec["commission"] if commission is None else float(commission)
        cap = base_spec["initial_capital"] if initial_capital is None else float(initial_capital)
        env = SAMPortfolioEnv(
            ref.states,
            ref.price_relatives,
            commission=comm,
            risk_downside_coeff=base_spec["risk_downside_coeff"],
            risk_window=base_spec["risk_window"],
            initial_value=cap,
            rebalance_threshold=base_spec.get("rebalance_threshold", 0.0),
        )
        _, info = env.reset()
        equity = [env.portfolio_value]
        gross_eq = [env.gross_value]
        allocations = []
        turnovers = []
        fees_usd = []

        with torch.no_grad():
            eff_list = []
            h_list = []
            for m, ds in zip(self.members, member_datasets):
                m.model.eval()
                eo = m._to_dev(torch.from_numpy(ds.states))
                if not m.model.use_signals:
                    eo = eo.clone()
                    eo[:, 4:, :, :] = 0.0
                eff_list.append(eo)
                h_list.append(m.model.actor_conv(eo))

            for t in range(len(ref.states)):
                pooled_logits = sum(
                    m.model.actor_logits_from_conv(
                        h_list[k][t : t + 1],
                        eff_list[k][t : t + 1],
                        m._to_dev(torch.from_numpy(np.asarray(info["current_weights"], dtype=np.float32)[None])),
                        m._to_dev(torch.tensor([1.0 if info["has_invested"] else 0.0], dtype=torch.float32)),
                    ).cpu()
                    for k, m in enumerate(self.members)
                ) / len(self.members)
                w = torch.softmax(pooled_logits, dim=-1)[0].cpu().numpy().astype(np.float64)
                w = w / w.sum()
                _, _, terminated, truncated, info = env.step(w)
                equity.append(info["portfolio_value"])
                gross_eq.append(info["gross_value"])
                allocations.append(info["executed_weights"])
                turnovers.append(info["turnover"])
                fees_usd.append(info["fee_usd"])
                if terminated or truncated:
                    break

        eq_arr = np.asarray(equity, dtype=np.float64)
        gr_arr = np.asarray(gross_eq, dtype=np.float64)
        w_arr = np.asarray(allocations, dtype=np.float64)
        to_arr = np.asarray(turnovers, dtype=np.float64)
        fee_arr = np.asarray(fees_usd, dtype=np.float64)
        metrics = compute_all_metrics(eq_arr)
        n_steps = len(to_arr)
        return {
            "intervals": n_steps,
            "dates": ref.dates,
            "tickers": ref.tickers,
            "metrics": {
                **metrics,
                "GrossReturn": float(gr_arr[-1] / cap - 1.0),
                "AnnualTurnover": float(to_arr.sum() * (252.0 / n_steps)),
                "FeesUSD": float(fee_arr.sum()),
            },
            "equity": eq_arr,
            "gross_equity": gr_arr,
            "allocations": w_arr,
            "turnovers": to_arr,
            "fees_usd": fee_arr,
        }

    def save(self, path: str | Path) -> Path:
        payload = {
            "format": "mspm.sam_ensemble.v1",
            "members": [
                {
                    "spec": m.spec,
                    "weights": (
                        {k: v.cpu() for k, v in m.model.state_dict().items()}
                        if m.device.type != "cpu"
                        else m.model.state_dict()
                    ),
                    "adam_steps": m.adam_steps,
                    "max_step0_ratio_err": m.max_step0_ratio_err,
                    "metadata": m.metadata,
                }
                for m in self.members
            ],
            "metadata": self.metadata,
        }
        return atomic_save(payload, path)

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str | torch.device = "cpu") -> "SAMEnsemble":
        raw = torch.load(path, map_location="cpu", weights_only=True)
        if raw.get("format") == "mspm.sam.v1":
            single = SAMAgent.from_checkpoint(path, device=device)
            return cls([single], metadata=single.metadata)
        if raw.get("format") != "mspm.sam_ensemble.v1":
            raise ValueError(f"Unsupported SAM ensemble checkpoint in {path}")
        allowed = set(inspect.signature(SAMAgent.__init__).parameters) - {"self", "device"}
        members = []
        for item in raw["members"]:
            spec = {k: v for k, v in item["spec"].items() if k in allowed}
            if "cash_sig_gate" in item["weights"] and item["weights"]["cash_sig_gate"] is not None:
                spec.setdefault("separate_cash_gate", True)
            else:
                spec["separate_cash_gate"] = False
            ag = SAMAgent(**spec, device=device)
            ag.model.load_state_dict(item["weights"])
            ag.model.eval()
            ag.adam_steps = int(item.get("adam_steps", 0))
            ag.max_step0_ratio_err = float(item.get("max_step0_ratio_err", 0.0))
            ag.metadata = dict(item.get("metadata", {}))
            members.append(ag)
        return cls(members, metadata=dict(raw.get("metadata", {})))
