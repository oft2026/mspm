"""GroupNorm EIIE Portfolio Actor-Critic with Simplex Geometric Anchoring."""
from __future__ import annotations

import copy
import math
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F


class EIIEActorCritic(nn.Module):
    """Per-asset temporal EIIE Conv2D Actor-Critic with batch-size invariance.

    Input observation shape: (batch, 7, M+1, window)
      0..3: Close/High/Low relative to Close[t] + causal Vol z-score
      4..6: EAM stateful channels [pos_target, buy_exec, close_exec]
    """

    def __init__(
        self,
        in_channels: int = 7,
        num_assets_cash: int = 4,
        window: int = 40,
        use_signals: bool = True,
        use_anchor: bool = True,
        anchor_max: float = 0.976,
        logit_cap: float = 3.5,
        separate_cash_gate: bool = True,
        signal_innov_scale: float = 1.65,
        log_std_init: float = -1.6,
        log_std_min: float = -3.0,
        log_std_max: float = -1.0,
    ):
        super().__init__()
        f0, f1 = 3, 12
        f2 = window - f0 + 1 - f1 + 1
        if f2 < 1:
            raise ValueError(f"SAM window {window} must be >= 16 for EIIE kernels (3, 12)")
        if in_channels < 7:
            raise ValueError(f"SAM in_channels must be >= 7, got {in_channels}")

        self.in_channels = in_channels
        self.sig_channels = in_channels - 4
        self.num_assets_cash = num_assets_cash
        self.window = window
        self.use_signals = bool(use_signals)
        self.use_anchor = bool(use_anchor)
        self.anchor_max = float(anchor_max)
        self.logit_cap = float(logit_cap)
        self.separate_cash_gate = bool(separate_cash_gate)
        self.signal_innov_scale = float(signal_innov_scale)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)

        self.actor_conv = nn.Sequential(
            nn.Conv2d(in_channels, 8, kernel_size=(1, f0)),
            nn.GroupNorm(1, 8),
            nn.ReLU(),
            nn.Conv2d(8, 16, kernel_size=(1, f1)),
            nn.GroupNorm(1, 16),
            nn.ReLU(),
            nn.Conv2d(16, 21, kernel_size=(1, f2)),
            nn.GroupNorm(1, 21),
            nn.ReLU(),
        )
        self.critic_conv = nn.Sequential(
            nn.Conv2d(in_channels, 8, kernel_size=(1, f0)),
            nn.GroupNorm(1, 8),
            nn.ReLU(),
            nn.Conv2d(8, 16, kernel_size=(1, f1)),
            nn.GroupNorm(1, 16),
            nn.ReLU(),
            nn.Conv2d(16, 21, kernel_size=(1, f2)),
            nn.GroupNorm(1, 21),
            nn.ReLU(),
        )
        head_ch = 21 + 1 + self.sig_channels
        self.actor_head = nn.Conv2d(head_ch, 1, kernel_size=(1, 1))
        self.critic_head = nn.Conv2d(head_ch, 1, kernel_size=(num_assets_cash, 1))
        self.log_std = nn.Parameter(torch.full((num_assets_cash,), float(log_std_init), dtype=torch.float32))

        if self.use_anchor:
            self.anchor_logit = nn.Parameter(torch.tensor(2.6, dtype=torch.float32))
        else:
            self.register_parameter("anchor_logit", None)

        if self.use_signals:
            self.sig_gate = nn.Parameter(torch.tensor(1.1, dtype=torch.float32))
            if self.separate_cash_gate:
                self.cash_sig_gate = nn.Parameter(torch.tensor(1.2, dtype=torch.float32))
            else:
                self.register_parameter("cash_sig_gate", None)
        else:
            self.register_parameter("sig_gate", None)
            self.register_parameter("cash_sig_gate", None)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
        nn.init.xavier_uniform_(self.actor_head.weight, gain=0.2)

    def std(self) -> torch.Tensor:
        return torch.exp(self.log_std.clamp(self.log_std_min, self.log_std_max))

    def _head_features(self, conv_out: torch.Tensor, obs: torch.Tensor, prev_weight: torch.Tensor) -> torch.Tensor:
        sig_slice = obs[:, 4 : 4 + self.sig_channels, :, -1:]
        sig_now = sig_slice if self.use_signals else torch.zeros_like(sig_slice)
        return torch.cat([conv_out, prev_weight[:, None, :, None], sig_now], dim=1)

    def actor_logits_from_conv(
        self,
        h: torch.Tensor,
        eff_obs: torch.Tensor,
        prev_weight: torch.Tensor,
        has_invested: torch.Tensor,
    ) -> torch.Tensor:
        raw = self.actor_head(self._head_features(h, eff_obs, prev_weight)).squeeze(1).squeeze(-1)
        cap = self.logit_cap
        target = cap * torch.tanh((raw - raw.mean(dim=-1, keepdim=True)) / cap)

        if self.use_signals:
            pos_now = eff_obs[:, 4, :, -1]
            pos_stocks = pos_now[:, 1:]
            pos_mean = eff_obs[:, 4, 1:, :].mean(dim=-1)
            pos_innov = pos_stocks - pos_mean
            any_bull = pos_stocks.max(dim=-1, keepdim=True).values
            flat_frac = (1.0 - pos_stocks).mean(dim=-1, keepdim=True)
            cash_raw = 2.2 * (1.0 - any_bull) + 0.5 * flat_frac - 2.0 * any_bull
            stock_raw = self.signal_innov_scale * pos_innov
            if self.separate_cash_gate and self.cash_sig_gate is not None:
                prior = torch.cat([
                    F.softplus(self.cash_sig_gate) * cash_raw,
                    F.softplus(self.sig_gate) * stock_raw,
                ], dim=-1)
            else:
                prior = F.softplus(self.sig_gate) * torch.cat([cash_raw, stock_raw], dim=-1)
            prior = prior - prior.mean(dim=-1, keepdim=True)
            target = target + prior

        if not self.use_anchor:
            return target

        alpha = torch.sigmoid(self.anchor_logit) * self.anchor_max
        log_w = torch.log(prev_weight.clamp_min(1e-3))
        log_w = log_w - log_w.mean(dim=-1, keepdim=True)
        inv = has_invested[:, None]
        return (1.0 - inv) * target + inv * (alpha * log_w + (1.0 - alpha) * target)

    def actor_logits(self, obs: torch.Tensor, prev_weight: torch.Tensor, has_invested: torch.Tensor) -> torch.Tensor:
        eff_obs = obs
        if not self.use_signals:
            eff_obs = obs.clone()
            eff_obs[:, 4:, :, :] = 0.0
        h = self.actor_conv(eff_obs)
        return self.actor_logits_from_conv(h, eff_obs, prev_weight, has_invested)

    def critic_value_from_conv(
        self, hc: torch.Tensor, eff_obs: torch.Tensor, prev_weight: torch.Tensor
    ) -> torch.Tensor:
        return self.critic_head(self._head_features(hc, eff_obs, prev_weight)).view(eff_obs.size(0))

    def critic_value(self, obs: torch.Tensor, prev_weight: torch.Tensor) -> torch.Tensor:
        eff_obs = obs
        if not self.use_signals:
            eff_obs = obs.clone()
            eff_obs[:, 4:, :, :] = 0.0
        h = self.critic_conv(eff_obs)
        return self.critic_value_from_conv(h, eff_obs, prev_weight)

    def deterministic_weights(
        self, obs: torch.Tensor, prev_weight: torch.Tensor, has_invested: torch.Tensor
    ) -> torch.Tensor:
        return torch.softmax(self.actor_logits(obs, prev_weight, has_invested), dim=-1)

    def sample_step(
        self, obs: torch.Tensor, prev_weight: torch.Tensor, has_invested: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.actor_logits(obs, prev_weight, has_invested)
        dist = Normal(logits, self.std())
        z = dist.sample()
        log_prob = dist.log_prob(z).sum(dim=-1)
        weights = torch.softmax(z, dim=-1)
        value = self.critic_value(obs, prev_weight)
        return weights, z, log_prob, value

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        prev_weight: torch.Tensor,
        has_invested: torch.Tensor,
        latent_z: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.actor_logits(obs, prev_weight, has_invested)
        dist = Normal(logits, self.std())
        log_prob = dist.log_prob(latent_z).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic_value(obs, prev_weight)
        return log_prob, value, entropy


def verify_sam_batch_invariance(model: EIIEActorCritic, seed: int = 0) -> dict[str, float]:
    rng = torch.Generator().manual_seed(seed)
    b = 32
    obs = torch.randn((b, model.in_channels, model.num_assets_cash, model.window), generator=rng, dtype=torch.float32)
    w = torch.softmax(torch.randn((b, model.num_assets_cash), generator=rng, dtype=torch.float32), dim=-1)
    inv = torch.ones(b, dtype=torch.float32)
    inv[0] = 0.0
    with torch.no_grad():
        singles_l = []
        singles_lp = []
        zs = []
        for i in range(b):
            li = model.actor_logits(obs[i : i + 1], w[i : i + 1], inv[i : i + 1])
            zi = li + 0.05
            lpi, _, _ = model.evaluate_actions(obs[i : i + 1], w[i : i + 1], inv[i : i + 1], zi)
            singles_l.append(li)
            singles_lp.append(lpi)
            zs.append(zi)
        sl = torch.cat(singles_l, dim=0)
        slp = torch.cat(singles_lp, dim=0)
        zb = torch.cat(zs, dim=0)
        bl = model.actor_logits(obs, w, inv)
        blp, _, _ = model.evaluate_actions(obs, w, inv, zb)
        logit_err = float((bl - sl).abs().max().item())
        ratio_err = float((torch.exp(blp - slp) - 1.0).abs().max().item())

        m64 = copy.deepcopy(model).double()
        err64 = float((
            m64.actor_logits(obs.double(), w.double(), inv.double())
            - torch.cat([m64.actor_logits(obs[i : i + 1].double(), w[i : i + 1].double(), inv[i : i + 1].double()) for i in range(b)], dim=0)
        ).abs().max().item())
    if logit_err > 1e-4 or ratio_err > 5e-4 or err64 > 1e-11:
        raise AssertionError(f"SAM batch invariance check failed: logit={logit_err}, ratio={ratio_err}, f64={err64}")
    return {"logit_err": logit_err, "ratio_err": ratio_err}
