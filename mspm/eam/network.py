"""1D Residual Dueling Q-Network for single-asset EAM timing."""
from __future__ import annotations

import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class EAMDuelingResNet(nn.Module):
    """Batch-size-invariant 1D Residual Dueling Q-network with LayerNorm and state skip.

    Input shape:  (batch, in_channels, window)
                  Channels 0..4: Close/Open/High/Low relative to Close[t] + causal Vol z-score
                  Channel 5:     50-day causal trend score
                  [Optional 6..7: Causal news sentiment & buzz alert when available]
                  Last 2 channels: [have_position, peak_drawdown]
    Output shape: (batch, 3) -> Q-values for [Skip, Buy, Close]
    """

    def __init__(
        self,
        in_channels: int = 8,
        window: int = 20,
        width: int = 32,
        num_blocks: int = 3,
        num_actions: int = 3,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.window = window
        self.width = width
        self.num_blocks = num_blocks
        self.num_actions = num_actions
        self.has_sentiment_adapter = in_channels == 10
        base_channels = 8 if self.has_sentiment_adapter else in_channels

        self.stem = nn.Sequential(
            nn.Conv1d(base_channels, width, kernel_size=3, padding=1),
            nn.LayerNorm([width, window]),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(width, width, kernel_size=3, padding=1),
                nn.LayerNorm([width, window]),
                nn.SiLU(),
                nn.Conv1d(width, width, kernel_size=3, padding=1),
                nn.LayerNorm([width, window]),
            )
            for _ in range(num_blocks)
        ])
        head_in = width + 3
        self.value_stream = nn.Sequential(
            nn.Linear(head_in, width),
            nn.SiLU(),
            nn.Linear(width, 1),
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(head_in, width),
            nn.SiLU(),
            nn.Linear(width, num_actions),
        )
        if self.has_sentiment_adapter:
            self.sent_conv = nn.Sequential(
                nn.Conv1d(5, 16, kernel_size=3, padding=1),
                nn.SiLU(),
                nn.Conv1d(16, 16, kernel_size=3, padding=1),
                nn.SiLU(),
            )
            self.sent_head = nn.Linear(16 + 2, num_actions)
            nn.init.normal_(self.sent_head.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.sent_head.bias)
            self.sent_gate = nn.Parameter(torch.tensor(-1.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1:] != (self.in_channels, self.window):
            raise ValueError(f"Expected (B, {self.in_channels}, {self.window}), got {tuple(x.shape)}")
        x_base = torch.cat([x[:, :6, :], x[:, -2:, :]], dim=1) if self.has_sentiment_adapter else x
        h = self.stem(x_base)
        for block in self.blocks:
            h = F.silu(h + block(h))
        pooled = h.mean(dim=-1)
        state_skip = torch.stack([x_base[:, 5, -1], x_base[:, -2, -1], x_base[:, -1, -1]], dim=-1)
        joint = torch.cat([pooled, state_skip], dim=-1)
        val = self.value_stream(joint)
        adv = self.advantage_stream(joint)
        q = val + adv - adv.mean(dim=-1, keepdim=True)
        if self.has_sentiment_adapter:
            active = (x[:, 6:8, :].abs().amax(dim=(1, 2)) > 1e-6).to(x.dtype).unsqueeze(-1)
            x_sent = torch.cat([x[:, 6:8, :], x[:, 5:6, :], x[:, -2:, :]], dim=1)
            sh = self.sent_conv(x_sent).mean(dim=-1)
            s_joint = torch.cat([sh, x[:, 6, -1:], x[:, 7, -1:]], dim=-1)
            s_adv = torch.tanh(self.sent_head(s_joint))
            s_adv = s_adv - s_adv.mean(dim=-1, keepdim=True)
            q = q + active * torch.sigmoid(self.sent_gate) * 0.5 * s_adv
        return q


def verify_eam_batch_invariance(model: EAMDuelingResNet, seed: int = 0) -> float:
    rng = torch.Generator().manual_seed(seed)
    probe = torch.randn((32, model.in_channels, model.window), generator=rng, dtype=torch.float32)
    with torch.no_grad():
        batched = model(probe)
        singles = torch.cat([model(probe[i : i + 1]) for i in range(len(probe))], dim=0)
        err32 = float((batched - singles).abs().max().item())
        scale = max(1.0, float(batched.abs().max().item()))
        m64 = copy.deepcopy(model).double()
        p64 = probe.double()
        err64 = float((m64(p64) - torch.cat([m64(p64[i : i + 1]) for i in range(len(p64))], dim=0)).abs().max().item())
    if not np.isfinite(err32) or (err32 / scale) > 1e-5 or err64 > 1e-11:
        raise AssertionError(f"EAM batch invariance check failed: rel_f32={err32 / scale}, abs_f64={err64}")
    return err32
