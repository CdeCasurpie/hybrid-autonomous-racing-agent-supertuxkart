"""Teacher network: privileged features -> latent z (64, noisy bottleneck) -> factorized discrete action heads.

The same latent z is what the visual student will later be asked to reproduce (auxiliary loss),
and the student's action head is initialised from `self.head` (kept at 64->256->actions for every size).
Checkpoints store {"model": state_dict, "arch": {...}}; use load_teacher() to rebuild any size.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import ACTION_NVEC, OBS_DIM

Z_DIM = 64


def _mlp(inp, hidden, layers, out):
    mods, d = [], inp
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.SiLU()]
        d = hidden
    mods.append(nn.Linear(d, out))
    return nn.Sequential(*mods)


class TeacherNet(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, hidden=256, z_dim=Z_DIM, z_noise=0.1, layers=2):
        super().__init__()
        self.arch = {"hidden": hidden, "layers": layers}
        self.encoder = nn.Sequential(*_mlp(obs_dim, hidden, layers, z_dim), nn.LayerNorm(z_dim))
        self.head = nn.Sequential(nn.Linear(z_dim, 256), nn.SiLU(), nn.Linear(256, sum(ACTION_NVEC)))
        self.critic = _mlp(obs_dim, hidden, layers, 1)
        self.z_noise = z_noise
        self.splits = list(ACTION_NVEC)

    def encode(self, obs):
        z = self.encoder(obs)
        if self.training and self.z_noise > 0:
            z = z + self.z_noise * torch.randn_like(z)   # makes the head tolerant to an imperfect student z
        return z

    def logits(self, obs):
        z = self.encode(obs)
        return torch.split(self.head(z), self.splits, dim=-1), z

    def value(self, obs):
        return self.critic(obs).squeeze(-1)

    def head_logps(self, logits, actions):
        """Per-head log-probabilities (B, n_heads): lets PPO ignore heads the environment overrode."""
        return torch.stack([F.log_softmax(lg, -1).gather(-1, actions[..., i:i + 1]).squeeze(-1)
                            for i, lg in enumerate(logits)], -1)

    def head_entropies(self, logits):
        """Per-head entropies (B, n_heads)."""
        return torch.stack([-(F.softmax(lg, -1) * F.log_softmax(lg, -1)).sum(-1) for lg in logits], -1)

    def dist_stats(self, logits, actions):
        """log-prob of factorized actions and entropy."""
        logp, ent = 0.0, 0.0
        for i, lg in enumerate(logits):
            lsm = F.log_softmax(lg, -1)
            logp = logp + lsm.gather(-1, actions[..., i:i + 1]).squeeze(-1)
            ent = ent + -(lsm.exp() * lsm).sum(-1)
        return logp, ent

    @torch.no_grad()
    def act(self, obs, greedy=False):
        logits, _ = self.logits(obs)
        if greedy:
            return torch.stack([lg.argmax(-1) for lg in logits], -1)
        return torch.stack([torch.distributions.Categorical(logits=lg).sample() for lg in logits], -1)

    def checkpoint(self, **extra):
        return {"model": self.state_dict(), "arch": self.arch, **extra}


def load_teacher(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    net = TeacherNet(**ck.get("arch", {})).to(device)    # old checkpoints have no "arch": 256x2
    net.load_state_dict(ck["model"])
    return net
