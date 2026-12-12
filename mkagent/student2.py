"""Student v2: bigger visual policy with temporal MEMORY.

frames (B,T,F,H,W,3) + prev_action (B,T,8) -> per-step CNN features -> GRU (memory across the race)
  heads: action logits (teacher layout), z (teacher latent), aux (teacher features now),
         fut (teacher features `fut_k` steps ahead: a small "world model" auxiliary target)
The architecture is stored in the checkpoint ("arch") so the agent can rebuild it.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torchvision

from .features import ACTION_NVEC, OBS_DIM
from .model import Z_DIM

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
DEFAULT_ARCH = {"backbone": "resnet34", "img_w": 320, "img_h": 180, "frames": 2, "gru": 512, "fut_k": 15}


class StudentNetV2(nn.Module):
    def __init__(self, arch=None, pretrained=True):
        super().__init__()
        self.arch = {**DEFAULT_ARCH, **(arch or {})}
        a = self.arch
        ctor = {"resnet18": torchvision.models.resnet18, "resnet34": torchvision.models.resnet34}[a["backbone"]]
        wts = {"resnet18": torchvision.models.ResNet18_Weights.IMAGENET1K_V1,
               "resnet34": torchvision.models.ResNet34_Weights.IMAGENET1K_V1}[a["backbone"]] if pretrained else None
        net = ctor(weights=wts)
        w = net.conv1.weight.data
        net.conv1 = nn.Conv2d(3 * a["frames"], 64, 7, 2, 3, bias=False)
        net.conv1.weight.data = w.repeat(1, a["frames"], 1, 1) / a["frames"]
        net.fc = nn.Identity()
        self.backbone = net
        self.fuse = nn.Sequential(nn.Linear(512 + 8, a["gru"]), nn.SiLU())
        self.gru = nn.GRU(a["gru"], a["gru"], batch_first=True)
        self.to_z = nn.Sequential(nn.Linear(a["gru"], Z_DIM), nn.LayerNorm(Z_DIM))
        self.head = nn.Sequential(nn.Linear(Z_DIM, 256), nn.SiLU(), nn.Linear(256, sum(ACTION_NVEC)))
        self.aux = nn.Linear(a["gru"], OBS_DIM)
        self.fut = nn.Linear(a["gru"], OBS_DIM)
        self.register_buffer("mean", MEAN.repeat(1, a["frames"], 1, 1), persistent=False)
        self.register_buffer("std", STD.repeat(1, a["frames"], 1, 1), persistent=False)
        self.splits = list(ACTION_NVEC)

    def init_head_from_teacher(self, teacher):
        self.head.load_state_dict(teacher.head.state_dict())

    def encode(self, frames, prev_action):
        """frames (N,F,H,W,3) uint8, prev (N,8) -> (N, gru) fused per-step features."""
        n, f, h, w, c = frames.shape
        x = frames.permute(0, 1, 4, 2, 3).reshape(n, f * c, h, w).float().div_(255.0)
        x = (x - self.mean) / self.std
        return self.fuse(torch.cat([self.backbone(x), prev_action], -1))

    def forward(self, frames, prev_action, h0=None):
        """frames (B,T,F,H,W,3), prev (B,T,8), h0 (1,B,gru) -> dict of (B,T,...) outputs and final hidden."""
        b, t = frames.shape[:2]
        e = self.encode(frames.reshape(b * t, *frames.shape[2:]), prev_action.reshape(b * t, -1)).view(b, t, -1)
        y, hn = self.gru(e, h0)
        z = self.to_z(y)
        logits = torch.split(self.head(z), self.splits, dim=-1)
        return {"logits": logits, "z": z, "aux": self.aux(y), "fut": self.fut(y)}, hn

    @torch.no_grad()
    def step(self, frames, prev_action, h):
        """Single time step for acting: frames (N,F,H,W,3), prev (N,8), h (1,N,gru) -> logits list, new h."""
        out, h = self(frames[:, None], prev_action[:, None], h)
        return [l[:, 0] for l in out["logits"]], h
