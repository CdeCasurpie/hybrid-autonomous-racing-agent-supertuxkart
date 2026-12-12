"""Visual student: stacked RGB frames (+ own previous action) -> teacher-like action distribution.

Outputs:
  logits  factorized action logits (same layout as TeacherNet; head initialised from the teacher)
  z       prediction of the teacher latent (auxiliary loss)
  aux     prediction of the teacher's privileged feature vector (auxiliary "spatial understanding" loss)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torchvision

from .features import ACTION_NVEC, OBS_DIM
from .model import Z_DIM

IMG_W, IMG_H = 256, 144
N_FRAMES = 3
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class StudentNet(nn.Module):
    def __init__(self, n_frames=N_FRAMES, pretrained=True, hidden=256):
        super().__init__()
        self.n_frames = n_frames
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = torchvision.models.resnet18(weights=weights)
        w = net.conv1.weight.data                                   # (64, 3, 7, 7)
        conv = nn.Conv2d(3 * n_frames, 64, 7, 2, 3, bias=False)
        conv.weight.data = w.repeat(1, n_frames, 1, 1) / n_frames
        net.conv1 = conv
        net.fc = nn.Identity()
        self.backbone = net
        self.fuse = nn.Sequential(nn.Linear(512 + 8, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.to_z = nn.Sequential(nn.Linear(hidden, Z_DIM), nn.LayerNorm(Z_DIM))
        self.head = nn.Sequential(nn.Linear(Z_DIM, 256), nn.SiLU(), nn.Linear(256, sum(ACTION_NVEC)))
        self.aux = nn.Linear(hidden, OBS_DIM)
        self.register_buffer("mean", MEAN.repeat(1, n_frames, 1, 1), persistent=False)
        self.register_buffer("std", STD.repeat(1, n_frames, 1, 1), persistent=False)
        self.splits = list(ACTION_NVEC)

    def init_head_from_teacher(self, teacher):
        self.head.load_state_dict(teacher.head.state_dict())

    def preprocess(self, frames):
        """frames: uint8 (B, F, H, W, 3) -> normalised float (B, 3F, H, W)."""
        b, f, h, w, c = frames.shape
        x = frames.permute(0, 1, 4, 2, 3).reshape(b, f * c, h, w).float().div_(255.0)
        return (x - self.mean) / self.std

    def forward(self, frames, prev_action):
        feat = self.backbone(self.preprocess(frames))
        h = self.fuse(torch.cat([feat, prev_action], -1))
        z = self.to_z(h)
        logits = torch.split(self.head(z), self.splits, dim=-1)
        return logits, z, self.aux(h)

    @torch.no_grad()
    def act(self, frames, prev_action, greedy=True):
        logits, _, _ = self(frames, prev_action)
        if greedy:
            return torch.stack([lg.argmax(-1) for lg in logits], -1)
        return torch.stack([torch.distributions.Categorical(logits=lg).sample() for lg in logits], -1)
