"""RGB-only actor. Privileged labels belong in training code, never here."""
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from ..features import ACTION_NVEC
from ..student import StudentNet


class State(NamedTuple):
    h: torch.Tensor
    bank: torch.Tensor
    count: torch.Tensor
    tick: torch.Tensor


class StudentV4(nn.Module):
    def __init__(self, spatial=False):
        super().__init__()
        self.spatial = spatial
        self.champion = StudentNet(pretrained=False).requires_grad_(False).eval()
        self.spatial_image = nn.Sequential(nn.Linear(384 * 4, 128), nn.SiLU())
        layers = []
        for a, b in zip((3,16,32,64), (16,32,64,128)):
            layers += [nn.Conv2d(a, b, 3, stride=2, padding=1), nn.GroupNorm(4, b), nn.SiLU()]
        self.hud = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.fuse = nn.Sequential(nn.Linear(512 + 128 + 128 + 8, 256), nn.LayerNorm(256), nn.SiLU())
        self.gru = nn.GRUCell(256, 256)
        self.loc = nn.Linear(256 + 128, 3)
        self.write = nn.Linear(256, 64)
        self.read = nn.Sequential(nn.Linear(256 + 128 + 2, 256), nn.LayerNorm(256), nn.SiLU())
        self.geometry = nn.Linear(256, 8)
        self.dynamics = nn.Linear(256, 2)
        self.obstacles = nn.Linear(256, 2)
        self.maneuver = nn.Linear(256, 4)
        self.outcomes = nn.Sequential(nn.Linear(256 + 8, 128), nn.SiLU(), nn.Linear(128, 5))
        self.residual = nn.Sequential(nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, sum(ACTION_NVEC)))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def maneuver_utility(self, context, candidates, familiarity):
        """Score action vectors after separate factual calibration, not a default policy.

        candidates: [batch, candidates, 8], expressed as executed-action features.
        The last outcome is benefit; the first four are cost-event logits.
        """
        contexts = context[:, None].expand(-1, candidates.shape[1], -1)
        o = self.outcomes(torch.cat([contexts, candidates], -1))
        weight = 1 + (1 - familiarity.clamp(0, 1))
        return o[..., -1] - weight[:, None] * o[..., :4].sigmoid().mean(-1)

    def train(self, mode=True):
        super().train(mode)
        self.champion.eval()
        return self

    def initial(self, batch, device):
        return State(torch.zeros(batch, 256, device=device), torch.zeros(batch, 256, 64, device=device),
                     torch.zeros(batch, 256, device=device), torch.zeros(batch, dtype=torch.long, device=device))

    @torch.no_grad()
    def encode(self, frames, prev):
        base = self.champion
        b = base.backbone
        x = b.maxpool(b.relu(b.bn1(b.conv1(base.preprocess(frames)))))
        l2 = b.layer2(b.layer1(x))
        l3 = b.layer3(l2)
        global_ = b.avgpool(b.layer4(l3)).flatten(1)
        spatial = torch.cat([F.adaptive_avg_pool2d(y, 2).flatten(1) for y in (l2, l3)], -1)
        fused = base.fuse(torch.cat([global_, prev], -1))
        return global_, spatial, base.head(base.to_z(fused)), base.aux(fused)

    def step(self, features, prev, hud_rgb, state, *, reset=None, executed=None):
        global_, spatial, base_logits = features
        if reset is not None:
            keep = ~reset
            state = State(state.h * keep[:, None], state.bank * keep[:, None, None],
                          state.count * keep[:, None], state.tick * keep)
        h, bank, count, tick = state
        hud = self.hud(hud_rgb.permute(0, 3, 1, 2).float() / 255) if hud_rgb is not None else h.new_zeros(len(h), 128)
        h = self.gru(self.fuse(torch.cat([global_, self.spatial_image(spatial), hud, prev], -1)), h)
        loc = self.loc(torch.cat([h, hud], -1))
        sector = (torch.atan2(loc[:, 0], loc[:, 1]).detach() * (256 / (2 * math.pi))).floor().long() % 256
        row = torch.arange(len(h), device=h.device)
        familiar = h.new_zeros(len(h), 2)
        memory = h.new_zeros(len(h), 128)
        if self.spatial and hud_rgb is not None:
            ahead = (sector + 5) % 256
            trusted = loc[:, 2].sigmoid() > .8
            familiar = torch.stack([count[row, sector], count[row, ahead]], -1).clamp(max=8) / 8
            familiar = familiar * trusted[:, None]
            memory = torch.cat([bank[row, sector], bank[row, ahead]], -1) * trusted[:, None]
            mark = F.one_hot(sector, 256).to(h.dtype) * (trusted & (tick % 6 == 0))[:, None]
            bank = bank * (1 - .25 * mark[..., None]) + self.write(h).tanh()[:, None] * (.25 * mark[..., None])
            count = count + mark
        context = self.read(torch.cat([h, memory, familiar], -1))
        delta = self.residual(context)
        heads = dict(geometry=self.geometry(context), dynamics=self.dynamics(context),
                     obstacles=self.obstacles(context), maneuver=self.maneuver(context), localization=loc)
        if executed is not None:
            heads["outcomes"] = self.outcomes(torch.cat([context, executed], -1))
        return (base_logits + delta).split(tuple(ACTION_NVEC), -1), heads, State(h, bank, count, tick + 1)
