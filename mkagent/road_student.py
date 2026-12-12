"""RGB-only road safety policies: checkpoint-compatible A and HUD-branch B."""
from collections import deque

import cv2
import numpy as np
import torch
from torch import nn

from .features import index_to_action, index_to_prev
from .minimap_start import X0, X1, Y0, Y1
from .student import IMG_H, IMG_W, N_FRAMES, StudentNet


class MapStudent(StudentNet):
    def __init__(self):
        super().__init__(pretrained=False)
        self.map_encoder = nn.Sequential(
            nn.Conv2d(3, 16, 5, 2, 2), nn.SiLU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.SiLU(),
            nn.AdaptiveAvgPool2d((6, 6)), nn.Flatten(),
            nn.Linear(32*36, 64), nn.SiLU())
        self.map_fuse = nn.Linear(512+8+64, 512+8)

    def forward(self, frames, prev_action, hud, *, with_aux=False):
        z = self.backbone(self.preprocess(frames))
        m = self.map_encoder(hud.permute(0, 3, 1, 2).float()/255.)
        h = self.fuse(self.map_fuse(torch.cat((z, prev_action, m), dim=-1)))
        logits = torch.split(self.head(self.to_z(h)), self.splits, dim=-1)
        return (logits, self.aux(h)) if with_aux else logits


def split_rgb(frame):
    hud = np.ascontiguousarray(frame[Y0:Y1, X0:X1])
    if frame.shape[:2] == (IMG_H, IMG_W):
        return frame, None
    return cv2.resize(frame, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA), hud


class Agent:
    def __init__(self, config):
        self.device = config.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(config["checkpoint"], map_location=self.device, weights_only=True)
        self.with_map = ck.get("kind") == "b"
        self.net = (MapStudent() if self.with_map else StudentNet(pretrained=False)).to(self.device).eval()
        self.net.load_state_dict(ck["model"])
        self.sample = bool(config.get("sample", False))
        self.seed = int(config.get("seed", 0))
        self.reset()

    def reset(self):
        self.frames = deque(maxlen=N_FRAMES)
        self.prev = np.zeros(8, np.float32)
        self.rng = torch.Generator(device=self.device).manual_seed(self.seed) if self.sample else None

    @torch.inference_mode()
    def act(self, rgb):
        frame, hud = split_rgb(rgb)
        self.frames.appendleft(frame)
        frames = list(self.frames) + [self.frames[-1]]*(N_FRAMES-len(self.frames))
        x = torch.as_tensor(np.stack(frames)[None], device=self.device)
        p = torch.as_tensor(self.prev[None], device=self.device)
        logits = (self.net(x, p, torch.as_tensor(hud[None], device=self.device))
                  if self.with_map else self.net(x, p)[0])
        if self.rng is None:
            action = [int(l.argmax(-1).item()) for l in logits[:2]]
        else:
            action = [int(torch.multinomial(l.float().softmax(-1), 1, generator=self.rng).item())
                      for l in logits[:2]]
        action += [0]*6
        self.prev = index_to_prev(action)
        return index_to_action(action)

    def close(self):
        pass
