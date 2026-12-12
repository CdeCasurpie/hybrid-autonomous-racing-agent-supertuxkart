"""Competition agent: RGB (360x640x3 uint8, with HUD) -> 7 controls (+ look_back).

Self-contained: needs torch, torchvision, numpy (opencv optional). Loaded by stk_agent.worker, which redirects
print() to stderr; nothing here writes to stdout.

Supports both student versions (chosen from the checkpoint):
  * v1  StudentNet   : 3 stacked frames at 256x144, no memory
  * v2  StudentNetV2 : bigger CNN + GRU memory (checkpoint has "arch" with "gru"); the hidden state is kept across
                       act() calls and reset in reset() (start of each race)
Optional action macros (must match the teacher the student was distilled from):
  drift_hold_steps / nitro_hold_steps: once drift/nitro starts, keep it pressed for N calls.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mkagent.features import index_to_action, index_to_prev  # noqa: E402

try:
    import cv2

    def _resize(rgb, w, h):
        return cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
except ImportError:  # fallback (slightly different interpolation than training)
    def _resize(rgb, w, h):
        t = torch.from_numpy(rgb).permute(2, 0, 1)[None].float()
        t = torch.nn.functional.interpolate(t, size=(h, w), mode="area")
        return t[0].permute(1, 2, 0).round().clamp(0, 255).byte().numpy()


class Agent:
    def __init__(self, config: dict):
        self.device = config.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(config["checkpoint"], map_location=self.device, weights_only=True)
        arch = ck.get("arch") or {}
        self.v2 = "gru" in arch
        if self.v2:
            from mkagent.student2 import StudentNetV2
            self.net = StudentNetV2(arch, pretrained=False)
            self.w, self.h, self.n_frames = arch["img_w"], arch["img_h"], arch["frames"]
        else:
            from mkagent.student import IMG_H, IMG_W, N_FRAMES, StudentNet
            self.net = StudentNet(pretrained=False)
            self.w, self.h, self.n_frames = IMG_W, IMG_H, N_FRAMES
        self.net.load_state_dict(ck["model"])
        self.net.to(self.device).eval()
        # Optional separate RGB-only speed estimator for the rescue guard. RL fine-tuning has no aux supervision,
        # so the policy's own aux head drifts; a distilled student's aux head stays accurate.
        self.guard_net = None
        gp = config.get("guard_checkpoint")
        if gp and not self.v2:
            import os
            if not os.path.isabs(gp):
                gp = os.path.join(os.path.dirname(os.path.abspath(__file__)), gp)
            from mkagent.student import StudentNet as _SN
            self.guard_net = _SN(pretrained=False)
            self.guard_net.load_state_dict(torch.load(gp, map_location=self.device, weights_only=True)["model"])
            self.guard_net.to(self.device).eval()
        self.use_look_back = bool(config.get("look_back", True))
        # Sampling, not argmax: the greedy policy can freeze against a wall (verified with the teacher).
        self.temperature = float(config.get("temperature", 1.0))
        self.drift_hold = int(config.get("drift_hold_steps", 0))
        self.nitro_hold = int(config.get("nitro_hold_steps", 0))
        # Stuck guard: the image barely changes for `stuck_steps` calls -> press rescue.
        self.stuck_diff = float(config.get("stuck_diff", 2.0))       # mean |Δpixel| (0..255) over ~1 s
        self.stuck_steps = int(config.get("stuck_steps", 60))        # 2 s at 30 Hz
        self.warmup_steps = int(config.get("warmup_steps", 300))     # ignore the start countdown (10 s)
        # Speed guard: the student's aux head predicts the teacher features FROM THE IMAGE (index 52 = speed/30).
        # Same rule as the training env's auto-rescue: predicted |speed| < 2 m/s for 1.5 s (45 calls) -> rescue.
        self.speed_guard = bool(config.get("speed_guard", True))
        self.slow_speed = float(config.get("slow_speed", 2.0))
        self.slow_steps = int(config.get("slow_steps", 45))
        # Off-road guard: the aux head's on-road SCORE aux[58] (a regression output, not a probability), image-only.
        # Rescue when the score < offroad_tau for offroad_steps consecutive calls (default 0.5 for 2 s).
        # Catches karts stuck off-road whose predicted speed stays high (measured: 48 s at 0.2 m/s, v_hat 6 m/s).
        self.offroad_guard = bool(config.get("offroad_guard", True))
        self.offroad_tau = float(config.get("offroad_tau", 0.5))
        self.offroad_steps = int(config.get("offroad_steps", 60))
        self.gen = torch.Generator(device=self.device).manual_seed(int(config.get("seed", 0)))
        self.reset()

    def reset(self):
        self.frames = []
        self.prev = np.zeros(8, np.float32)
        self.hidden = None
        self.calls = 0
        self.still = 0
        self.cooldown = 0
        self.history = []
        self.hold = {3: 0, 4: 0}
        self.slow = 0
        self.offroad = 0
        self.guard_log = {"image": 0, "speed": 0, "offroad": 0}

    def _stuck(self, small):
        g = small[::4, ::4].mean(-1)
        self.history = ([g] + self.history)[:31]
        if len(self.history) < 31 or self.calls < self.warmup_steps:
            return False
        diff = float(np.abs(self.history[0] - self.history[-1]).mean())
        self.still = self.still + 1 if diff < self.stuck_diff else 0
        if self.cooldown > 0:
            self.cooldown -= 1
            return False
        if self.still >= self.stuck_steps:
            self.still, self.cooldown = 0, 90
            return True
        return False

    @torch.no_grad()
    def act(self, rgb):
        self.calls += 1
        small = _resize(np.ascontiguousarray(rgb), self.w, self.h)
        self.frames = ([small] + self.frames)[:self.n_frames]
        stack = self.frames + [self.frames[-1]] * (self.n_frames - len(self.frames))
        x = torch.from_numpy(np.stack(stack)[None]).to(self.device)
        p = torch.from_numpy(self.prev[None]).to(self.device)
        if self.v2:
            logits, self.hidden = self.net.step(x, p, self.hidden)
        else:
            logits, _, aux = self.net(x, p)
            if self.guard_net is not None:
                _, _, aux = self.guard_net(x, p)
            self.pred_speed = float(aux[0, 52]) * 30.0
            self.pred_on = float(aux[0, 58])
        if self.temperature <= 0:
            idx = torch.stack([l.argmax(-1) for l in logits], -1)[0]
        else:
            idx = torch.stack([torch.multinomial(torch.softmax(l.float() / self.temperature, -1), 1, generator=self.gen)[:, 0]
                               for l in logits], -1)[0]
        idx = idx.cpu().numpy()
        for col, n in ((4, self.drift_hold), (3, self.nitro_hold)):   # same macro rule as the teacher's env
            if n > 0:
                if self.hold[col] > 0:
                    idx[col] = 1
                    self.hold[col] -= 1
                elif idx[col]:
                    self.hold[col] = n - 1
        rescue = self._stuck(small)
        if rescue:
            self.guard_log["image"] += 1
        if self.speed_guard and not self.v2 and self.calls >= self.warmup_steps:
            self.slow = self.slow + 1 if abs(self.pred_speed) < self.slow_speed else 0
            if self.slow >= self.slow_steps and self.cooldown == 0:
                rescue, self.slow, self.cooldown = True, 0, 90
                self.guard_log["speed"] += 1
            self.offroad = self.offroad + 1 if (self.offroad_guard and self.pred_on < self.offroad_tau) else 0
            if self.offroad >= self.offroad_steps and self.cooldown == 0 and not rescue:
                rescue, self.offroad, self.cooldown = True, 0, 90
                self.guard_log["offroad"] += 1
        if rescue:
            idx[6] = 1                     # rescue
        self.prev = index_to_prev(idx)
        action = index_to_action(idx)
        if not self.use_look_back:
            action["look_back"] = False
        return action

    def close(self):
        pass
