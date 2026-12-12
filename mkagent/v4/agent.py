"""Experimental V4 inference bridge; retains champion sampling and Guard B."""
import importlib.util
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mkagent.v4.model import StudentV4


class Forward(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.state = None
        self.hud = None

    def forward(self, frames, prev):
        g, s, base, aux = self.model.encode(frames, prev)
        if self.state is None:
            self.state = self.model.initial(len(frames), frames.device)
        logits, _, self.state = self.model.step((g, s, base), prev, self.hud, self.state)
        return logits, None, aux


class Agent:
    def __init__(self, config):
        champion = Path(config["champion_dir"]).resolve()
        spec = importlib.util.spec_from_file_location("v4_champion_agent", champion / "agent.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        base_config = {k: v for k,v in config.items() if k not in ("checkpoint", "champion_dir", "hud_box", "spatial")}
        base_config["checkpoint"] = str(champion / "weights/student.pt")
        self.base = module.Agent(base_config)
        self.box = config.get("hud_box")
        if self.box is not None:
            x0, y0, x1, y1 = self.box
            if not (0 <= x0 < x1 <= 640 and 0 <= y0 < y1 <= 360):
                raise ValueError("hud_box must be inside the original 640×360 RGB")
        if config.get("spatial") and not self.box:
            raise ValueError("Spatial memory requires a verified HUD crop and trained localizer")
        model = StudentV4(spatial=config.get("spatial", False))
        model.champion.load_state_dict(self.base.net.state_dict())
        if config.get("checkpoint"):
            model.load_state_dict(torch.load(config["checkpoint"], map_location="cpu", weights_only=True)["model"])
            # Always take the reference weights from the protected package at runtime.
            model.champion.load_state_dict(self.base.net.state_dict())
        self.bridge = Forward(model.to(self.base.device).eval())
        self.base.net = self.bridge

    def reset(self):
        self.base.reset()
        self.bridge.state = None
        self.bridge.hud = None

    def act(self, rgb):
        if self.box:
            x0, y0, x1, y1 = self.box
            self.bridge.hud = torch.as_tensor(np.ascontiguousarray(rgb[y0:y1,x0:x1][None]), device=self.base.device)
        return self.base.act(rgb)

    def close(self):
        self.base.close()
