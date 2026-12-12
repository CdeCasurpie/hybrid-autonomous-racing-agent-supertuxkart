"""Four-arm diagnostic; C/D differ only in the local waypoint provider."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

from . import track_geometry as tg
from .geo_collect import WP, labels
from .oracle2 import DEF, Oracle2, Path_
from ..bench_difficulty import settings_with_difficulty
from ..vec_env import make_backend

FROZEN = dict(a_lat=28, line_k=.5, nitro=True)
RACING = ("GO_PHASE", "MUSIC_PHASE", "RACE_PHASE")


class LocalControl:
    def __init__(self):
        self.stuck = self.t = 0.

    def act(self, wp, *, speed, wheel_base, max_steer_angle, energy, dt):
        p = {**DEF, **FROZEN}
        ld = np.clip(p["ld_k"] * abs(speed) + p["ld_0"], WP[0], WP[-1])
        x, z = [np.interp(ld, WP, col) for col in wp.T]
        alpha = math.atan2(x, max(z, 1e-3))
        steer = np.clip(p["sign"] * math.atan2(2 * wheel_base * math.sin(alpha), ld)
                        / max(max_steer_angle, 1e-3), -1, 1)
        u, v = wp[1] - wp[0], wp[2] - wp[1]
        denom = np.linalg.norm(u) * np.linalg.norm(v) * np.linalg.norm(u + v)
        kap = 2 * abs(u[0] * v[1] - u[1] * v[0]) / max(denom, 1e-6)
        vc = min(60., math.sqrt(p["a_lat"] / max(kap, 1e-4)))
        # Three-point curvature centred at WP10; no geometry beyond WP20.
        vs = min(60., math.sqrt(vc ** 2 + 2 * p["a_brake"] * WP[1]))
        self.t += dt
        self.stuck = self.stuck + dt if abs(speed) < 1 and self.t > 3 else 0.
        rescue = self.stuck > 1.5
        if rescue:
            self.stuck = 0.
        return dict(steer=float(steer), acceleration=float(speed < vs), brake=bool(speed > vs + p["margin"]),
                    nitro=bool(energy > .1 and kap < p["nitro_k"]), drift=False, fire=False, rescue=rescue)


class RGBProvider:
    def __init__(self, student, probe):
        import cv2
        import torch
        from torch import nn
        from ..student import StudentNet, IMG_H, IMG_W, N_FRAMES

        self.cv2, self.torch = cv2, torch
        self.size, self.n = (IMG_W, IMG_H), N_FRAMES
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = StudentNet(pretrained=False).to(self.dev).eval()
        self.net.load_state_dict(torch.load(student, map_location="cpu")["model"])
        p = torch.load(probe, map_location="cpu", weights_only=False)
        if len(p["fm"]) != 512:
            raise ValueError("Expected the RGB backbone-only probe")
        self.head = nn.Sequential(nn.Linear(512, 256), nn.SiLU(), nn.Dropout(.1),
                                  nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 16)).to(self.dev).eval()
        self.head.load_state_dict(p["head"])
        self.fm, self.fs, self.mu, self.sd = [torch.as_tensor(p[key], device=self.dev)
                                              for key in ("fm", "fs", "mu", "sd")]
        self.frames = []

    def __call__(self, rgb):
        small = self.cv2.resize(rgb, self.size, interpolation=self.cv2.INTER_AREA)
        self.frames = ([small] + self.frames)[:self.n]
        stack = self.frames + [self.frames[-1]] * (self.n - len(self.frames))
        with self.torch.inference_mode():
            x = self.torch.from_numpy(np.stack(stack)[None]).to(self.dev)
            f = self.net.backbone(self.net.preprocess(x))
            y = self.head((f - self.fm) / self.fs)[0, :8] * self.sd + self.mu
            return y[2:].cpu().numpy().reshape(3, 2)


def student_agent(root):
    m = json.loads((root / "agent.json").read_text())
    spec = importlib.util.spec_from_file_location("diag_student", root / m["entry"])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    config = dict(m["config"])
    config["checkpoint"] = str(root / config["checkpoint"])
    ag = getattr(mod, m["class"])(config)
    ag.reset()
    return ag


def run(a):
    from stk_agent.config import Participant
    arm = a.arm
    render = arm in "AD"
    slot = a.slot if a.karts > 1 else 0
    ag = student_agent(a.student) if arm == "A" else None
    rgb_wp = RGBProvider(a.student / "weights/student.pt", a.probe) if arm == "D" else None
    oracle = Oracle2(tg.load(a.track), p=FROZEN) if arm == "B" else None
    truth = Path_(tg.load(a.track), "main", 1.) if arm == "C" else None
    ctl = LocalControl() if arm in "CD" else None
    metrics_path = Path_(tg.load(a.track), "main", 1.)
    b = make_backend(render=render)
    laps, pose, rescues, off, t0, old_lap = [], [], 0, 0, None, 0
    action = dict(steer=0., acceleration=0., brake=False, nitro=False, drift=False, fire=False, rescue=False)
    try:
        s = settings_with_difficulty(b.settings, 3, track=a.track, seed=a.seed, laps=a.laps,
                                     num_karts=a.karts, max_seconds=a.max_s)
        b.reset(s, [Participant("me", slot, kind="external", observe=True)])
        snap = b.step({"me": action}, render=render)
        for tick in range(a.max_s * 60 + 1):
            st = snap["state"]
            k = next(x for x in st["karts"] if x["id"] == slot)
            active = st["phase"] in RACING
            if active and t0 is None:
                t0, old_lap = tick, max(0, int(k["finished_laps"]))
            if t0 is not None and int(k["finished_laps"]) > old_lap:
                old_lap = int(k["finished_laps"])
                laps.append(float(k["finish_time"]) if k["has_finished_race"] else (tick - t0) / 60)
            if k["has_finished_race"] or not snap["running"]:
                break
            if active:
                off += not k["is_on_road"]
            if tick % 2 == 0:
                if arm == "A":
                    action = ag.act(snap["rgb"]["me"])
                elif not active:
                    action = dict(action, acceleration=float(st["phase"] == "SET_PHASE"))
                    if arm == "D":
                        rgb_wp(snap["rgb"]["me"])
                elif arm == "B":
                    action, _ = oracle.act(k, [o for o in st["karts"] if o["id"] != slot], 2 / 60)
                else:
                    wp = labels(truth, k)[2] if arm == "C" else rgb_wp(snap["rgb"]["me"])
                    action = ctl.act(wp, speed=float(k["speed"]), wheel_base=float(k.get("wheel_base") or 1.2),
                                     max_steer_angle=float(k.get("max_steer_angle") or .6),
                                     energy=float(k.get("energy") or 0), dt=2 / 60)
                if active:
                    rescues += bool(action["rescue"])
                    # Offline lateral scoring only; never returned to the policy.
                    pose.append({key: k[key] for key in ("location", "front", "node")})
            snap = b.step({"me": action}, render=render and tick % 2 == 1)
    finally:
        b.close()
        if ag is not None:
            ag.close()
    finished = bool(k["has_finished_race"])
    if finished and len(laps) < a.laps:
        laps.append(float(k["finish_time"]))
    lat = [abs(labels(metrics_path, row)[0]) for row in pose]
    return dict(arm=arm, track=a.track, seed=a.seed, karts=a.karts, slot=slot, finished=finished,
                time=float(k["finish_time"]) if finished else None, position=int(k["position"]),
                progress=float(k["overall_distance"]), rescue_presses=rescues, offroad_s=off / 60,
                lat_mae_m=float(np.mean(lat)) if lat else None, lap_times=np.diff([0.] + laps).tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=list("ABCD"), required=True)
    p.add_argument("--track", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--karts", type=int, choices=(1, 8), required=True)
    p.add_argument("--slot", type=int, default=3)
    p.add_argument("--laps", type=int, default=3)
    p.add_argument("--max-s", type=int, default=420)
    p.add_argument("--student", type=Path, required=True)
    p.add_argument("--probe", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = run(args)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result), flush=True)
