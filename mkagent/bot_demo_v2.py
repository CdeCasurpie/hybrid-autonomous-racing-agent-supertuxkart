"""Sequential d3-bot demonstrations for selective imitation (v2, time-aligned).

One npz PER RACE (never mixed): the observed kart is a difficulty-3 bot (Participant kind="bot", observe=True).
Per policy step n (2 engine ticks):
  frame[n]   = the bot's own camera rendered after the 2nd tick, resized to the student's 256x144 with
               cv2.INTER_AREA (identical to submission/agent.py preprocessing; stored lossless uint8)
  ctl1[n], ctl2[n] = native controls get_kart_action(slot) read after tick 1 and tick 2 of step n
  meta: race_id, track, seed, slot, frame_id, bot speed
Timing (verified by mkagent/timing_probe.py): get_kart_action after step k returns the control of tick k
(exact echo for an external kart; physics responds in the same tick). Hence ctl1/ctl2[n] were applied BEFORE /
WHILE frame[n] was produced. The label for frame[n] is built at load time from step n+1 (applied after the
image): load_sequences() below. The last frame of a race has no label and is dropped.

python -m mkagent.bot_demo_v2 --tracks fortmagma --seeds 0 --out DIR
Run ONE (track, seed) per process: pystk2 cannot be initialised twice in one process (the 2nd race dies silently).
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np

from .bench_difficulty import settings_with_difficulty
from .features import STEER_BINS, index_to_prev, native_to_index
from .student import IMG_H, IMG_W, N_FRAMES
from .vec_env import make_backend

CTL = ("steer", "acceleration", "brake", "nitro", "drift", "fire", "rescue")


def record(track, seed, out_dir, difficulty=3, laps=3, slot=0, max_s=360):
    from stk_agent.config import Participant
    b = make_backend(render=True)
    s = settings_with_difficulty(b.settings, difficulty, track=track, seed=seed, laps=laps, num_karts=8,
                                 max_seconds=max_s)
    b.reset(s, [Participant("obs", slot, kind="bot", observe=True)])
    F, C1, C2, SP = [], [], [], []
    for _ in range(int(max_s * 30)):
        b.step({}, render=False)
        g1 = b.race.get_kart_action(slot)
        c1 = [float(getattr(g1, k)) for k in CTL]
        snap = b.step({}, render=True)
        g2 = b.race.get_kart_action(slot)
        c2 = [float(getattr(g2, k)) for k in CTL]
        st = snap["state"]
        k0 = next(x for x in st["karts"] if x["id"] == slot)
        if k0["has_finished_race"] or not snap.get("running", True):
            break
        if st["phase"] not in ("GO_PHASE", "MUSIC_PHASE", "RACE_PHASE") or "obs" not in snap.get("rgb", {}):
            continue
        F.append(cv2.resize(snap["rgb"]["obs"], (IMG_W, IMG_H), interpolation=cv2.INTER_AREA))
        C1.append(c1); C2.append(c2); SP.append(float(k0["speed"]))
    b.close()
    rid = f"{track}_s{seed}_k{slot}"
    path = os.path.join(out_dir, rid + ".npz")
    np.savez_compressed(path, frames=np.array(F, np.uint8), ctl1=np.array(C1, np.float32),
                        ctl2=np.array(C2, np.float32), speed=np.array(SP, np.float32),
                        race_id=rid, track=track, seed=seed, slot=slot)
    print(f"{rid}: {len(F)} steps -> {path}", flush=True)
    return path


def _idx(ctl):
    d = {k: v for k, v in zip(CTL, ctl)}
    d["look_back"] = False
    return native_to_index(d)


def load_sequences(paths):
    """Per race -> (stacked frames [n, N_FRAMES, H, W, 3], prev action [n, 8], target idx [n, 8],
    soft steer target [n, 9], start flags). Frame history and prev action never cross race boundaries."""
    out = []
    for p in paths:
        z = np.load(p)
        F, C1, C2 = z["frames"], z["ctl1"], z["ctl2"]
        n = len(F) - 1                                    # last frame has no next step -> no label
        if n <= 0:
            continue
        tgt = np.stack([_idx(C1[i + 1]) for i in range(n)])          # control applied right AFTER frame i
        soft = np.zeros((n, len(STEER_BINS)), np.float32)            # soft steer over both ticks of step i+1
        for i in range(n):
            for c in (C1[i + 1], C2[i + 1]):
                soft[i, int(np.argmin(np.abs(STEER_BINS - c[0])))] += 0.5
        prev = np.zeros((n, 8), np.float32)
        for i in range(1, n):
            prev[i] = index_to_prev(_idx(C1[i]))                      # action applied just before frame i
        stack = np.empty((n, N_FRAMES, *F.shape[1:]), np.uint8)
        for i in range(n):
            hist = [F[max(i - k, 0)] for k in range(N_FRAMES)]       # newest first, padded with the race's 1st
            stack[i] = np.stack(hist)
        start = np.zeros(n, bool); start[0] = True
        out.append(dict(race_id=str(z["race_id"]), track=str(z["track"]), seed=int(z["seed"]), frames=stack,
                        prev=prev, target=tgt, soft_steer=soft, start=start, speed=z["speed"][:n]))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for tr in a.tracks:
        for sd in a.seeds:
            record(tr, 5000 + sd, a.out, laps=a.laps)
