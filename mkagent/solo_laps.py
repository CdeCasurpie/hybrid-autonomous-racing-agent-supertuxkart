"""Solo (no traffic) 1-lap times per track: teacher vs built-in bot at a given difficulty.

python -m mkagent.solo_laps --teacher runs/teachers_best/pbt2_m04_r1.pt --difficulty 3 --seeds 2
Separates "is it slower when driving alone?" from "does it lose against rivals?".
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from .bench_difficulty import settings_with_difficulty
from .collect_bots import TRAIN_TRACKS
from .features import TrackInfo, index_to_action, index_to_prev, kart_features
from .model import load_teacher
from .vec_env import make_backend


def run(backend, track, seed, difficulty, teacher=None, max_s=300, greedy=False):
    from stk_agent.config import Participant
    s = settings_with_difficulty(backend.settings, difficulty, track=track, seed=seed, laps=1, num_karts=1,
                                 max_seconds=max_s)
    kind = "external" if teacher is not None else "bot"
    r = backend.reset(s, [Participant("k", 0, kind=kind, observe=True)])
    ti, state, prev, stuck, resc = TrackInfo(r["track"]), r["snapshot"]["state"], np.zeros(8, np.float32), 0.0, 0
    act = index_to_action([4, 0, 0, 0, 0, 0, 0, 0])
    for t in range(int(max_s * 60)):
        k = state["karts"][0]
        if k["has_finished_race"]:
            return float(k["finish_time"]), resc
        if teacher is not None and t % 2 == 0:
            with torch.no_grad():
                lg, _ = teacher.logits(torch.from_numpy(kart_features(state, ti, 0, prev, 8, 1))[None])
            idx = np.array([int(l.argmax()) if greedy else int(torch.distributions.Categorical(logits=l).sample())
                            for l in lg])
            if state["phase"] in ("GO_PHASE", "MUSIC_PHASE", "RACE_PHASE") and abs(k["speed"]) < 2 and t > 360:
                stuck += 2 / 60
            else:
                stuck = 0
            if stuck >= 1.5:
                idx[6], stuck, resc = 1, 0, resc + 1
            prev, act = index_to_prev(idx), index_to_action(idx)
        state = backend.step({"k": act} if teacher is not None else {}, render=False)["state"]
    return None, resc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--difficulty", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--greedy", action="store_true", help="argmax actions (default: sample, like eval_teacher --sample)")
    a = ap.parse_args()
    torch.set_num_threads(2)
    teacher = load_teacher(a.teacher, "cpu").eval()
    b = make_backend(render=False)
    rows = []
    for track in TRAIN_TRACKS:
        tt, bt, tr = [], [], []
        for sd in range(a.seeds):
            t, rr = run(b, track, 100 + sd, a.difficulty, teacher, greedy=a.greedy)
            bb, _ = run(b, track, 100 + sd, a.difficulty, None)
            tt.append(t); bt.append(bb); tr.append(rr)
        # unfinished runs count as the 300 s cap (no survivorship bias)
        tm = np.mean([x if x else 300.0 for x in tt])
        bm = np.mean([x if x else 300.0 for x in bt])
        nf = sum(x is None for x in tt)
        rows.append((track, tm, bm, np.mean(tr)))
        print(f"{track:22s} teacher {tm:6.1f}s  bot d{a.difficulty} {bm:6.1f}s  ratio {tm / bm:.3f}  rescues {np.mean(tr):.1f}  unfinished {nf}/{a.seeds}", flush=True)
    r = np.array([x[1] / x[2] for x in rows if np.isfinite(x[1]) and np.isfinite(x[2])])
    print(f"MEAN ratio teacher/bot {r.mean():.3f}  MEDIAN {np.median(r):.3f}; teacher faster on {np.sum(r < 1)}/{len(r)} tracks")
    b.close()


if __name__ == "__main__":
    main()
