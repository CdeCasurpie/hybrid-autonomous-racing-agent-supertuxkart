"""Do built-in bots get faster with difficulty? All-bot 1-lap races, same track/seed per difficulty.

python -m mkagent.bench_difficulty --difficulties 1 2 3 4 --tracks lighthouse zengarden ...
Difficulty > 2 is rejected by stk_agent.RaceSettings validation, so it is injected after construction
(the native RaceConfig accepts it). Nothing in the vendor package is modified.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os

import numpy as np


def settings_with_difficulty(base, difficulty, **changes):
    s = base.updated(difficulty=min(difficulty, 2), **changes)
    object.__setattr__(s, "difficulty", int(difficulty))   # bypass the 0..2 validation
    return s


def one(b, job):
    from stk_agent.config import Participant
    if True:
        s = settings_with_difficulty(b.settings, job["difficulty"], track=job["track"], seed=job["seed"],
                                     laps=1, num_karts=8, max_seconds=400.0)
        b.reset(s, [Participant("obs", 0, kind="bot", observe=True)])
        for _ in range(int(400 * 60)):
            snap = b.step({}, render=False)
            if all(k["has_finished_race"] for k in snap["state"]["karts"]) or not snap["running"]:
                break
        ts = sorted(k["finish_time"] for k in snap["state"]["karts"] if k["has_finished_race"])
        native = b.race.config.difficulty if hasattr(b.race, "config") else None
        return {**job, "times": ts, "native_difficulty": str(native)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--difficulties", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--tracks", nargs="+", default=["lighthouse", "zengarden", "hacienda", "cornfield_crossing",
                                                     "snowmountain", "black_forest"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--workers", type=int, default=20)
    a = ap.parse_args()
    jobs = [{"track": t, "seed": s, "difficulty": d} for t in a.tracks for s in a.seeds for d in a.difficulties]
    from .procpool import RobustPool
    pool = RobustPool(a.workers, "mkagent.collect_bots:make_backend", "mkagent.bench_difficulty:one",
                      "mkagent.collect_bots:close_backend", job_timeout=300)
    res = []
    for job, status, payload in pool.imap(jobs):
        res.append(payload if status == "ok" else {**job, "error": f"{status}: {str(payload)[-200:]}"})
    pool.close()
    errs = [r for r in res if "error" in r]
    print(f"{len(errs)} failed jobs:", json.dumps(errs[:5]))
    for d in a.difficulties:
        rs = [r for r in res if r["difficulty"] == d and "error" not in r]
        win = [r["times"][0] for r in rs if r["times"]]
        mean = [np.mean(r["times"]) for r in rs if r["times"]]
        print(f"difficulty {d}: races {len(rs)}  winner time {np.mean(win):6.1f}s  mean finish {np.mean(mean):6.1f}s  "
              f"native={rs[0]['native_difficulty'] if rs else '?'}")
    for t in a.tracks:
        print(t, "  ".join(f"d{d}: {np.mean([r['times'][0] for r in res if r['track']==t and r['difficulty']==d and r.get('times')]):.1f}"
                         for d in a.difficulties))


if __name__ == "__main__":
    main()
