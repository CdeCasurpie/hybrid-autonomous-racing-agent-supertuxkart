"""Collect (teacher-features, bot-action) pairs from all-bot races, no rendering.

Each worker process runs full races where every kart is driven by STK's built-in AI and
records, at policy rate (every 2 ticks), the feature vector of every kart and the native
controls that AI applied (race.get_kart_action) during the next tick.

python -m mkagent.collect_bots --out /data/mariokar/datasets/bc_bots --races 200 --workers 20
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import random
import time
from pathlib import Path

import numpy as np

TRACKS = ["abyss", "black_forest", "candela_city", "cocoa_temple", "cornfield_crossing", "fortmagma",
          "gran_paradiso_island", "hacienda", "lighthouse", "mines", "minigolf", "olivermath",
          "ravenbridge_mansion", "sandtrack", "scotland", "snowmountain", "snowtuxpeak", "stk_enterprise",
          "volcano_island", "xr591", "zengarden"]
# "mines" segfaults the native engine in all-bot races at every difficulty (verified 2026-11-21).
TRAIN_TRACKS = [t for t in TRACKS if t != "mines"]


def run_race(backend, track, seed, difficulty, num_karts, laps, max_seconds):
    from stk_agent.config import RaceSettings, Participant
    from .features import TrackInfo, kart_features, native_to_index, index_to_prev
    from .bench_difficulty import settings_with_difficulty
    s = settings_with_difficulty(backend.settings, difficulty, track=track, seed=seed, num_karts=num_karts,
                                 laps=laps, max_seconds=max_seconds)
    r = backend.reset(s, [Participant("obs", 0, kind="bot", observe=True)])
    tinfo = TrackInfo(r["track"])
    state = r["snapshot"]["state"]
    prev = {i: np.zeros(8, np.float32) for i in range(num_karts)}
    X, A, S, T = [], [], [], []
    tick = 0
    max_ticks = int(max_seconds * s.tick_hz)
    done = set()
    while tick < max_ticks:
        driving = state["phase"] in ("GO_PHASE", "MUSIC_PHASE", "RACE_PHASE")
        feats = {}
        if driving:
            for k in state["karts"]:
                if not k["has_finished_race"]:
                    feats[k["id"]] = kart_features(state, tinfo, k["id"], prev[k["id"]], num_karts, laps)
        snap = backend.step({}, render=False)
        tick += 1
        if driving:
            for i, f in feats.items():
                a = native_to_index(backend.race.get_kart_action(i))
                X.append(f); A.append(a); S.append(i); T.append(tick)
                prev[i] = index_to_prev(a)
        snap = backend.step({}, render=False)   # second tick of the policy step (action repeat 2)
        tick += 1
        state = snap["state"]
        done = {k["id"] for k in state["karts"] if k["has_finished_race"]}
        if len(done) == num_karts or not snap["running"]:
            break
    final = {k["id"]: (int(k["position"]), bool(k["has_finished_race"]), float(k["finish_time"]))
             for k in state["karts"]}
    if not X:
        return None
    S = np.asarray(S, np.int16)
    return {"obs": np.stack(X).astype(np.float16), "act": np.stack(A).astype(np.int8), "slot": S,
            "tick": np.asarray(T, np.int32),
            "final_pos": np.array([final[i][0] for i in S], np.int8),
            "finished": np.array([final[i][1] for i in S], bool),
            "track": track, "seed": seed, "difficulty": difficulty, "sim_seconds": tick / s.tick_hz}


def make_backend():
    from stk_agent.backend import PySTKBackend
    from stk_agent.config import RaceSettings
    return PySTKBackend(RaceSettings())


def close_backend(backend):
    backend.close()


def run_job(backend, job):
    t0 = time.time()
    out = Path(job.pop("out"))
    res = run_race(backend, **job)
    if res is not None:
        final = out / f"race_{job['seed']:08d}_{job['track']}.npz"
        tmp = out / f".tmp_{final.name}"
        np.savez_compressed(tmp, **res)
        tmp.replace(final)          # atomic: a killed worker never leaves a truncated shard
    return {"samples": 0 if res is None else len(res["obs"]),
            "sim_seconds": 0 if res is None else res["sim_seconds"], "wall": time.time() - t0}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--races", type=int, default=210)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--difficulty", type=int, default=2)
    p.add_argument("--laps", type=int, default=3)
    p.add_argument("--num-karts", type=int, default=8)
    p.add_argument("--max-seconds", type=float, default=420.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-dir", default=None)
    args = p.parse_args()
    from .status import Status
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    run_dir = args.run_dir or str(Path("/data/mariokar/runs") / f"collect_{out.name}")
    st = Status(run_dir, f"collect:{out.name}", total=args.races, unit="races")
    rng = random.Random(args.seed)
    jobs = [{"track": TRAIN_TRACKS[i % len(TRAIN_TRACKS)], "seed": args.seed * 100000 + i,
             "difficulty": args.difficulty, "num_karts": args.num_karts, "laps": args.laps,
             "max_seconds": args.max_seconds} for i in range(args.races)]
    rng.shuffle(jobs)
    done_files = {p.name for p in out.glob("*.npz")}
    jobs = [j for j in jobs if f"race_{j['seed']:08d}_{j['track']}.npz" not in done_files]   # resumable
    from .procpool import RobustPool
    pool = RobustPool(args.workers, "mkagent.collect_bots:make_backend", "mkagent.collect_bots:run_job",
                      "mkagent.collect_bots:close_backend", job_timeout=600.0,
                      log=lambda m: print(m, flush=True))
    races = len(done_files)
    samples = 0
    sim = 0.0
    failures = []
    st.update(races, phase="collecting")
    for job, status, payload in pool.imap([{**j, "out": str(out)} for j in jobs]):
        if status == "ok":
            races += 1; samples += payload["samples"]; sim += payload["sim_seconds"]
            st.update(races, samples=samples, sim_hours=sim / 3600, last_track=job["track"], failures=len(failures))
            print(f"[{races}/{args.races}] {job['track']}: {payload['samples']} samples, "
                  f"{payload['sim_seconds']:.0f}s sim in {payload['wall']:.1f}s", flush=True)
        else:
            failures.append({"job": job, "status": status, "info": str(payload)[-300:]})
            print(f"FAIL {status} {job['track']} seed {job['seed']}: {str(payload)[-300:]}", flush=True)
            st.update(failures=len(failures), last_failure=f"{status}:{job['track']}")
    pool.close()
    (Path(run_dir) / "failures.json").write_text(__import__("json").dumps(failures, indent=1))
    st.finish("finished" if not failures else "finished_with_failures", samples=samples, failures=len(failures))


if __name__ == "__main__":
    main()
