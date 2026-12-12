"""Repeatable RGB-only trials of a packaged agent against native D2 bots."""
import argparse
import hashlib
import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import signal
from statistics import mean
import subprocess
import sys
import time


def write_json(path, row):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, indent=2)+"\n")
    tmp.replace(path)


def trial(args):
    from stk_agent.agents import AgentWorker
    from stk_agent.backend import PySTKBackend
    from stk_agent.config import Participant, RaceSettings

    settings = RaceSettings(track=args.tracks[0], kart="amanda", seed=args.seeds[0],
                            num_karts=args.bots+1, difficulty=2, laps=1,
                            max_seconds=args.seconds)
    worker = AgentWorker(args.manifest, args.out/"agent.log")
    engine = None
    try:
        engine = PySTKBackend(settings)
        reset = engine.reset(settings, [Participant("ego", 0, kart="amanda")])
        snap = reset["snapshot"]
        worker.reset()
        offroad = rescues = 0
        phases = {"GO_PHASE", "MUSIC_PHASE", "RACE_PHASE"}
        while snap["running"] and snap["sim_time"] < args.seconds:
            k = snap["state"]["karts"][0]
            if k["has_finished_race"]:
                break
            worker.request(snap["rgb"]["ego"])
            action = worker.receive(time.perf_counter()+15.).as_dict()
            rescues += action["rescue"]
            if snap["state"]["phase"] in phases:
                offroad += not k["is_on_road"]
            engine.step({"ego": action}, render=False)
            snap = engine.step({"ego": action}, render=True)
        k = snap["state"]["karts"][0]
        finished = bool(k["has_finished_race"])
        return dict(status="finished" if finished else "dnf", track=settings.track,
                    seed=settings.seed, bots=args.bots, difficulty=2, laps=1,
                    position=int(k["position"]) if finished else None,
                    last_position=int(k["position"]),
                    time_s=float(k["finish_time"]) if finished else None,
                    offroad_frames=int(offroad), rescues=int(rescues),
                    progress_m=float(k["overall_distance"]),
                    rivals=[dict(position=int(k["position"]), finished=bool(k["has_finished_race"]),
                                 time_s=float(k["finish_time"]) if k["has_finished_race"] else None)
                            for k in snap["state"]["karts"][1:]],
                    timing=worker.timing())
    finally:
        worker.close()
        if engine is not None:
            engine.close()


def summarize(rows):
    by_track = defaultdict(list)
    for row in rows:
        by_track[row["track"]].append(row)
    result = {}
    for track, batch in sorted(by_track.items()):
        completed = [r for r in batch if r["status"] in ("finished", "dnf")]
        ranks = [r["position"] for r in completed if r["status"] == "finished"]
        scored = [r["position"] if r["status"] == "finished" else r["bots"]+1 for r in completed]
        result[track] = dict(results=len(batch), finishes=len(ranks),
                             dnfs=len(completed)-len(ranks), errors=len(batch)-len(completed),
                             wins=ranks.count(1), finished_positions=ranks,
                             mean_position=round(mean(scored), 2) if scored else None,
                             mean_finished=round(mean(ranks), 2) if ranks else None)
    return result


def launch(args, track, seed):
    work = args.out/f"{track}-{seed}"
    work.mkdir(exist_ok=True)
    report = work/"result.json"
    if report.exists():
        old = json.loads(report.read_text())
        if old.get("status") in ("finished", "dnf"):
            return old
    (work/"config").mkdir(exist_ok=True)
    env = dict(os.environ, XDG_CONFIG_HOME=str(work/"config"), PYTHONUNBUFFERED="1")
    cmd = [sys.executable, __file__, "--one", "--manifest", str(args.manifest),
           "--tracks", track, "--seeds", str(seed), "--out", str(work),
           "--bots", str(args.bots), "--seconds", str(args.seconds)]
    error = None
    with (work/"engine.log").open("w") as log:
        child = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
        try:
            code = child.wait(timeout=args.wall_limit)
            if code or not report.exists():
                error = f"exit={code}"
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
            error = f"wall timeout {args.wall_limit}s"
    if error:
        row = dict(status="error", track=track, seed=seed, bots=args.bots,
                   error=error, engine_log=str(work/"engine.log"))
        write_json(report, row)
        return row
    return json.loads(report.read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--tracks", nargs="+")
    ap.add_argument("--seeds", nargs="+", type=int, default=[187, 421, 907])
    ap.add_argument("--bots", type=int, default=4, choices=range(1, 8))
    ap.add_argument("--seconds", type=float, default=125.)
    ap.add_argument("--wall-limit", type=float, default=480.)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--one", action="store_true")
    ap.add_argument("--summarize", nargs="+", type=Path)
    args = ap.parse_args()
    if args.summarize:
        reports = sorted(p for d in args.summarize for p in d.glob("*/result.json"))
        print(json.dumps(summarize([json.loads(p.read_text()) for p in reports]), indent=2))
        return
    if args.out is None or args.manifest is None or not args.tracks:
        ap.error("provide --manifest, --tracks and --out")
    args.out, args.manifest = args.out.resolve(), args.manifest.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.one:
        write_json(args.out/"result.json", trial(args))
        return
    runs = [(track, seed) for seed in args.seeds for track in args.tracks]
    write_json(args.out/"plan.json",
               dict(manifest=str(args.manifest), manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                    runs=runs, difficulty=2, bots=args.bots, laps=1, horizon_s=args.seconds))
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(launch, args, track, seed) for track, seed in runs]
        for f in as_completed(futures):
            row = f.result()
            rows.append(row)
            print(json.dumps({k: row.get(k) for k in ("track", "seed", "status", "position", "time_s", "error")}),
                  flush=True)
    write_json(args.out/"summary.json", summarize(rows))


if __name__ == "__main__":
    main()
