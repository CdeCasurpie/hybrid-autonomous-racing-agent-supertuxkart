"""Isolated, paired RGB evaluation of the road-safety student."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys


SEEN = ("lighthouse", "scotland", "sunshine-raceway")
VALIDATION = ("sandtrack", "prenzlau-road", "snowtuxpeak")
FINAL_RESERVED = ("zengarden", "hacienda", "lost-chasm", "foggy-bridge")
DRIVING = {"GO_PHASE", "MUSIC_PHASE", "RACE_PHASE"}


def run(job):
    import torch
    from stk_agent.backend import PySTKBackend
    from stk_agent.config import Participant, RaceSettings
    from stk_agent.types import Action
    from .bench_difficulty import settings_with_difficulty
    from .features import TrackInfo
    from .road_student import Agent
    from .vec_env import RewardCfg, progress_step

    torch.set_num_threads(1)
    ego_slot = job["slot"]
    settings = settings_with_difficulty(RaceSettings(
        track=job["track"], seed=job["seed"], num_karts=job["bots"]+1,
        laps=1, max_seconds=job["budget"]+15.), 3)
    native = job["policy"] == "native"
    if native:
        agent = None
    elif job["policy"] == "relay":
        from .minimap_relay import Agent as Relevo
        agent = Relevo(dict(device=job["device"]))
    else:
        agent = Agent(dict(device=job["device"], checkpoint=job["checkpoint"],
                           sample=job["sample"], seed=job["policy_seed"]))
    engine = PySTKBackend(settings)
    neutral = Action().as_dict()
    try:
        participant = (Participant("ego", ego_slot, kind="bot", observe=True, kart="amanda") if native
                       else Participant("ego", ego_slot, kart="amanda"))
        reset = engine.reset(settings, [participant])
        snap = reset["snapshot"]
        length = TrackInfo(reset["track"]).length
        rc = RewardCfg(progress_mode="max")
        clean = progress = 0.
        prev = frontier = None
        green = None
        off = exits = 0
        road_streak = 3
        first_exit = None
        first_exit_sector = None
        sectors, finish = [], {}
        position_at_finish = None
        for i in range(round((job["budget"]+15.)*30)+1):
            state = snap["state"]
            ego = next(k for k in state["karts"] if k["id"] == ego_slot)
            if green is None and state["phase"] in DRIVING:
                green = i
            elapsed = (i-green)/30 if green is not None else 0.
            if green is not None:
                if ego_slot not in finish:
                    dist = float(ego["overall_distance"])
                    delta, frontier = progress_step(rc, frontier, dist if prev is None else prev, dist)
                    prev = dist
                    progress += delta
                    if ego["is_on_road"]:
                        clean += delta
                        road_streak = min(3, road_streak+1)
                    else:
                        off += 1
                        exits += road_streak >= 3
                        road_streak = 0
                        if first_exit is None:
                            first_exit = round(progress, 2)
                            first_exit_sector = min(8, int(progress/max(length, 1)*8)+1)
                    while len(sectors) < 7 and progress >= length*(len(sectors)+1)/8:
                        sectors.append(dict(sector=len(sectors)+1, time_s=round(elapsed, 3),
                                            speed=round(float(ego["speed"]), 2), offroad_s=round(off/30, 3)))
                for k in state["karts"]:
                    slot = k["id"]
                    if slot not in finish and k["has_finished_race"]:
                        finish[slot] = elapsed
                        if slot == ego_slot:
                            position_at_finish = int(k["position"])
                if len(finish) == job["bots"]+1 or elapsed >= job["budget"]:
                    break
            if not snap["running"]:
                break
            if agent is not None:
                action = {"ego": agent.act(snap["rgb"]["ego"]) if ego_slot not in finish else neutral}
            else:
                action = {}
            engine.step(action, render=False)
            snap = engine.step(action, render=agent is not None and ego_slot not in finish)
        t = finish.get(ego_slot)
        rival = min((v for k, v in finish.items() if k != ego_slot), default=None)
        # An unfinished run cannot gain from ending or getting stuck early.
        denom = t if t is not None else job["budget"]
        outcome = ("solo" if not job["bots"] else "dnf" if t is None
                   else "win" if position_at_finish == 1 else "loss")
        return dict(status="ok", finished=t is not None, clean_finish=t is not None and not off,
                    position=position_at_finish, outcome=outcome, time_s=t,
                    gap_to_fastest_rival_s=round(t-rival, 3) if rival is not None and t is not None else None,
                    clean_m=round(clean, 2), clean_m_s=round(clean/max(denom, 1/30), 3),
                    progress_m=round(progress, 2), offroad_s=round(off/30, 3), exits=exits,
                    first_exit_m=first_exit, first_exit_sector=first_exit_sector,
                    sectors=sectors, green_s=green/30 if green is not None else None)
    finally:
        engine.close()
        if agent is not None:
            agent.close()


def execute(job):
    try:
        p = subprocess.run([sys.executable, "-B", "-m", __spec__.name, "--job", json.dumps(job)],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=360)
        for line in reversed(p.stdout.splitlines()):
            if p.returncode == 0 and line.startswith('{"status":'):
                return {**job, **json.loads(line)}
        return dict(job, status="error", exit_code=p.returncode, tail=p.stdout[-1400:])
    except subprocess.TimeoutExpired:
        return dict(job, status="timeout")


def summary(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["policy"], r["sample"], r["domain"], r["bots"])].append(r)
    result = []
    for (policy, sample, domain, bots), attempted in sorted(groups.items()):
        group = [r for r in attempted if r["status"] == "ok"]
        n = len(group)
        km = sum(r["clean_m"] for r in group)/1000
        result.append(dict(policy=policy, sample=sample, domain=domain, bots=bots,
                           valid=n, errors=len(attempted)-n,
                           clean_m_s=statistics.mean(r["clean_m_s"] for r in group) if n else None,
                           finishes=sum(r["finished"] for r in group),
                           clean_finishes=sum(r["clean_finish"] for r in group),
                           wins=sum(r["outcome"] == "win" for r in group),
                           losses=sum(r["outcome"] == "loss" for r in group),
                           dnf=sum(r["outcome"] == "dnf" for r in group),
                           exits_per_km=sum(r["exits"] for r in group)/km if km else None,
                           offroad_s_per_km=sum(r["offroad_s"] for r in group)/km if km else None))
    return result


def paired(rows, left, right):
    def index(policy):
        return {(r["track"], r["seed"], r["bots"], r["slot"]): r for r in rows
                if (r["policy"], r["sample"]) == policy and r["status"] == "ok"}
    a, b = index(left), index(right)
    return [dict(track=key[0], seed=key[1], bots=key[2], slot=key[3],
                 domain=a[key]["domain"], clean_m_s_delta=round(a[key]["clean_m_s"]-b[key]["clean_m_s"], 3),
                 offroad_s_delta=round(a[key]["offroad_s"]-b[key]["offroad_s"], 3),
                 b_finished=a[key]["finished"], reference_finished=b[key]["finished"])
            for key in sorted(a.keys() & b.keys())]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job")
    p.add_argument("--b", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--device", default="cuda")
    p.add_argument("--budget", type=float, default=100.)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    os.environ.pop("DISPLAY", None)
    os.environ.pop("WAYLAND_DISPLAY", None)
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if args.job:
        print(json.dumps(run(json.loads(args.job))), flush=True)
        return
    if not (args.b and args.reference and args.out):
        p.error("provide --b, --reference and --out")
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []

    def job(track, seed, bots, slot, name, sample=False):
        return dict(track=track, seed=seed, bots=bots, slot=slot, policy=name, sample=sample,
                    domain="seen" if track in SEEN else "novel", device=args.device,
                    budget=args.budget, policy_seed=seed+800000,
                    checkpoint=str(args.b if name == "b" else args.reference))

    def stage(name, jobs):
        with (args.out/f"{name}.jsonl").open("x") as f, ThreadPoolExecutor(args.workers) as pool:
            batch = []
            for row in pool.map(execute, jobs):
                print(json.dumps(row), file=f, flush=True)
                print(name, row["track"], row["policy"], row["bots"], row["status"],
                      row.get("outcome", ""), row.get("clean_m_s", ""), flush=True)
                batch.append(row)
            rows.extend(batch)
            return batch

    if args.smoke:
        checks = stage("smoke", [job("lighthouse", 8196, 1, 0, name)
                                 for name in ("b", "2170", "relay", "native")])
        if any(r["status"] != "ok" or r["green_s"] is None for r in checks):
            sys.exit("Smoke failed")
        return
    pilot = stage("pilot", [job(t, 4601+i, bots, 0, "b", sample)
                            for i, t in enumerate(SEEN) for bots in (0, 1)
                            for sample in (False, True)])
    argmax = [r for r in pilot if not r["sample"] and r["status"] == "ok"]
    sampled = [r for r in pilot if r["sample"] and r["status"] == "ok"]
    # Lock one mode globally; no choice based on the main scenario seeds.
    use_sample = (len(sampled) == len(argmax) == 6 and
                  sum(r["finished"] for r in sampled) >= sum(r["finished"] for r in argmax) and
                  sum(r["offroad_s"] for r in sampled) <= sum(r["offroad_s"] for r in argmax) and
                  statistics.mean(r["clean_m_s"] for r in sampled) > 1.02*statistics.mean(
                      r["clean_m_s"] for r in argmax))
    print(f"Locked B sampling: {use_sample}", flush=True)
    main_rows = stage("paired", [job(t, seed, bots, (i+j)%2 if bots else 0, name,
                                   use_sample and name == "b")
                                  for i, t in enumerate(SEEN+VALIDATION)
                                  for j, seed in enumerate((7311, 7319)) for bots in (0, 1)
                                  for name in ("b", "2170", "relay", "native")])
    report = dict(b_sampling=use_sample, final_reserved=FINAL_RESERVED,
                  pilot=summary(pilot), evaluation=summary(main_rows),
                  paired_vs_2170=paired(main_rows, ("b", use_sample), ("2170", False)))
    (args.out/"summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
