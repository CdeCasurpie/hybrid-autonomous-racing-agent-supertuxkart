"""Student-vs-bots diagnosis on the DEPLOYED path: the submission Agent drives from full 640x360 RGB (its own rescue
guard, no simulator auto-rescue); privileged state of ALL karts is logged in parallel ONLY for diagnosis.

Per race and kart group (student / bots): finish time, mean / straight / curve speed (curvature quartile of the
track ahead), valid progress per second, off-road fraction, drift segments (count, mean length, share >=1 s) and the
speed gained in the 1 s after each drift release, nitro press fraction and mean energy (nitro reserve), mean
|lateral|, student rescues (agent-requested), progress lost to rescues. Bot controls via race.get_kart_action().

python -m mkagent.diag_student --ckpt X.pt --submission DIR --difficulty 3 --tracks xr591 ... --seeds 2 --out f.csv
"""
from __future__ import annotations

import argparse
import collections
import csv
import sys

import numpy as np

from .bench_difficulty import settings_with_difficulty
from .collect_bots import TRAIN_TRACKS
from .features import TrackInfo, kart_features, native_to_index
from .vec_env import make_backend

CURV, LAT = 51, 48


def segs_of(flags):
    out, start = [], None
    for t, f in enumerate(list(flags) + [0]):
        if f and start is None:
            start = t
        elif not f and start is not None:
            out.append((start, t)); start = None
    return out


def summarize(g, finish_time):
    sp, cv = np.array(g["speed"]), np.array(g["curv"])
    hi = cv > np.quantile(cv, 0.75)
    segs = segs_of(g["drift"])
    lens = np.array([(e - s) / 30.0 for s, e in segs]) if segs else np.zeros(0)
    gain = [sp[min(e + 30, len(sp) - 1)] - sp[e - 1] for s, e in segs if e - 1 >= 0] if segs else []
    dist = np.array(g["dist"])
    return dict(time=finish_time, speed=sp.mean(), speed_straight=sp[~hi].mean(), speed_curve=sp[hi].mean(),
                progress_per_s=(dist[-1] - dist[0]) / (len(dist) / 30.0) if len(dist) > 1 else 0.0,
                off=float(np.mean(g["off"])), drift=float(np.mean(g["drift"])), drift_n=len(segs),
                drift_len=float(lens.mean()) if len(lens) else 0.0, drift_ge1=float(np.mean(lens >= 1)) if len(lens) else 0.0,
                drift_gain=float(np.mean(gain)) if gain else 0.0, nitro=float(np.mean(g["nitro"])),
                energy=float(np.mean(g["energy"])), lat=float(np.mean(g["lat"])))


def race(backend, agent, track, seed, difficulty, laps, max_s=600):
    from stk_agent.config import Participant
    s = settings_with_difficulty(backend.settings, difficulty, track=track, seed=seed, laps=laps, num_karts=8,
                                 max_seconds=max_s)
    r = backend.reset(s, [Participant("k", 0, kind="external", observe=True)])
    ti, snap = TrackInfo(r["track"]), r["snapshot"]
    agent.reset()
    rec = collections.defaultdict(lambda: collections.defaultdict(list))
    act, rescues, lost = None, 0, 0.0
    for t in range(int(max_s * 60)):
        st = snap["state"]
        if all(k["has_finished_race"] for k in st["karts"]) or not snap.get("running", True):
            break
        if t % 2 == 0:
            if "k" in snap.get("rgb", {}):
                act = agent.act(snap["rgb"]["k"])
            k0 = next(k for k in st["karts"] if k["id"] == 0)
            if act and act.get("rescue") and not k0["has_finished_race"]:
                rescues += 1
                d0 = float(k0["overall_distance"])
            if t > 400:
                for k in st["karts"]:
                    if k["has_finished_race"]:
                        continue
                    f = kart_features(st, ti, k["id"], None, 8, laps)
                    a = native_to_index(act) if k["id"] == 0 else native_to_index(backend.race.get_kart_action(k["id"]))
                    g = rec[k["id"]]
                    g["speed"].append(k["speed"]); g["curv"].append(abs(f[CURV])); g["lat"].append(abs(f[LAT]))
                    g["off"].append(not k["is_on_road"]); g["drift"].append(a[4]); g["nitro"].append(a[3])
                    g["energy"].append(float(k["energy"])); g["dist"].append(float(k["overall_distance"]))
        snap = backend.step({"k": act} if act else {}, render=(t % 2 == 1))
        if rescues and "d0" in locals():
            k0 = next(k for k in snap["state"]["karts"] if k["id"] == 0)
            lost += max(0.0, d0 - float(k0["overall_distance"])); del d0
    out = {}
    for k in snap["state"]["karts"]:
        if rec[k["id"]]["speed"]:
            out[k["id"]] = summarize(rec[k["id"]], float(k["finish_time"]) if k["has_finished_race"] else None)
            out[k["id"]]["pos"] = int(k["position"])
    out[0].update(rescues=rescues, progress_lost=lost)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--submission", required=True)
    ap.add_argument("--difficulty", type=int, default=3)
    ap.add_argument("--laps", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--tracks", nargs="+", default=TRAIN_TRACKS)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.append(a.submission)
    import agent as sub_agent
    agent = sub_agent.Agent({"checkpoint": a.ckpt, "temperature": 1.0, "seed": 0})
    b = make_backend(render=True)
    keys = ("time", "speed", "speed_straight", "speed_curve", "progress_per_s", "off", "drift", "drift_n", "drift_len",
            "drift_ge1", "drift_gain", "nitro", "energy", "lat")
    rows = []
    for tr in a.tracks:
        for sd in range(a.seeds):
            o = race(b, agent, tr, 900 + sd, a.difficulty, a.laps)
            S, B = o[0], [v for k, v in o.items() if k != 0]
            bt = [x["time"] for x in B if x["time"]]
            row = dict(track=tr, seed=900 + sd, s_pos=S["pos"], s_rescues=S["rescues"], s_progress_lost=S["progress_lost"],
                       bot_time_mean=float(np.mean(bt)) if bt else None, bot_time_best=float(min(bt)) if bt else None)
            for k in keys:
                row[f"s_{k}"] = S[k]
                vals = [x[k] for x in B if x[k] is not None]
                row[f"b_{k}"] = float(np.mean(vals)) if vals else None
            rows.append(row)
            print(f"{tr:20s} s{sd} pos {S['pos']} T {S['time'] or 0:6.1f} botmean {row['bot_time_mean'] or 0:6.1f} "
                  f"| V {S['speed']:5.2f}/{row['b_speed']:5.2f} str {S['speed_straight']:5.2f}/{row['b_speed_straight']:5.2f} "
                  f"crv {S['speed_curve']:5.2f}/{row['b_speed_curve']:5.2f} | off {S['off']:.2f}/{row['b_off']:.2f} "
                  f"| drift {S['drift']:.2f}/{row['b_drift']:.2f} len {S['drift_len']:.2f}/{row['b_drift_len']:.2f} "
                  f"gain {S['drift_gain']:+.2f}/{row['b_drift_gain']:+.2f} | nitro {S['nitro']:.3f}/{row['b_nitro']:.3f} "
                  f"| resc {S['rescues']} lost {S['progress_lost']:.0f}m", flush=True)
            with open(a.out, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    b.close()


if __name__ == "__main__":
    main()
