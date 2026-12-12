"""Why do difficulty-3 bots beat us?  Teacher (slot 0, sampled + auto-rescue) vs 7 bots of difficulty D in the SAME
race, per track. Privileged state is used ONLY for diagnosis.

Per kart group (teacher / bots) and track: finish time, mean speed, speed on straights vs curves (|curvature| from the
track-ahead features), drift fraction (pressing drift), nitro fraction, brake fraction, mean |lateral| offset,
off-road fraction, rescues. Bot controls come from race.get_kart_action(i) (what the AI really applied).

python -m mkagent.diag_d3 --teacher runs/teachers_best/m10_curr_5M8.pt --difficulty 3 --laps 1
"""
from __future__ import annotations

import argparse
import collections
import json

import numpy as np
import torch

from .bench_difficulty import settings_with_difficulty
from .collect_bots import TRAIN_TRACKS
from .features import TrackInfo, index_to_action, index_to_prev, kart_features, native_to_index
from .model import load_teacher
from .vec_env import make_backend

CURV = 51


def race(backend, teacher, track, seed, difficulty, laps, max_s=400, no_drift=False, drift_min_curv=0.0):
    from stk_agent.config import Participant
    s = settings_with_difficulty(backend.settings, difficulty, track=track, seed=seed, laps=laps, num_karts=8,
                                 max_seconds=max_s)
    r = backend.reset(s, [Participant("k", 0, kind="external", observe=True)])
    ti, st = TrackInfo(r["track"]), r["snapshot"]["state"]
    prev, act, stuck, resc = np.zeros(8, np.float32), index_to_action([4, 0, 0, 0, 0, 0, 0, 0]), 0.0, 0
    rec = collections.defaultdict(lambda: collections.defaultdict(list))
    for t in range(int(max_s * 60)):
        karts = st["karts"]
        if all(k["has_finished_race"] for k in karts):
            break
        if t % 2 == 0:
            with torch.no_grad():
                lg, _ = teacher.logits(torch.from_numpy(kart_features(st, ti, 0, prev, 8, laps))[None])
            idx = np.array([int(torch.distributions.Categorical(logits=l).sample()) for l in lg])
            k0 = next(k for k in karts if k["id"] == 0)
            racing = st["phase"] in ("GO_PHASE", "MUSIC_PHASE", "RACE_PHASE")
            stuck = stuck + 2 / 60 if racing and abs(k0["speed"]) < 2 and t > 360 else 0.0
            if no_drift:
                idx[4] = 0
            elif drift_min_curv > 0 and abs(kart_features(st, ti, 0, None, 8, laps)[CURV]) < drift_min_curv:
                idx[4] = 0                                      # forbid drifting on (near-)straights
            if stuck >= 1.5:
                idx[6], stuck, resc = 1, 0.0, resc + 1
            prev, act = index_to_prev(idx), index_to_action(idx)
            if t > 400:                                         # after GO
                for k in karts:
                    if k["has_finished_race"]:
                        continue
                    f = kart_features(st, ti, k["id"], None, 8, laps)
                    a = idx if k["id"] == 0 else native_to_index(backend.race.get_kart_action(k["id"]))
                    g = rec[k["id"]]
                    g["speed"].append(k["speed"]); g["curv"].append(abs(f[CURV])); g["lat"].append(abs(f[48]))
                    g["off"].append(not k["is_on_road"]); g["drift"].append(a[4]); g["nitro"].append(a[3])
                    g["brake"].append(a[2]); g["accel"].append(a[1])
        st = backend.step({"k": act}, render=False)["state"]
    out = {}
    for k in st["karts"]:
        g = rec[k["id"]]
        if not g["speed"]:
            continue
        sp, cv = np.array(g["speed"]), np.array(g["curv"])
        segs, run = [], 0                                        # drift segments, in seconds (policy step = 1/30 s)
        for d in g["drift"] + [0]:
            if d:
                run += 1
            elif run:
                segs.append(run / 30.0); run = 0
        segs = np.array(segs) if segs else np.zeros(1)
        hi = cv > np.quantile(cv, 0.75)
        out[k["id"]] = dict(time=float(k["finish_time"]) if k["has_finished_race"] else None,
                            pos=int(k["position"]), speed=float(sp.mean()), speed_straight=float(sp[~hi].mean()),
                            speed_curve=float(sp[hi].mean()), drift=float(np.mean(g["drift"])),
                            nitro=float(np.mean(g["nitro"])), brake=float(np.mean(g["brake"])),
                            lat=float(np.mean(g["lat"])), off=float(np.mean(g["off"])),
                            seg=float(segs.mean()), seg_ge1=float(np.mean(segs >= 1.0)), seg_n=float(len(segs)))
    out[0]["rescues"] = resc
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--difficulty", type=int, default=3)
    ap.add_argument("--laps", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--tracks", nargs="+", default=TRAIN_TRACKS)
    ap.add_argument("--no-drift", action="store_true")
    ap.add_argument("--drift-min-curv", type=float, default=0.0)
    ap.add_argument("--out", default="diag_d3_rows.json")
    a = ap.parse_args()
    torch.set_num_threads(2)
    teacher = load_teacher(a.teacher, "cpu").eval()
    b = make_backend(render=False)
    keys = ("speed", "speed_straight", "speed_curve", "drift", "nitro", "brake", "lat", "off", "seg", "seg_ge1", "seg_n")
    allrows = []
    for tr in a.tracks:
        for sd in range(a.seeds):
            o = race(b, teacher, tr, 500 + sd, a.difficulty, a.laps, no_drift=a.no_drift, drift_min_curv=a.drift_min_curv)
            T = o[0]
            B = [v for k, v in o.items() if k != 0]
            bm = {k: float(np.mean([x[k] for x in B])) for k in keys}
            bt = [x["time"] for x in B if x["time"]]
            row = dict(track=tr, t_time=T["time"], t_pos=T["pos"], bot_time=float(np.mean(bt)) if bt else None,
                       bot_best=float(min(bt)) if bt else None, t_resc=T["rescues"],
                       **{f"t_{k}": T[k] for k in keys}, **{f"b_{k}": bm[k] for k in keys})
            allrows.append(row)
            print(f"{tr:20s} pos {T['pos']}  time T {T['time'] or 0:6.1f} / bot-mean {row['bot_time'] or 0:6.1f} "
                  f"best {row['bot_best'] or 0:6.1f} | speed T {T['speed']:5.2f} B {bm['speed']:5.2f} | "
                  f"curve T {T['speed_curve']:5.2f} B {bm['speed_curve']:5.2f} | straight T {T['speed_straight']:5.2f} "
                  f"B {bm['speed_straight']:5.2f} | drift T {T['drift']:.2f} B {bm['drift']:.2f} | nitro T {T['nitro']:.3f} "
                  f"B {bm['nitro']:.3f} | brake T {T['brake']:.2f} B {bm['brake']:.2f} | lat T {T['lat']:.2f} "
                  f"B {bm['lat']:.2f} | off T {T['off']:.2f} B {bm['off']:.2f} | resc {T['rescues']}", flush=True)
    k = lambda n: np.nanmean([r[n] for r in allrows if r[n] is not None])
    print("MEAN", {n: round(float(k(n)), 3) for n in allrows[0] if n != "track"})
    json.dump(allrows, open(a.out, "w"), indent=1)
    b.close()


if __name__ == "__main__":
    main()
