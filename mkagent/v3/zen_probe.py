"""Trabajo B: why does the oracle stop on zengarden (nodes ~13, ~27-28)? Diagnosis only, oracle unchanged.

Runs the frozen best Oracle2 config WITH rendering (the kart's own camera). Keeps a 2 s ring buffer of
(RGB frame, full physical state). A STOP EVENT = speed dropped from > 12 m/s to < 3 m/s within 1 s, or a rescue.
For each event we dump: RGB frames (every 3rd decision, 2 s before + 1 s after) as PNG, and a JSON with per-decision
state: location, front, velocity, velocity_lc, angular_velocity, speed, jumping, is_on_road, node, lateral offset,
heading error, oracle action, plus all engine items within 15 m (id, type, location) and other karts within 15 m.

python -m mkagent.v3.zen_probe --track zengarden --seed 9101 --out DIR
"""
from __future__ import annotations

import argparse
import collections
import json
import os

import cv2
import numpy as np

from ..bench_difficulty import settings_with_difficulty
from ..vec_env import make_backend
from . import track_geometry as tg
from .oracle2 import Oracle2

BEST = {"a_lat": 28, "line_k": 0.5, "nitro": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="zengarden")
    ap.add_argument("--seed", type=int, default=9101)
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from stk_agent.config import Participant
    g = tg.load(a.track)
    orc = Oracle2(g, "main", BEST)
    b = make_backend(render=True)
    s = settings_with_difficulty(b.settings, 3, track=a.track, seed=a.seed, laps=a.laps, num_karts=1, max_seconds=400)
    b.reset(s, [Participant("me", 0, kind="external", observe=True)])
    act = dict(steer=0.0, acceleration=0.0, brake=False, nitro=False, drift=False, fire=False, rescue=False)
    ring = collections.deque(maxlen=60)
    post, events, tick = None, [], 0
    snap = b.step({"me": act}, render=True)
    while True:
        st = snap["state"]; k = st["karts"][0]
        racing = st["phase"] in ("GO_PHASE", "MUSIC_PHASE", "RACE_PHASE")
        if racing and tick % 2 == 0 and not k["has_finished_race"]:
            act, lg = orc.act(k, [], 2 / 60.0)
            loc = np.asarray(k["location"])
            items = [dict(id=int(i["id"]), type=str(i["type"]), loc=[float(x) for x in i["location"]],
                          dist=float(np.linalg.norm(np.asarray(i["location"]) - loc)))
                     for i in st.get("items", []) if np.linalg.norm(np.asarray(i["location"]) - loc) < 15]
            rec = dict(t=tick / 60.0, lap=int(k.get("finished_laps", 0)), node=int(k["node"]), speed=float(k["speed"]),
                       loc=[float(x) for x in k["location"]], front=[float(x) for x in k["front"]],
                       vel=[float(x) for x in k["velocity"]], vel_lc=[float(x) for x in (k["velocity_lc"] if k["velocity_lc"] is not None else [0, 0, 0])],
                       angvel=[float(x) for x in k["angular_velocity"]], jumping=bool(k["jumping"]),
                       on_road=bool(k["is_on_road"]), lat=lg["lat"], herr=lg["herr"], kappa=lg["kappa"],
                       action={kk: (float(v) if isinstance(v, (int, float)) else v) for kk, v in act.items()},
                       items_near=items, rescue_cause=lg["cause"])
            img = snap.get("rgb", {}).get("me")
            ring.append((rec, img))
            if post is not None:
                post["after"].append((rec, img))
                if len(post["after"]) >= 30:
                    events.append(post); post = None
            elif len(ring) >= 30:
                v_then = ring[-31][0]["speed"] if len(ring) > 30 else ring[0][0]["speed"]
                if (v_then > 12 and rec["speed"] < 3) or lg["cause"]:
                    post = dict(trigger=rec, before=list(ring), after=[])
        elif not racing:
            act = dict(act, acceleration=1.0 if st["phase"] == "SET_PHASE" else 0.0)
        snap = b.step({"me": act}, render=True); tick += 1
        if snap["state"]["karts"][0]["has_finished_race"] or not snap["running"]:
            break
    b.close()
    summary = []
    for n, e in enumerate(events):
        d = os.path.join(a.out, f"event{n:02d}_node{e['trigger']['node']}_t{e['trigger']['t']:.0f}")
        os.makedirs(d, exist_ok=True)
        seq = e["before"] + e["after"]
        for j, (rec, img) in enumerate(seq):
            if img is not None and j % 3 == 0:
                cv2.imwrite(os.path.join(d, f"f{j:03d}_v{rec['speed']:04.1f}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        json.dump([r for r, _ in seq], open(os.path.join(d, "states.json"), "w"), indent=1)
        tr = e["trigger"]
        summary.append(dict(event=n, node=tr["node"], t=tr["t"], speed=tr["speed"], cause=tr["rescue_cause"],
                            min_item_dist=min([i["dist"] for r, _ in seq for i in r["items_near"]], default=None),
                            item_types=sorted({i["type"] for r, _ in seq for i in r["items_near"]})))
    json.dump(summary, open(os.path.join(a.out, "events.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
