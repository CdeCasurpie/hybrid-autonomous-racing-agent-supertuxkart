"""Trabajo C: geometric RGB dataset from the student's OWN driving (one race per process).

The policy is the deployed submission Agent (@2170 + guard B): it only sees the 640x360 RGB frame.
Privileged state is read from the SAME engine snapshot that produced the frame, ONLY to compute labels:
  lat   : signed lateral offset (m, + = right) to the route centre line at the kart's projection
  herr  : heading error (rad) kart forward vs centre-line tangent
  wp    : centre-line points 5 / 10 / 20 m ahead of the projection, in the kart frame (x right, z forward), metres
  wp_vis: waypoint inside a +-45 deg forward cone and z > 0 (proxy for "visible" vs hidden curve)
  halfw, speed, yaw_rate, on_road, node, s (arc length), lap
Per decision also: frame (256x144, cv2.INTER_AREA = agent preprocessing), prev action / action indices (8 heads),
agent rescue press, race metadata. One npz per race: race_id, track, seed, slot, karts, difficulty.

python -m mkagent.v3.geo_collect --track fortmagma --seed 7001 --karts 8 --difficulty 3 --submission DIR --out DIR
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

from ..bench_difficulty import settings_with_difficulty
from ..features import native_to_index
from ..student import IMG_H, IMG_W
from ..vec_env import make_backend
from . import track_geometry as tg
from .oracle2 import Path_

WP = (5.0, 10.0, 20.0)


def labels(path, k):
    loc, front = np.asarray(k["location"], float), np.asarray(k["front"], float)
    i = path.project(loc, int(k["node"]))
    h = path.hd[i]
    right = np.array([math.cos(h), -math.sin(h)])
    lat = float(np.dot((loc - path.p[i])[[0, 2]], right))
    f = (front - loc)[[0, 2]]
    herr = float(np.angle(np.exp(1j * (math.atan2(f[0], f[1]) - h))))
    n = len(path.s)
    pts = np.stack([path.p[(i + int(round(d / path.ds))) % n] for d in WP])
    loc_pts = tg.to_local(pts, loc, front)
    wp = loc_pts[:, [0, 2]].astype(np.float32)
    vis = (wp[:, 1] > 0) & (np.abs(np.arctan2(wp[:, 0], np.maximum(wp[:, 1], 1e-3))) < math.radians(45))
    return lat, herr, wp, vis, float(path.halfw[i]), float(path.s[i])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--karts", type=int, default=8)
    ap.add_argument("--slot", type=int, default=3)
    ap.add_argument("--difficulty", type=int, default=3)
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--submission", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--items", action="store_true", help="save nearby world item labels for a diagnostic pilot")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sys.path.append(a.submission)
    import agent as sub_agent
    from stk_agent.config import Participant
    ag = sub_agent.Agent({"checkpoint": os.path.join(a.submission, "weights/student.pt"), "seed": a.seed})
    g = tg.load(a.track)
    path = Path_(g, "main", 1.0)
    slot = a.slot if a.karts > 1 else 0
    b = make_backend(render=True)
    s = settings_with_difficulty(b.settings, a.difficulty, track=a.track, seed=a.seed, laps=a.laps, num_karts=a.karts,
                                 max_seconds=420)
    b.reset(s, [Participant("me", slot, kind="external", observe=True)])
    ag.reset()
    D = {k: [] for k in ("frame", "prev", "act", "lat", "herr", "wp", "wp_vis", "halfw", "s", "speed", "yaw_rate",
                          "on_road", "node", "lap", "rescue", "t", "tick", "location", "front", "rotation", "phase")}
    if a.items:
        D["items_json"] = []
    act = dict(steer=0.0, acceleration=0.0, brake=False, nitro=False, drift=False, fire=False, rescue=False)
    snap, tick = b.step({"me": act}, render=True), 0
    while True:
        st = snap["state"]
        k = next(x for x in st["karts"] if x["id"] == slot)
        if k["has_finished_race"] or not snap["running"]:
            break
        if tick % 2 == 0 and "me" in snap.get("rgb", {}):
            rgb = snap["rgb"]["me"]
            prev = ag.prev.copy()
            act = ag.act(rgb)
            if st["phase"] in ("GO_PHASE", "MUSIC_PHASE", "RACE_PHASE"):
                lat, herr, wp, vis, hw, sarc = labels(path, k)
                D["frame"].append(cv2.resize(rgb, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA))
                D["prev"].append(prev); D["act"].append(native_to_index(act)); D["lat"].append(lat); D["herr"].append(herr)
                D["wp"].append(wp); D["wp_vis"].append(vis); D["halfw"].append(hw); D["s"].append(sarc)
                D["speed"].append(float(k["speed"])); D["yaw_rate"].append(float(k["angular_velocity"][1]))
                D["on_road"].append(bool(k["is_on_road"])); D["node"].append(int(k["node"]))
                D["lap"].append(int(k.get("finished_laps", 0))); D["rescue"].append(bool(act["rescue"])); D["t"].append(tick / 60)
                D["tick"].append(tick)
                D["location"].append(k["location"])
                D["front"].append(k["front"])
                D["rotation"].append(k["rotation"])
                D["phase"].append(st["phase"])
                if a.items:
                    loc = np.asarray(k["location"])
                    near = []
                    for item in st.get("items", []):
                        xyz = item.get("location")
                        if xyz is not None and np.linalg.norm(np.asarray(xyz) - loc) <= 25:
                            local = tg.to_local(np.asarray([xyz]), loc, np.asarray(k["front"]))[0]
                            near.append({key: np.asarray(val).tolist() for key, val in item.items()}
                                        | {"local_xyz": local.tolist()})
                    D["items_json"].append(json.dumps(near))
        snap = b.step({"me": act}, render=True); tick += 1
        if tick > 420 * 60:
            break
    b.close()
    rid = f"{a.track}_s{a.seed}_k{a.karts}_d{a.difficulty}_slot{slot}_l{a.laps}"
    dest = os.path.join(a.out, rid + ".npz")
    with open(dest, "xb") as f:
        np.savez_compressed(f, **{k: np.asarray(v) for k, v in D.items()}, race_id=rid, episode_id=rid,
                            frame_id=np.arange(len(D["frame"])), track=a.track, seed=a.seed, slot=slot,
                            karts=a.karts, difficulty=a.difficulty, finished=bool(k["has_finished_race"]))
    print(f"{rid}: {len(D['frame'])} samples, finished={bool(k['has_finished_race'])}", flush=True)


if __name__ == "__main__":
    main()
