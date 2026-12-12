"""Geometry Oracle v2 (RESEARCH ONLY: true pose + track geometry). Instrumented, route-selectable, physical speed profile.

Route: explicit node sequence ("main" or "alt": at every branch take the non-main successor). The centre line of the
route is resampled every `ds` metres (closed loop). Localisation = engine node mapped onto the route + projection.

Steering: Pure Pursuit on the (optionally offset) path: target = path point `ld` ahead, ld = clip(ld_k*v + ld_0, ld_min,
ld_max); delta = atan(2 L sin(alpha) / ld) with the kart's real wheel_base / max_steer_angle (sign +1, calibrated).
Optional racing line: lateral offset toward the inside of upcoming curves, `line_k` * half-width (bounded by margin).

Speed: curvature kappa(s) from the resampled path (heading change over +-`kwin` m); corner limit v_c(s) = sqrt(a_lat/kappa);
braking anticipation v*(now) = min over the next H metres of sqrt(v_c(s_i)^2 + 2 a_brake d_i). accel 1 if v < v* else 0;
brake if v > v* + margin.  Drift (optional, `drift`): hold drift while |steer| > drift_steer and v > drift_v.
Nitro (optional, `nitro`): press when energy > 0 and the next nitro_len metres are straight (kappa < nitro_k).

Rescue (v < 1 m/s for 1.5 s, 3 s grace after GO) with a classified cause:
  traffic = another kart within 4 m;  wall = off-road or |lateral| > half-width - 0.5;  control = otherwise.
Per-step log (every decision): t, lap, node, s, x, z, y, v, lateral, heading error, kappa ahead, v*, steer, accel, brake,
drift, nitro, on_road, nearest kart distance, rescue cause.

python -m mkagent.v3.oracle2 --track fortmagma --route main --karts 1 --seed 9101 --out f.json
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np

from ..bench_difficulty import settings_with_difficulty
from ..vec_env import make_backend
from . import track_geometry as tg

DEF = dict(ld_k=0.45, ld_0=4.0, ld_min=5.0, ld_max=22.0, a_lat=14.0, a_brake=14.0, H=60.0, margin=2.0, kwin=6.0,
           ds=2.0, line_k=0.0, line_margin=1.2, drift=False, drift_steer=0.55, drift_v=12.0,
           nitro=False, nitro_len=50.0, nitro_k=0.02, sign=1.0, every=2)


class Path_:
    def __init__(self, g, route, ds):
        seq = g.route(0) if route == "main" else g.route(0, {b: [s for s in g.succ[b] if s != b + 1][0] for b in g.branches()})
        self.seq = seq
        pts, cum = g.route_points(seq)
        pts = np.concatenate([pts, pts[:1]]); L = cum[-1] + np.linalg.norm(pts[-1] - pts[-2])
        cum = np.concatenate([cum, [L]])
        self.L = float(L)
        n = int(L / ds)
        self.s = np.arange(n) * (L / n)
        self.p = np.stack([np.interp(self.s, cum, pts[:, k]) for k in range(3)], -1)        # (n, 3)
        w_nodes = np.concatenate([g.width[seq], g.width[seq[:1]]])
        self.halfw = 0.5 * np.interp(self.s, cum[:len(w_nodes)], w_nodes)
        d = np.roll(self.p, -1, 0) - self.p
        self.hd = np.arctan2(d[:, 0], d[:, 2])                                              # heading (x over z)
        self.node_s = {node: cum[k] for k, node in enumerate(seq)}
        self.ds = L / n

    def kappa(self, kwin):
        k = int(max(1, round(kwin / self.ds)))
        dh = np.angle(np.exp(1j * (np.roll(self.hd, -k) - np.roll(self.hd, k))))
        return np.abs(dh) / (2 * k * self.ds), dh                                           # |curv|, signed turn

    def project(self, pos, node):
        """Arc length of `pos` near the route segment of `node` (falls back to nearest path point)."""
        s0 = self.node_s.get(node)
        idx = np.arange(len(self.s)) if s0 is None else \
            (np.arange(int(s0 / self.ds) - 10, int(s0 / self.ds) + 25) % len(self.s))
        d = np.linalg.norm(self.p[idx][:, [0, 2]] - np.asarray(pos)[[0, 2]], axis=-1) + \
            2.0 * np.abs(self.p[idx][:, 1] - pos[1])
        return int(idx[int(np.argmin(d))])


class Oracle2:
    def __init__(self, g, route="main", p=None):
        self.p = {**DEF, **(p or {})}
        self.path = Path_(g, route, self.p["ds"])
        self.kap, self.turn = self.path.kappa(self.p["kwin"])
        n = len(self.path.s)
        # racing-line offset: toward the inside of the curve ahead (sign of the turn), bounded by the half-width
        off = np.zeros(n)
        if self.p["line_k"] > 0:
            lead = int(15 / self.path.ds)
            for i in range(n):
                t = self.turn[(i + lead) % n]
                off[i] = np.clip(self.p["line_k"] * np.sign(t) * min(1.0, abs(t) / 0.5), -1, 1) * \
                    max(0.0, self.path.halfw[i] - self.p["line_margin"])
            off = np.convolve(np.concatenate([off[-20:], off, off[:20]]), np.ones(21) / 21, "same")[20:-20]
        self.off = off
        vc = np.sqrt(self.p["a_lat"] / np.maximum(self.kap, 1e-4))
        self.vc = np.minimum(vc, 60.0)
        self.stuck, self.t = 0.0, 0.0

    def target_point(self, i, ld):
        n = len(self.path.s)
        j = (i + int(round(ld / self.path.ds))) % n
        h = self.path.hd[j]
        right = np.array([math.cos(h), 0.0, -math.sin(h)])        # right of heading (x over z), y up
        return self.path.p[j] + self.off[j] * right

    def vstar(self, i, v):
        n, ds, p = len(self.path.s), self.path.ds, self.p
        k = np.arange(0, int(p["H"] / ds))
        vc = self.vc[(i + k) % n]
        return float(np.min(np.sqrt(vc ** 2 + 2 * p["a_brake"] * k * ds)))

    def act(self, k, others, dt):
        p = self.p
        loc, front, v = np.asarray(k["location"], float), np.asarray(k["front"], float), float(k["speed"])
        i = self.path.project(loc, int(k["node"]))
        ld = float(np.clip(p["ld_k"] * abs(v) + p["ld_0"], p["ld_min"], p["ld_max"]))
        tgt = self.target_point(i, ld)
        x, _, z = tg.to_local(tgt[None], loc, front)[0]
        alpha = math.atan2(x, max(z, 1e-3))
        delta = math.atan2(2.0 * float(k.get("wheel_base") or 1.2) * math.sin(alpha), ld)
        steer = float(np.clip(p["sign"] * delta / max(float(k.get("max_steer_angle") or 0.6), 1e-3), -1, 1))
        vs = self.vstar(i, v)
        accel, brake = (1.0, False) if v < vs else (0.0, v > vs + p["margin"])
        drift = bool(p["drift"] and abs(steer) > p["drift_steer"] and v > p["drift_v"])
        n = len(self.path.s)
        straight = np.all(self.kap[(i + np.arange(int(p["nitro_len"] / self.path.ds))) % n] < p["nitro_k"])
        nitro = bool(p["nitro"] and float(k.get("energy") or 0) > 0.1 and straight)
        # diagnostics
        h = self.path.hd[i]
        right = np.array([math.cos(h), -math.sin(h)])
        lat = float(np.dot((loc - self.path.p[i])[[0, 2]], right))
        f = (front - loc)[[0, 2]]
        herr = float(np.angle(np.exp(1j * (math.atan2(f[0], f[1]) - h))))
        dmin = min((float(np.linalg.norm(np.asarray(o["location"]) - loc)) for o in others), default=99.0)
        self.t += dt
        self.stuck = self.stuck + dt if (abs(v) < 1.0 and self.t > 3.0) else 0.0
        cause = None
        if self.stuck > 1.5:
            self.stuck = 0.0
            cause = "traffic" if dmin < 4.0 else ("wall" if (not k["is_on_road"] or abs(lat) > self.path.halfw[i] - 0.5)
                                                 else "control")
        act = dict(steer=steer, acceleration=accel, brake=brake, nitro=nitro, drift=drift, fire=False,
                   rescue=cause is not None)
        log = dict(s=float(self.path.s[i]), x=float(loc[0]), z=float(loc[2]), y=float(loc[1]), v=v, lat=lat, herr=herr,
                   kappa=float(self.kap[i]), vstar=vs, steer=steer, accel=accel, brake=brake, drift=drift, nitro=nitro,
                   on_road=bool(k["is_on_road"]), dmin=dmin, cause=cause, node=int(k["node"]))
        return act, log


def run(track, seed, slot, route="main", karts=8, laps=3, difficulty=3, params=None, max_s=600, keep_log=True):
    from stk_agent.config import Participant
    g = tg.load(track)
    orc = Oracle2(g, route, params)
    every = int(orc.p["every"])
    b = make_backend(render=False)
    s = settings_with_difficulty(b.settings, difficulty, track=track, seed=seed, laps=laps, num_karts=karts,
                                 max_seconds=max_s)
    b.reset(s, [Participant("me", slot if karts > 1 else 0, kind="external", observe=True)])
    me_id = slot if karts > 1 else 0
    act = dict(steer=0.0, acceleration=0.0, brake=False, nitro=False, drift=False, fire=False, rescue=False)
    log, lap_t, lap, tick = [], [], 0, 0
    snap = b.step({"me": act}, render=False)
    while True:
        st = snap["state"]
        k = next(x for x in st["karts"] if x["id"] == me_id)
        racing = st["phase"] in ("GO_PHASE", "MUSIC_PHASE", "RACE_PHASE")
        if racing and tick % every == 0 and not k["has_finished_race"]:
            act, lg = orc.act(k, [x for x in st["karts"] if x["id"] != me_id], every / 60.0)
            lg.update(t=tick / 60.0, lap=int(k.get("finished_laps", 0)))
            if keep_log:
                log.append(lg)
        elif not racing:
            act = dict(act, acceleration=1.0 if st["phase"] == "SET_PHASE" else 0.0)
        fl = int(k.get("finished_laps", 0))
        if fl > lap:
            lap_t.append(float(k["finish_time"]) if k["has_finished_race"] else tick / 60.0); lap = fl
        snap = b.step({"me": act}, render=False); tick += 1
        if all(x["has_finished_race"] for x in snap["state"]["karts"]) or not snap["running"] or tick > max_s * 60:
            break
    st = snap["state"]
    me = next(x for x in st["karts"] if x["id"] == me_id)
    if me["has_finished_race"] and len(lap_t) < laps:
        lap_t.append(float(me["finish_time"]))
    bots = [float(x["finish_time"]) for x in st["karts"] if x["id"] != me_id and x["has_finished_race"]]
    b.close()
    t0 = [log[0]["t"]] if log else [0.0]
    laps_d = [round(b_ - a_, 2) for a_, b_ in zip(t0 + lap_t[:-1], lap_t)]
    causes = {c: sum(1 for l in log if l["cause"] == c) for c in ("wall", "traffic", "control")}
    return dict(track=track, seed=seed, slot=me_id, route=route, karts=karts, finished=bool(me["has_finished_race"]),
                time=float(me["finish_time"]) if me["has_finished_race"] else None, position=int(me["position"]),
                lap_times=laps_d, mean_speed=float(np.mean([l["v"] for l in log])) if log else 0.0,
                offroad_frac=float(np.mean([not l["on_road"] for l in log])) if log else 0.0,
                rescues=causes, bot_times=sorted(bots), bot_mean=float(np.mean(bots)) if bots else None,
                bot_best=min(bots) if bots else None, params=orc.p, log=log if keep_log else None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="fortmagma")
    ap.add_argument("--route", default="main", choices=["main", "alt"])
    ap.add_argument("--karts", type=int, default=8)
    ap.add_argument("--seed", type=int, default=9101)
    ap.add_argument("--slot", type=int, default=3)
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--params", default="{}")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    r = run(a.track, a.seed, a.slot, a.route, a.karts, a.laps, params=json.loads(a.params))
    print(json.dumps({k: v for k, v in r.items() if k not in ("params", "log", "bot_times")}))
    if a.out:
        json.dump(r, open(a.out, "w"))
