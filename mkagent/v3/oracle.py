"""Geometry Oracle: privileged Pure-Pursuit + curvature speed control (RESEARCH ONLY, uses true pose).

Each decision: kart location/front/speed and the engine's track node; look-ahead point on the centre line at
ld = clip(ld_k * v + ld_0, ld_min, ld_max) metres; Pure Pursuit steer angle delta = atan(2 L sin(alpha) / ld)
(L = wheel_base, alpha = bearing of the target in the kart frame); command = sign * delta / max_steer_angle.
Speed target v* = sqrt(a_lat / kappa) [default a_lat=1000 = effectively off: measured on zengarden
1 lap: a_lat 14/30/60/1000 -> 50.8/41.3/36.3/32.4 s; the curvature limit only slowed the kart] from the max curvature over the next (v * t_h + 10) m (capped);
accel 1 if v < v*, brake if v > v* + margin. Rescue if speed < 1 m/s for 1.5 s after the start.
No drift / nitro / items (pure control baseline).

Variants:  B  discrete 9 steer bins + accel bins, 30 Hz (action held 2 ticks, like the agent)
           C  continuous steer/accel, 30 Hz
           D  continuous, 60 Hz (diagnostic: decide every tick)

python -m mkagent.v3.oracle calibrate --track fortmagma
python -m mkagent.v3.oracle race --track fortmagma --seed 101 --slot 3 --variant C --out f.json
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np

from ..bench_difficulty import settings_with_difficulty
from ..features import ACCEL_BINS, STEER_BINS
from ..vec_env import make_backend
from . import track_geometry as tg

DEF = dict(ld_k=0.45, ld_0=4.0, ld_min=5.0, ld_max=22.0, a_lat=1000.0, v_cap=40.0, t_h=1.6, margin=3.0, sign=1.0)


class Oracle:
    def __init__(self, g, p=None, discrete=False):
        self.g, self.p, self.discrete = g, {**DEF, **(p or {})}, discrete
        self.stuck = 0.0
        self.t = 0.0

    def act(self, k, dt):
        p, g = self.p, self.g
        loc, front, v = np.asarray(k["location"]), np.asarray(k["front"]), float(k["speed"])
        node = int(k["node"])
        if node < 0 or node >= g.n:
            node = g.localise(loc) or 0
        ld = float(np.clip(p["ld_k"] * abs(v) + p["ld_0"], p["ld_min"], p["ld_max"]))
        tgt, _ = g.lookahead(loc, node, ld)
        x, _, z = tg.to_local(tgt[None], loc, front)[0]
        alpha = math.atan2(x, max(z, 1e-3))
        L = float(k.get("wheel_base") or 1.2)
        delta = math.atan2(2.0 * L * math.sin(alpha), ld)
        steer = float(np.clip(p["sign"] * delta / max(float(k.get("max_steer_angle") or 0.6), 1e-3), -1, 1))
        kappa = g.curvature_ahead(node, horizon=abs(v) * p["t_h"] + 10.0)
        vt = min(p["v_cap"], math.sqrt(p["a_lat"] / max(kappa, 1e-4)))
        accel, brake = (1.0, False) if v < vt else (0.0, v > vt + p["margin"])
        self.t += dt
        self.stuck = self.stuck + dt if (abs(v) < 1.0 and self.t > 3.0) else 0.0   # 3 s grace after GO
        rescue = self.stuck > 1.5
        if rescue:
            self.stuck = 0.0
        if self.discrete:
            steer = float(STEER_BINS[int(np.argmin(np.abs(STEER_BINS - steer)))])
            accel = float(ACCEL_BINS[int(np.argmin(np.abs(ACCEL_BINS - accel)))])
        return dict(steer=steer, acceleration=accel, brake=brake, nitro=False, drift=False, fire=False, rescue=rescue)


def run(track, seed, slot, variant, laps=3, difficulty=3, params=None, max_s=600):
    from stk_agent.config import Participant
    g = tg.load(track)
    orc = Oracle(g, params, discrete=(variant == "B"))
    every = 1 if variant == "D" else 2
    b = make_backend(render=False)
    s = settings_with_difficulty(b.settings, difficulty, track=track, seed=seed, laps=laps, num_karts=8,
                                 max_seconds=max_s)
    b.reset(s, [Participant("me", slot, kind="external", observe=True)])
    act = dict(steer=0.0, acceleration=0.0, brake=False, nitro=False, drift=False, fire=False, rescue=False)
    sp, off, laps_t, last_lap, rescues, tick = [], 0, [], 0, 0, 0
    st = b.step({"me": act}, render=False)["state"]
    while True:
        k = next(x for x in st["karts"] if x["id"] == slot)
        racing = st["phase"] in ("GO_PHASE", "MUSIC_PHASE", "RACE_PHASE")
        if racing and tick % every == 0:
            act = orc.act(k, every / 60.0)
            rescues += int(act["rescue"])
        elif not racing:
            act = dict(act, acceleration=1.0 if st["phase"] == "SET_PHASE" else 0.0)
        if racing:
            sp.append(float(k["speed"])); off += int(not k["is_on_road"])
            if int(k.get("finished_laps", 0)) > last_lap:
                laps_t.append(tick / 60.0); last_lap = int(k["finished_laps"])
        snap = b.step({"me": act}, render=False)
        st, tick = snap["state"], tick + 1
        if all(x["has_finished_race"] for x in st["karts"]) or not snap["running"] or tick > max_s * 60:
            break
    me = next(x for x in st["karts"] if x["id"] == slot)
    bots = [float(x["finish_time"]) for x in st["karts"] if x["id"] != slot and x["has_finished_race"]]
    b.close()
    return dict(track=track, seed=seed, slot=slot, variant=variant, finished=bool(me["has_finished_race"]),
                time=float(me["finish_time"]) if me["has_finished_race"] else None, position=int(me["position"]),
                lap_marks_s=laps_t, mean_speed=float(np.mean(sp)) if sp else 0.0, offroad_frac=off / max(len(sp), 1),
                rescues=rescues, bot_times=sorted(bots), bot_best=min(bots) if bots else None,
                bot_mean=float(np.mean(bots)) if bots else None, params=orc.p)


def calibrate(track):
    """Steer sign: hold steer=+1 for 1.5 s at speed and check which side the kart turns to."""
    from stk_agent.config import Participant
    b = make_backend(render=False)
    s = settings_with_difficulty(b.settings, 3, track=track, seed=1, laps=1, num_karts=1, max_seconds=60)
    b.reset(s, [Participant("me", 0, kind="external", observe=True)])
    go = dict(steer=0.0, acceleration=1.0, brake=False, nitro=False, drift=False, fire=False, rescue=False)
    st = None
    for t in range(60 * 9):                                   # countdown + ~4 s straight
        st = b.step({"me": go}, render=False)["state"]
    k0 = st["karts"][0]
    loc0, f0 = np.asarray(k0["location"]), np.asarray(k0["front"])
    for t in range(90):
        st = b.step({"me": dict(go, steer=1.0)}, render=False)["state"]
    loc1 = np.asarray(st["karts"][0]["location"])
    x, _, z = tg.to_local(loc1[None], loc0, f0)[0]
    b.close()
    print(f"after steer=+1 for 1.5 s: displacement in initial kart frame x(right)={x:+.2f} m, z(fwd)={z:+.2f} m, "
          f"speed {st['karts'][0]['speed']:.1f}")
    print("=> steer +1 turns", "RIGHT (+x): sign=+1" if x > 0 else "LEFT (-x): sign=-1 (to steer toward +x use -1)")
    return 1.0 if x > 0 else -1.0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calibrate", "race"])
    ap.add_argument("--track", default="fortmagma")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--slot", type=int, default=3)
    ap.add_argument("--variant", default="C", choices=["B", "C", "D"])
    ap.add_argument("--params", default="{}")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "calibrate":
        calibrate(a.track)
    else:
        r = run(a.track, a.seed, a.slot, a.variant, params=json.loads(a.params))
        print(json.dumps({k: v for k, v in r.items() if k != "params"}))
        if a.out:
            json.dump(r, open(a.out, "w"), indent=1)
