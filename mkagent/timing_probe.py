"""Which tick does race.get_kart_action(i) describe?

We step one tick at a time (60 Hz) with a d3 bot in slot 0 and, after each step k, record
  a_k  = race.get_kart_action(0)                     (what the call returns right after step k)
  w_k  = yaw angular velocity of kart 0 after step k
  v_k  = speed after step k
Effect of the controls applied DURING tick k shows up as dw_k = w_k - w_{k-1} (and dv_k).
For lags L in -3..+3 we correlate steer a_k with dw_{k+L} and accel with dv_{k+L}.
  peak at L = 0  -> a_k is the control applied during tick k (already executed when we read it)
  peak at L = +1 -> a_k is the control that will be applied during the NEXT tick
From that we derive the label rule for an image rendered after tick t2 of a policy step: the target must be the
control(s) applied in the ticks AFTER the image (t2+1, t2+2).
python -m mkagent.timing_probe --ticks 6000
"""
from __future__ import annotations

import argparse

import numpy as np

from .bench_difficulty import settings_with_difficulty
from .vec_env import make_backend


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticks", type=int, default=6000)
    ap.add_argument("--tracks", nargs="+", default=["fortmagma", "zengarden", "olivermath", "ravenbridge_mansion"])
    a = ap.parse_args()
    from stk_agent.config import Participant
    b = make_backend(render=False)
    S, A, W, V = [], [], [], []
    for n, tr in enumerate(a.tracks):
        s = settings_with_difficulty(b.settings, 3, track=tr, seed=4100 + n, laps=1, num_karts=8, max_seconds=120)
        b.reset(s, [Participant("obs", 0, kind="bot", observe=True)])
        steer, acc, w, v = [], [], [], []
        for k in range(a.ticks // len(a.tracks)):
            snap = b.step({}, render=False)
            st = snap["state"]
            if st["phase"] not in ("GO_PHASE", "MUSIC_PHASE", "RACE_PHASE"):
                continue
            k0 = next(x for x in st["karts"] if x["id"] == 0)
            act = b.race.get_kart_action(0)
            steer.append(act.steer); acc.append(act.acceleration)
            w.append(float(k0["angular_velocity"][1])); v.append(float(k0["speed"]))
        S.append(np.array(steer)); A.append(np.array(acc)); W.append(np.array(w)); V.append(np.array(v))
    b.close()
    print("lag L | corr(steer_k, d_yawrate_{k+L}) | corr(accel_k, d_speed_{k+L})")
    for L in range(-3, 4):
        cs, ca = [], []
        for s_, a_, w_, v_ in zip(S, A, W, V):
            dw, dv = np.diff(w_), np.diff(v_)              # dw[j] = w[j+1]-w[j] = change during tick j+1
            s_k, a_k = s_[1:], a_[1:]                      # align: index j <-> tick j+1
            if L >= 0:
                x1, y1, x2, y2 = s_k[:len(dw) - L], dw[L:], a_k[:len(dv) - L], dv[L:]
            else:
                x1, y1, x2, y2 = s_k[-L:], dw[:L], a_k[-L:], dv[:L]
            cs.append(np.corrcoef(x1, y1)[0, 1]); ca.append(np.corrcoef(x2, y2)[0, 1])
        print(f"  {L:+d}  | {np.nanmean(cs):+.3f} | {np.nanmean(ca):+.3f}")
    print("sign note: STK steer>0 may map to negative yaw rate; compare |corr|.")


def external():
    """Known random inputs on OUR kart: physics lag + does get_kart_action echo the input of the step just taken?"""
    from stk_agent.config import Participant
    rng = np.random.default_rng(0)
    b = make_backend(render=False)
    s = settings_with_difficulty(b.settings, 3, track="lighthouse", seed=11, laps=1, num_karts=2, max_seconds=120)
    b.reset(s, [Participant("me", 0, kind="external", observe=True)])
    U, R, W, V, echo = [], [], [], [], []
    for k in range(4000):
        acc = float(rng.integers(0, 2)); steer = float(rng.choice([-1.0, 0.0, 1.0]))
        act = dict(steer=steer, acceleration=acc, brake=False, nitro=False, drift=False, fire=False, rescue=False)
        snap = b.step({"me": act}, render=False)
        st = snap["state"]
        if st["phase"] not in ("GO_PHASE", "MUSIC_PHASE", "RACE_PHASE"):
            continue
        k0 = next(x for x in st["karts"] if x["id"] == 0)
        g = b.race.get_kart_action(0)
        echo.append(abs(g.steer - steer) < 1e-6 and abs(g.acceleration - acc) < 1e-6)
        U.append(acc); R.append(steer); W.append(float(k0["angular_velocity"][1])); V.append(float(k0["speed"]))
    b.close()
    U, R, W, V = map(np.array, (U, R, W, V))
    dw, dv = np.diff(W), np.diff(V)
    u, r = U[1:], R[1:]
    print(f"EXTERNAL kart: get_kart_action after step k == input sent in step k: {np.mean(echo):.3f}")
    print("lag L | corr(steer_input_k, d_yawrate_{k+L}) | corr(accel_input_k, d_speed_{k+L})")
    for L in range(-1, 4):
        if L >= 0:
            c1 = np.corrcoef(r[:len(dw) - L], dw[L:])[0, 1]; c2 = np.corrcoef(u[:len(dv) - L], dv[L:])[0, 1]
        else:
            c1 = np.corrcoef(r[-L:], dw[:L])[0, 1]; c2 = np.corrcoef(u[-L:], dv[:L])[0, 1]
        print(f"  {L:+d}  | {c1:+.3f} | {c2:+.3f}")


if __name__ == "__main__":
    import sys
    if "--external" in sys.argv:
        external(); sys.exit()
    main()
