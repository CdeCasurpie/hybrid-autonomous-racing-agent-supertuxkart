"""Calibrate an RGB-only off-road guard.

Collect: the student (sampled) drives; per policy step and kart we store the student's OWN image-based predictions
(aux[58] = P(on road), aux[52]*30 = speed) and, for calibration ONLY, the privileged truth (is_on_road, speed,
overall_distance). Then:
  * frame metrics of the on-road head on off-road frames (precision / recall / false-alarm rate at several thresholds)
  * offline replay of a guard "rescue if p_on < tau for >= K consecutive calls (cooldown C)" over the recorded
    sequences: triggers inside long off-road episodes (useful), triggers while on road or in short excursions
    (harmful), and a counterfactual of seconds saved (time between trigger and the moment the kart got back on road).

python -m mkagent.offroad_calib collect --ckpt X.pt --tracks ... --difficulty 3 --steps 3000 --out rec.npz
python -m mkagent.offroad_calib calibrate --rec rec.npz
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from .features import index_to_prev
from .student import IMG_H, IMG_W, N_FRAMES, StudentNet
from .vec_env import VecRace


def collect(a):
    dev = "cuda"
    net = StudentNet(pretrained=False).to(dev).eval()
    net.load_state_dict(torch.load(a.ckpt, map_location=dev)["model"])
    env = VecRace(a.workers, 1, seed=4242, render=True, img_size=(IMG_W, IMG_H), laps_choices=[3],
                  difficulty_choices=[a.difficulty], tracks=a.tracks,
                  reward={"auto_rescue_s": 0.0 if a.deploy_guard else 1.5, "stuck_terminate_s": 1e9})
    N = env.n
    slow = np.zeros(N, int); cool = np.zeros(N, int); t_race = np.zeros(N, int)
    hist = [[] for _ in range(N)]
    prev = np.zeros((N, 8), np.float32)
    rec = {k: [] for k in ("p_on", "v_hat", "on", "v", "valid", "done", "ep")}
    ep = np.arange(N)
    nxt = N
    rgb = env.rgb
    for t in range(a.steps):
        fr = np.empty((N, N_FRAMES, IMG_H, IMG_W, 3), np.uint8)
        for i in range(N):
            hist[i] = ([rgb[i]] + hist[i])[:N_FRAMES]
            fr[i] = np.stack(hist[i] + [hist[i][-1]] * (N_FRAMES - len(hist[i])))
        with torch.no_grad():
            lg, _, aux = net(torch.from_numpy(fr).to(dev), torch.from_numpy(prev).to(dev))
            act = torch.stack([torch.distributions.Categorical(logits=l.float()).sample() for l in lg], -1).cpu().numpy()
        obs = env.obs
        if a.deploy_guard:                     # replicate submission/agent.py speed guard on the predicted speed
            vh = aux[:, 52].float().cpu().numpy() * 30
            for i in range(N):
                t_race[i] += 1
                if t_race[i] < 300 or not env.valid[i]:
                    continue
                if cool[i] > 0:
                    cool[i] -= 1
                slow[i] = slow[i] + 1 if abs(vh[i]) < 2.0 else 0
                if slow[i] >= 45 and cool[i] == 0:
                    act[i][6] = 1; slow[i] = 0; cool[i] = 90
        rec["p_on"].append(aux[:, 58].float().cpu().numpy()); rec["v_hat"].append(aux[:, 52].float().cpu().numpy() * 30)
        rec["on"].append(obs[:, 58] > 0.5); rec["v"].append(obs[:, 52] * 30)
        rec["valid"].append(env.valid.copy()); rec["ep"].append(ep.copy())
        _, valid, _, done, _ = env.step(act)
        rec["done"].append(done.copy())
        rgb = env.rgb
        for i in range(N):
            prev[i] = index_to_prev(act[i])
            if done[i] or not valid[i]:
                hist[i], prev[i] = [], 0
                if done[i]:
                    ep[i] = nxt; nxt += 1
                t_race[i] = 0 if (done[i] or not valid[i]) else t_race[i]
    env.close()
    np.savez_compressed(a.out, **{k: np.array(v) for k, v in rec.items()}, tracks=np.array(a.tracks))
    print("saved", a.out, "steps", a.steps, "karts", N)


def runs(mask):
    """[start, end) of True runs in a 1-D bool array."""
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def calibrate(a):
    R = np.load(a.rec)
    p_on, on, valid, ep = R["p_on"], R["on"], R["valid"], R["ep"]
    T, N = p_on.shape
    started = np.zeros_like(valid)
    started[150:] = True                                         # skip countdown
    m = valid & started
    off = ~on
    print(f"frames {m.sum()}  true off-road {off[m].mean():.3f}")
    for th in (0.3, 0.5, 0.7):
        pred_off = (p_on < th)
        tp = (pred_off & off & m).sum(); fp = (pred_off & ~off & m).sum(); fn = (~pred_off & off & m).sum()
        print(f"  head: off if p_on<{th}: precision {tp / max(tp + fp, 1):.3f}  recall {tp / max(tp + fn, 1):.3f}  "
              f"false-alarm rate on-road {fp / max((~off & m).sum(), 1):.4f}")
    # true off-road episodes per kart (30 Hz policy steps)
    eps_long, eps_short = [], []
    for i in range(N):
        for s, e in runs(off[:, i] & m[:, i]):
            (eps_long if (e - s) >= 90 else eps_short).append((i, s, e))
    print(f"true off-road episodes: {len(eps_long)} >=3 s, {len(eps_short)} <3 s;  long ones total "
          f"{sum(e - s for _, s, e in eps_long) / 30:.0f} s")
    v, vh = R["v"], R["v_hat"]
    for (i, s_, e_) in sorted(eps_long, key=lambda x: x[1] - x[2])[:8]:
        print(f"  long off-road ep kart {i} t={s_}..{e_} ({(e_ - s_) / 30:.1f}s): true speed mean {v[s_:e_, i].mean():5.2f} "
              f"(<2 m/s {np.mean(np.abs(v[s_:e_, i]) < 2):.2f})  pred speed mean {vh[s_:e_, i].mean():5.2f}  "
              f"p_on mean {p_on[s_:e_, i].mean():.2f}")
    # reliability of aux[58]: it is a LINEAR output trained by smooth-L1 regression to the 0/1 target, not a probability
    bins = np.array([-np.inf, 0.1, 0.3, 0.5, 0.7, 0.9, np.inf])
    pv, ov = p_on[m], on[m]
    print("reliability of aux[58] (value bin -> fraction truly on road, n):")
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (pv >= lo) & (pv < hi)
        if sel.sum():
            print(f"   [{lo:5.1f},{hi:5.1f})  on-road {ov[sel].mean():.3f}  n={sel.sum()}")
    print(f"   aux[58] range [{pv.min():.2f}, {pv.max():.2f}] (values outside [0,1] => not a probability)")
    # episode-level replay: at most the FIRST trigger per long episode counts; later triggers are not credited
    # (after a real rescue the trajectory changes). Counterfactual seconds are an UPPER BOUND only.
    print("guard tau K(s) | long eps detected / total | median delay (s) | short-excursion triggers | on-road triggers | "
          "UPPER-BOUND s recoverable")
    for tau in (0.3, 0.5, 0.7):
        for K in (30, 60, 90, 150):
            det, delays, short_t, onroad_t, ub = 0, [], 0, 0, 0.0
            for i in range(N):
                cnt = 0
                for t in range(T):
                    if not m[t, i]:
                        cnt = 0; continue
                    cnt = cnt + 1 if p_on[t, i] < tau else 0
                    if cnt == K:                                     # a trigger at time t
                        if on[t, i]:
                            onroad_t += 1
                        elif not any(j == i and s_ <= t < e_ for (j, s_, e_) in eps_long):
                            short_t += 1
                        cnt = 0
                for (j, s_, e_) in eps_long:                         # first trigger inside each long episode
                    if j != i:
                        continue
                    c = 0
                    for t in range(s_, e_):
                        c = c + 1 if p_on[t, i] < tau else 0
                        if c == K:
                            det += 1; delays.append((t - s_) / 30.0); ub += max(0.0, (e_ - t) / 30.0 - 3.0); break
            print(f"      {tau:.1f} {K / 30:4.1f} | {det:3d} / {len(eps_long):3d} | "
                  f"{(np.median(delays) if delays else float('nan')):6.2f} | {short_t:6d} | {onroad_t:6d} | <= {ub:6.0f}")


def calibrate_window(a):
    """Windowed guard: bad = (v_hat < vmax) | (p_on < tau); rescue when the fraction of bad calls in the last W >= f.
    Episode-level: only the FIRST trigger inside each long off-road episode is credited; triggers on road / in short
    excursions are counted as harmful. Also: triggers while TRULY stuck (true speed < 2 for the whole window)."""
    R = np.load(a.rec)
    p_on, on, v, vh, valid = R["p_on"], R["on"], R["v"], R["v_hat"], R["valid"]
    T, N = p_on.shape
    m = valid.copy(); m[:150] = False
    off = ~on
    eps_long = [(i, s_, e_) for i in range(N) for s_, e_ in runs(off[:, i] & m[:, i]) if e_ - s_ >= 90]
    stuck_long = [(i, s_, e_) for i in range(N) for s_, e_ in runs((np.abs(v[:, i]) < 2) & m[:, i]) if e_ - s_ >= 90]
    print(f"long off-road eps {len(eps_long)}, long truly-stuck (v<2 >=3 s) eps {len(stuck_long)}")
    print("tau vmax  W(s)  f   | offroad eps det | stuck eps det | median delay | on-road&moving triggers | triggers total")
    for tau in (0.3, 0.5):
        for W in (60, 90):
            for f in (0.7, 0.85):
                det_o, det_s, delays, harm, tot = set(), set(), [], 0, 0
                for i in range(N):
                    bad = ((np.abs(vh[:, i]) < 2.0) | (p_on[:, i] < tau)) & m[:, i]
                    cs = np.concatenate([[0], np.cumsum(bad)])
                    cool = 0
                    for t in range(W, T):
                        if not m[t, i]:
                            continue
                        if cool:
                            cool -= 1; continue
                        if (cs[t + 1] - cs[t + 1 - W]) / W >= f:
                            tot += 1; cool = 90
                            if on[t, i] and abs(v[t, i]) > 5:
                                harm += 1
                            for (j, s_, e_) in eps_long:
                                if j == i and s_ <= t < e_ and (j, s_) not in det_o:
                                    det_o.add((j, s_)); delays.append((t - s_) / 30)
                            for (j, s_, e_) in stuck_long:
                                if j == i and s_ <= t < e_:
                                    det_s.add((j, s_))
                print(f"{tau:.1f}  2.0  {W / 30:4.1f}  {f:.2f} | {len(det_o):3d}/{len(eps_long):3d} | {len(det_s):3d}/{len(stuck_long):3d} | "
                      f"{(np.median(delays) if delays else float('nan')):5.2f} | {harm:5d} | {tot:5d}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "calibrate", "window"])
    ap.add_argument("--ckpt"); ap.add_argument("--out"); ap.add_argument("--rec")
    ap.add_argument("--tracks", nargs="+", default=None)
    ap.add_argument("--difficulty", type=int, default=3)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--deploy-guard", action="store_true", help="no sim auto-rescue; replicate the predicted-speed guard")
    a = ap.parse_args()
    {"collect": collect, "calibrate": calibrate, "window": calibrate_window}[a.cmd](a)
