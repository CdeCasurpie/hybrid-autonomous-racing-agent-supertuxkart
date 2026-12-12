"""Does RL fine-tuning degrade the image-based speed / on-road predictions used by the rescue guard?

Collects frames with the TRUE privileged state (driven by --driver, sampled, sim auto-rescue on so stuck/slow
states appear), then scores every --ckpt on the same frames:
  speed MAE overall and for true speed in [0,5] m/s, on-road accuracy, and the guard's per-frame slow flag
  (pred<2 m/s) vs truth (true<2 m/s): false-slow rate (could trigger a false rescue) and missed-slow rate.

python -m mkagent.aux_check --driver A.pt --ckpts A.pt B.pt C.pt --steps 800
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from .features import index_to_prev
from .student import IMG_H, IMG_W, N_FRAMES, StudentNet
from .vec_env import VecRace


def load(path, dev):
    net = StudentNet(pretrained=False).to(dev).eval()
    net.load_state_dict(torch.load(path, map_location=dev)["model"])
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver", required=True)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--difficulty", default="2,3")
    a = ap.parse_args()
    dev = "cuda"
    drv = load(a.driver, dev)
    env = VecRace(a.workers, 1, seed=777, render=True, img_size=(IMG_W, IMG_H), laps_choices=[3],
                  difficulty_choices=[int(x) for x in a.difficulty.split(",")], reward={"auto_rescue_s": 1.5})
    N = env.n
    hist = [[] for _ in range(N)]
    prev = np.zeros((N, 8), np.float32)
    F, P, O = [], [], []
    rgb = env.rgb
    for t in range(a.steps):
        fr = np.empty((N, N_FRAMES, IMG_H, IMG_W, 3), np.uint8)
        for i in range(N):
            hist[i] = ([rgb[i]] + hist[i])[:N_FRAMES]
            fr[i] = np.stack(hist[i] + [hist[i][-1]] * (N_FRAMES - len(hist[i])))
        if t > 150 and t % 2 == 0:                       # skip the countdown, subsample
            v = np.nonzero(env.valid)[0]
            F.append(fr[v]); P.append(prev[v].copy()); O.append(env.obs[v].copy())
        with torch.no_grad():
            lg, _, _ = drv(torch.from_numpy(fr).to(dev), torch.from_numpy(prev).to(dev))
            act = torch.stack([torch.distributions.Categorical(logits=l.float()).sample() for l in lg], -1).cpu().numpy()
        _, valid, _, done, _ = env.step(act)
        rgb = env.rgb
        for i in range(N):
            prev[i] = index_to_prev(act[i])
            if done[i] or not valid[i]:
                hist[i], prev[i] = [], 0
    env.close()
    F, P, O = np.concatenate(F), np.concatenate(P), np.concatenate(O)
    sp, road = O[:, 52] * 30.0, O[:, 58] > 0.5
    print(f"samples {len(F)}  true speed<2: {np.mean(sp < 2):.3f}  off-road: {np.mean(~road):.3f}")
    out = {}
    for c in a.ckpts:
        net = load(c, dev)
        ps, pr = [], []
        with torch.no_grad():
            for s in range(0, len(F), 256):
                _, _, aux = net(torch.from_numpy(F[s:s + 256]).to(dev), torch.from_numpy(P[s:s + 256]).to(dev))
                ps.append(aux[:, 52].float().cpu().numpy() * 30.0); pr.append(aux[:, 58].float().cpu().numpy())
        ps, pr = np.concatenate(ps), np.concatenate(pr)
        low = sp < 5
        slow_t, slow_p = np.abs(sp) < 2, np.abs(ps) < 2
        r = dict(speed_mae=float(np.mean(np.abs(ps - sp))), speed_mae_0_5=float(np.mean(np.abs(ps - sp)[low])),
                 road_acc=float(np.mean((pr > 0.5) == road)),
                 false_slow=float(np.mean(slow_p[~slow_t])), missed_slow=float(np.mean(~slow_p[slow_t])))
        out[c] = r
        print(c.split("/")[-1], {k: round(v, 3) for k, v in r.items()}, flush=True)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
