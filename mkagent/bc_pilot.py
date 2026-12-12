"""Selective behaviour-cloning pilot: @2170 -> imitate difficulty-3 bot demonstrations (time-aligned, bot_demo_v2).

* init from the protected @2170 checkpoint; backbone + fuse FROZEN (so the aux head that feeds the rescue guard is
  untouched); only to_z + action head are trained, small lr.
* loss = soft-CE(steer, both ticks of the NEXT step) + CE(accel, brake, nitro, drift) + kl_w * KL(base || student)
  on the same frames (base = frozen copy of @2170) to stay close to the working policy.
* train / val split BY RACE (validation seeds never seen in training). Frame stacks are built on the fly inside a
  race (newest first, padded with the race's first frame); prev action = the bot's control applied before the frame.
* reports per-head accuracy of the trained student AND of the untouched @2170 on the validation races (diagnostic
  only: lower imitation loss != better driving; closed-loop evaluation decides).

python -m mkagent.bc_pilot --data DIR --init student_rlv1c_2175.pt --val-seeds 5005 --out runs/bc_pilot
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from .bot_demo_v2 import CTL, _idx
from .features import ACTION_NVEC, STEER_BINS, index_to_prev
from .student import N_FRAMES, StudentNet

HEADS = {"steer": 0, "accel": 1, "brake": 2, "nitro": 3, "drift": 4}


def load_race(path):
    z = np.load(path)
    Fr, C1, C2 = z["frames"], z["ctl1"], z["ctl2"]
    n = len(Fr) - 1
    tgt = np.stack([_idx(C1[i + 1]) for i in range(n)]).astype(np.int64)
    soft = np.zeros((n, len(STEER_BINS)), np.float32)
    for i in range(n):
        for c in (C1[i + 1], C2[i + 1]):
            soft[i, int(np.argmin(np.abs(STEER_BINS - c[0])))] += 0.5
    prev = np.zeros((n, 8), np.float32)
    for i in range(1, n):
        prev[i] = index_to_prev(_idx(C1[i]))
    return dict(frames=Fr, target=tgt, soft=soft, prev=prev, n=n, seed=int(z["seed"]), race=str(z["race_id"]))


def batch(races, ri, ii):
    fr = np.empty((len(ri), N_FRAMES, *races[0]["frames"].shape[1:]), np.uint8)
    for b, (r, i) in enumerate(zip(ri, ii)):
        F_ = races[r]["frames"]
        fr[b] = np.stack([F_[max(i - k, 0)] for k in range(N_FRAMES)])
    tg = np.stack([races[r]["target"][i] for r, i in zip(ri, ii)])
    so = np.stack([races[r]["soft"][i] for r, i in zip(ri, ii)])
    pv = np.stack([races[r]["prev"][i] for r, i in zip(ri, ii)])
    return fr, tg, so, pv


def losses(logits, tg, so):
    l = -(so * F.log_softmax(logits[0].float(), -1)).sum(-1).mean()
    for name, h in HEADS.items():
        if h:
            l = l + F.cross_entropy(logits[h].float(), tg[:, h])
    return l


@torch.no_grad()
def evaluate(net, races, dev, bs=256):
    acc = {k: [] for k in HEADS}
    for r, R in enumerate(races):
        for s in range(0, R["n"], bs):
            ii = list(range(s, min(s + bs, R["n"])))
            fr, tg, so, pv = batch(races, [r] * len(ii), ii)
            lg, _, _ = net(torch.from_numpy(fr).to(dev), torch.from_numpy(pv).to(dev))
            for k, h in HEADS.items():
                acc[k].append((lg[h].argmax(-1).cpu().numpy() == tg[:, h]))
    return {k: float(np.concatenate(v).mean()) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--val-seeds", nargs="+", type=int, default=[5005])
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--kl", type=float, default=0.5, help="weight of KL(base @2170 || student)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda"
    races = [load_race(p) for p in sorted(glob.glob(os.path.join(a.data, "*.npz")))]
    tr = [r for r in races if r["seed"] not in a.val_seeds]
    va = [r for r in races if r["seed"] in a.val_seeds]
    print(f"train races {len(tr)} ({sum(r['n'] for r in tr)} steps), val races {len(va)} ({sum(r['n'] for r in va)} steps)",
          flush=True)
    assert tr and va and not ({r['race'] for r in tr} & {r['race'] for r in va})
    ck = torch.load(a.init, map_location=dev)
    net = StudentNet(pretrained=False).to(dev)
    net.load_state_dict(ck["model"])
    base = copy.deepcopy(net).eval()
    for p in base.parameters():
        p.requires_grad_(False)
    for p in list(net.backbone.parameters()) + list(net.fuse.parameters()) + list(net.aux.parameters()):
        p.requires_grad_(False)
    params = list(net.to_z.parameters()) + list(net.head.parameters())
    opt = torch.optim.Adam(params, lr=a.lr)
    net.eval()                                            # BN frozen (backbone frozen anyway)
    base_acc = evaluate(base, va, dev)
    print("VAL accuracy @2170 (untouched):", {k: round(v, 3) for k, v in base_acc.items()}, flush=True)
    w = np.array([r["n"] for r in tr], float); w /= w.sum()
    rng = np.random.default_rng(0)
    for step in range(1, a.steps + 1):
        ri = rng.choice(len(tr), a.bs, p=w)
        ii = [int(rng.integers(0, tr[r]["n"])) for r in ri]
        fr, tg, so, pv = batch(tr, ri, ii)
        fr_t, pv_t = torch.from_numpy(fr).to(dev), torch.from_numpy(pv).to(dev)
        lg, _, _ = net(fr_t, pv_t)
        loss = losses(lg, torch.from_numpy(tg).to(dev), torch.from_numpy(so).to(dev))
        with torch.no_grad():
            bl, _, _ = base(fr_t, pv_t)
        kl = sum((F.softmax(b_.float(), -1) * (F.log_softmax(b_.float(), -1) - F.log_softmax(s_.float(), -1))).sum(-1).mean()
                 for b_, s_ in zip(bl, lg))
        opt.zero_grad(set_to_none=True); (loss + a.kl * kl).backward(); opt.step()
        if step % 250 == 0 or step == a.steps:
            va_acc = evaluate(net, va, dev)
            print(f"step {step} loss {loss.item():.3f} kl_base {kl.item():.4f} VAL acc " +
                  json.dumps({k: round(v, 3) for k, v in va_acc.items()}), flush=True)
            torch.save({"model": net.state_dict(), "step": step, "val_acc": va_acc, "base_val_acc": base_acc,
                        "args": vars(a)}, os.path.join(a.out, f"bc_{step}.pt"))


if __name__ == "__main__":
    main()
