"""Grow a teacher: distill a small TeacherNet into a wider/deeper one (no rendering), so the big network
starts PPO from the small teacher's skill instead of from scratch.

Round 0: the small teacher drives; round r>0: the big net drives with prob. 0.5 (DAgger). All visited states are
labelled with the small teacher's action distribution; the big net is trained with KL on it.

python -m mkagent.grow_teacher --src runs/pbt/seed_F17M.pt --hidden 1024 --layers 3 --out runs/big_init
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .model import TeacherNet, load_teacher
from .status import Status
from .vec_env import VecRace


def collect(env, small, big, steps, p_big, dev):
    obs_buf, prob_buf = [], []
    obs = env.obs
    n = 0
    while n < steps:
        o = torch.from_numpy(obs).to(dev)
        with torch.no_grad():
            sl, _ = small.logits(o)
            probs = torch.cat([F.softmax(l, -1) for l in sl], -1)
            a_small = torch.stack([torch.distributions.Categorical(logits=l).sample() for l in sl], -1)
            if p_big > 0:
                a_big = big.act(o)
                use_big = (torch.rand(len(o), device=dev) < p_big)[:, None]
                act = torch.where(use_big, a_big, a_small)
            else:
                act = a_small
        v = env.valid
        obs_buf.append(obs[v]); prob_buf.append(probs[torch.from_numpy(v).to(dev)].cpu().numpy())
        n += int(v.sum())
        obs, _, _, _, _ = env.step(act.cpu().numpy())
    return np.concatenate(obs_buf), np.concatenate(prob_buf)


def train(big, X, P, epochs, dev, lr=5e-4, bs=8192):
    opt = torch.optim.AdamW(list(big.encoder.parameters()) + list(big.head.parameters()), lr=lr, weight_decay=1e-5)
    X = torch.from_numpy(X).to(dev); P = torch.from_numpy(P).to(dev)
    splits = big.splits
    big.train()
    for ep in range(epochs):
        perm = torch.randperm(len(X), device=dev)
        tot = 0.0
        for s in range(0, len(X), bs):
            idx = perm[s:s + bs]
            logits, _ = big.logits(X[idx])
            loss, off = 0.0, 0
            for l, n in zip(logits, splits):
                p = P[idx, off:off + n]; off += n
                loss = loss + (p * (torch.log(p + 1e-8) - F.log_softmax(l, -1))).sum(-1).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        yield ep, tot / len(X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--steps-per-round", type=int, default=1_500_000)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=6)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    st = Status(out, f"grow:{out.name}", total=args.rounds, unit="rounds")
    dev = "cuda"
    small = load_teacher(args.src, dev).eval()
    big = TeacherNet(hidden=args.hidden, layers=args.layers).to(dev)
    big.head.load_state_dict(small.head.state_dict())         # same 64->256->actions head
    env = VecRace(args.workers, 4, seed=21, laps_choices=[1, 2, 3], difficulty_choices=[2, 3],
                  reward={"auto_rescue_s": 1.5})
    Xs, Ps = [], []
    try:
        for r in range(args.rounds):
            st.update(r, phase=f"round {r}: collecting")
            t0 = time.time()
            X, P = collect(env, small, big.eval(), args.steps_per_round, 0.0 if r == 0 else 0.5, dev)
            Xs.append(X); Ps.append(P)
            X, P = np.concatenate(Xs), np.concatenate(Ps)
            print(f"round {r}: {len(X):,} samples ({time.time() - t0:.0f}s collect)", flush=True)
            for ep, loss in train(big, X, P, args.epochs, dev):
                st.update(r, phase=f"round {r}: training ep {ep + 1}", kl=loss, samples=len(X))
                print(f"  round {r} epoch {ep + 1}: KL {loss:.4f}", flush=True)
            torch.save(big.checkpoint(source=args.src, round=r), out / "big_teacher.pt")
        st.finish(kl=loss, samples=len(X))
    finally:
        env.close()
    (out / "info.json").write_text(json.dumps({"src": args.src, "arch": big.arch, "samples": len(X), "final_kl": loss}))


if __name__ == "__main__":
    main()
