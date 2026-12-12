"""Behavior-clone the built-in bots into the TeacherNet (features -> actions).

python -m mkagent.train_bc --data /data/mariokar/datasets/bc_bots_d2 --out /data/mariokar/runs/teacher_bc
"""
from __future__ import annotations

import argparse
import glob
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .features import ACTION_NVEC
from .model import TeacherNet
from .status import Status


def load(data_dir, val_frac=0.05, seed=0):
    files = sorted(glob.glob(f"{data_dir}/*.npz"))
    rng = np.random.default_rng(seed)
    val_files = set(rng.choice(files, max(1, int(len(files) * val_frac)), replace=False))
    tr, va = ([], []), ([], [])
    for f in files:
        d = np.load(f)
        tgt = va if f in val_files else tr
        tgt[0].append(d["obs"]); tgt[1].append(d["act"])
    cat = lambda x: (np.concatenate(x[0]), np.concatenate(x[1]))
    return cat(tr), cat(va), len(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = ap.parse_args()
    out = Path(args.out)
    st = Status(out, "teacher_bc", unit="epochs", total=args.epochs)
    st.update(0, phase="loading data")
    (Xtr, Atr), (Xva, Ava), nfiles = load(args.data)
    dev = args.device
    Xtr = torch.from_numpy(Xtr).to(dev); Atr = torch.from_numpy(Atr.astype(np.int64)).to(dev)
    Xva = torch.from_numpy(Xva).to(dev); Ava = torch.from_numpy(Ava.astype(np.int64)).to(dev)
    print(f"train {len(Xtr):,} val {len(Xva):,} from {nfiles} races", flush=True)
    net = TeacherNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = len(Xtr) // args.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * steps_per_epoch)
    # Rare binary actions (fire, drift...) get up-weighted a bit; steer/accel plain CE.
    weights = []
    for i, n in enumerate(ACTION_NVEC):
        cnt = torch.bincount(Atr[:, i], minlength=n).float() + 1
        w = (cnt.sum() / cnt) ** 0.3
        weights.append((w / w.mean()).to(dev))
    best = 1e9
    for ep in range(args.epochs):
        net.train()
        perm = torch.randperm(len(Xtr), device=dev)
        t0 = time.time()
        tot = 0.0
        for s in range(steps_per_epoch):
            idx = perm[s * args.batch:(s + 1) * args.batch]
            logits, _ = net.logits(Xtr[idx].float())
            loss = sum(F.cross_entropy(lg, Atr[idx, i], weight=weights[i]) for i, lg in enumerate(logits))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            tot += loss.item()
            if s % 200 == 0:
                st.update(ep, phase=f"epoch {ep + 1}", train_loss=tot / (s + 1), step=f"{s}/{steps_per_epoch}")
        net.eval()
        with torch.no_grad():
            accs, vloss = [], 0.0
            pred_steer = []
            for s in range(0, len(Xva), 65536):
                logits, _ = net.logits(Xva[s:s + 65536].float())
                vloss += sum(F.cross_entropy(lg, Ava[s:s + 65536, i], reduction="sum") for i, lg in enumerate(logits)).item()
                accs.append(torch.stack([(lg.argmax(-1) == Ava[s:s + 65536, i]).float().sum() for i, lg in enumerate(logits)]))
            acc = (torch.stack(accs).sum(0) / len(Xva)).cpu().numpy()
            vloss /= len(Xva)
        msg = dict(train_loss=tot / steps_per_epoch, val_loss=vloss, acc_steer=float(acc[0]), acc_accel=float(acc[1]),
                   acc_drift=float(acc[4]), epoch_s=time.time() - t0)
        print(f"epoch {ep + 1}: " + " ".join(f"{k}={v:.4f}" for k, v in msg.items()), flush=True)
        st.update(ep + 1, **msg)
        if vloss < best:
            best = vloss
            torch.save({"model": net.state_dict(), "epoch": ep + 1, "val_loss": vloss}, out / "teacher_bc.pt")
    st.finish(best_val_loss=best)


if __name__ == "__main__":
    main()
