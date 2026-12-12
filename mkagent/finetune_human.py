"""Fine-tune a teacher on human demonstrations, anchored to its original policy.

loss = CE(net(x_human), a_human) * w(episode) + kl_w * KL(anchor(x) || net(x))
Episodes are weighted by finishing position (better races count more).

python -m mkagent.finetune_human --teacher runs/teacher_F17M.pt --data human_bc.npz --out runs/teacher_FH
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .model import load_teacher
from .status import Status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--kl", type=float, default=0.5, help="weight of the anchor KL to the original teacher")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-pos", type=int, default=8, help="only use episodes finishing at this position or better")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    st = Status(out, f"finetune_human:{out.name}", total=args.epochs, unit="epochs")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = np.load(args.data)
    info = json.loads(Path(args.data).with_suffix(".json").read_text())
    X, A = d["obs"].astype(np.float32), d["act"].astype(np.int64)
    # per-sample weight from the episode's result
    w = np.zeros(len(X), np.float32); i = 0
    for ep in info:
        n = ep["samples"]
        pos = ep.get("position") or 8
        ok = bool(ep.get("finished")) and pos <= args.max_pos
        w[i:i + n] = (1.5 - (pos - 1) / 7.0) if ok else 0.0        # 1st: 1.5 ... 8th: 0.5
        i += n
    keep = w > 0
    X, A, w = X[keep], A[keep], w[keep]
    print(f"{len(X):,} human samples used", flush=True)
    net = load_teacher(args.teacher, dev)
    anchor = copy.deepcopy(net).eval()
    for p in anchor.parameters():
        p.requires_grad_(False)
    net.z_noise = 0.0
    opt = torch.optim.AdamW(list(net.encoder.parameters()) + list(net.head.parameters()), lr=args.lr, weight_decay=1e-5)
    Xt, At, Wt = torch.from_numpy(X).to(dev), torch.from_numpy(A).to(dev), torch.from_numpy(w).to(dev)
    # hold out 10% for monitoring imitation accuracy
    perm0 = torch.randperm(len(Xt), device=dev); nval = len(Xt) // 10
    val, tr = perm0[:nval], perm0[nval:]
    with torch.no_grad():
        lg, _ = anchor.logits(Xt[val])
        base_acc = [float((l.argmax(-1) == At[val, k]).float().mean()) for k, l in enumerate(lg)]
    print("anchor (F) agreement with human on val: steer %.3f accel %.3f nitro %.3f drift %.3f" %
          (base_acc[0], base_acc[1], base_acc[3], base_acc[4]), flush=True)
    for ep in range(args.epochs):
        net.train()
        p = tr[torch.randperm(len(tr), device=dev)]
        tot = 0.0
        for s in range(0, len(p), 4096):
            idx = p[s:s + 4096]
            logits, _ = net.logits(Xt[idx])
            ce = sum((F.cross_entropy(l, At[idx, k], reduction="none") * Wt[idx]).mean() for k, l in enumerate(logits))
            with torch.no_grad():
                al, _ = anchor.logits(Xt[idx])
            kl = sum(F.kl_div(F.log_softmax(l, -1), F.log_softmax(a, -1), log_target=True, reduction="batchmean")
                     for l, a in zip(logits, al))
            loss = ce + args.kl * kl
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += loss.item()
        net.eval()
        with torch.no_grad():
            lg, _ = net.logits(Xt[val])
            acc = [float((l.argmax(-1) == At[val, k]).float().mean()) for k, l in enumerate(lg)]
        print(f"epoch {ep + 1}: loss {tot / max(1, len(p) // 4096):.4f} val agreement steer {acc[0]:.3f} accel {acc[1]:.3f} "
              f"nitro {acc[3]:.3f} drift {acc[4]:.3f}", flush=True)
        st.update(ep + 1, loss=tot, acc_steer=acc[0], acc_drift=acc[4], acc_nitro=acc[3])
    torch.save(net.checkpoint(source=args.teacher, human_data=args.data, kl=args.kl), out / "teacher.pt")
    st.finish()


if __name__ == "__main__":
    main()
