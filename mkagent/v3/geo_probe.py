"""Trabajo D: geometry probe on the FROZEN @2170 ResNet-18 features (research only; the submission is untouched).

extract: for each race npz (geo_collect), build contiguous 3-frame stacks (newest first, no cross-race padding),
         run the frozen StudentNet backbone + fuse, save features [512 backbone | 256 fuse] + labels (small npz).
train  : small MLP head (feat 768 -> 256 -> 256 -> 8 means + 8 log-variances, Gaussian NLL) predicting
         lat, herr, wp5 (x,z), wp10 (x,z), wp20 (x,z). Split by race SEED (validation seeds never seen).
         Reports on validation: MAE lat (m), herr (deg), waypoint Euclidean error (m) per distance, split visible/hidden,
         per track, and calibration (fraction of |err| <= 1 sigma; ideal ~0.68). Baselines:
           mean       : training-set mean
           straight   : keep current direction (lat=0, herr=0, wp=(0,d))
           curvature  : constant-curvature arc from the kart's own motion (c = yaw_rate / speed, sign fitted on train)

python -m mkagent.v3.geo_probe extract --data DIR --ckpt student.pt --out feats_DIR
python -m mkagent.v3.geo_probe train --feats DIR1 DIR2 --val-seeds 7201 --out runs/geo_probe
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import torch
import torch.nn as nn

from ..student import N_FRAMES, StudentNet

DIST = np.array([5.0, 10.0, 20.0])
NAMES = ["lat", "herr", "wp5x", "wp5z", "wp10x", "wp10z", "wp20x", "wp20z"]


@torch.no_grad()
def extract(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = StudentNet(pretrained=False).to(dev).eval()
    net.load_state_dict(torch.load(a.ckpt, map_location=dev)["model"])
    os.makedirs(a.out, exist_ok=True)
    for p in sorted(glob.glob(os.path.join(a.data, "*.npz"))):
        out = os.path.join(a.out, os.path.basename(p))
        if os.path.exists(out):
            continue
        z = np.load(p)
        F, prev = z["frame"], z["prev"].astype(np.float32)
        n = len(F)
        # The collector omits pre-GO frames. Do not fabricate those observations
        # or let a stack bridge an omitted decision.
        ticks = np.rint(z["t"] * 60).astype(np.int64)
        idx_all = np.arange(N_FRAMES - 1, n)
        for lag in range(1, N_FRAMES):
            idx_all = idx_all[ticks[idx_all] - ticks[idx_all - lag] == 2 * lag]
        if not len(idx_all):
            raise ValueError(f"No contiguous frame stacks in {p}")
        feats = []
        for s in range(0, len(idx_all), 256):
            idx = idx_all[s:s + 256]
            stack = F[idx[:, None] - np.arange(N_FRAMES)]
            x = net.preprocess(torch.from_numpy(stack).to(dev))
            f = net.backbone(x)
            h = net.fuse(torch.cat([f, torch.from_numpy(prev[idx]).to(dev)], -1))
            feats.append(torch.cat([f, h], -1).cpu().numpy().astype(np.float16))
        Y = np.concatenate([z["lat"][:, None], z["herr"][:, None], z["wp"].reshape(n, 6)], 1).astype(np.float32)
        np.savez_compressed(out, feat=np.concatenate(feats), y=Y[idx_all], vis=z["wp_vis"][idx_all],
                            speed=z["speed"][idx_all], yaw=z["yaw_rate"][idx_all],
                            track=str(z["track"]), seed=int(z["seed"]), race=str(z["race_id"]))
        print("extracted", os.path.basename(p), n, flush=True)


def arc_wp(c, d):
    """Points at arc length d on a constant-curvature arc (kart frame, x right, z fwd); c>0 = curving right."""
    c = np.where(np.abs(c) < 1e-6, 1e-6, c)
    return (1 - np.cos(c * d)) / c, np.sin(c * d) / c


def load(dirs):
    R = []
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, "*.npz"))):
            z = np.load(p)
            R.append(dict(feat=z["feat"].astype(np.float32), y=z["y"], vis=z["vis"], speed=z["speed"], yaw=z["yaw"],
                          track=str(z["track"]), seed=int(z["seed"]), race=str(z["race"])))
    return R


def metrics(pred, y, vis, sig=None):
    e = pred - y
    e[:, 1] = (e[:, 1] + np.pi) % (2 * np.pi) - np.pi
    out = dict(lat_mae=float(np.mean(np.abs(e[:, 0]))), herr_mae_deg=float(np.degrees(np.mean(np.abs(e[:, 1])))))
    for k, d in enumerate((5, 10, 20)):
        we = np.linalg.norm(e[:, 2 + 2 * k:4 + 2 * k], axis=-1)
        out[f"wp{d}_err"] = float(np.mean(we))
        out[f"wp{d}_err_vis"] = float(np.mean(we[vis[:, k]])) if vis[:, k].any() else None
        out[f"wp{d}_err_hidden"] = float(np.mean(we[~vis[:, k]])) if (~vis[:, k]).any() else None
    if sig is not None:
        out["calib_1sigma"] = float(np.mean(np.abs(e) <= sig))
        out["coverage_1sigma_by_target"] = dict(zip(NAMES, (np.abs(e) <= sig).mean(0).tolist()))
    return out


def train(a):
    torch.manual_seed(0)
    R = load(a.feats)
    tr = [r for r in R if r["seed"] not in a.val_seeds]
    va = [r for r in R if r["seed"] in a.val_seeds]
    cat = lambda rs, k: np.concatenate([r[k] for r in rs])
    Xtr, Ytr, Xva, Yva = cat(tr, "feat"), cat(tr, "y"), cat(va, "feat"), cat(va, "y")
    if a.backbone_only:
        Xtr, Xva = Xtr[:, :512], Xva[:, :512]
    print(f"train races {len(tr)} ({len(Xtr)} samples)  val races {len(va)} ({len(Xva)} samples)  "
          f"val seeds {a.val_seeds}", flush=True)
    assert not ({r['race'] for r in tr} & {r['race'] for r in va})
    mu, sd = Ytr.mean(0), Ytr.std(0) + 1e-6
    fm, fs = Xtr.mean(0), Xtr.std(0) + 1e-6
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    head = nn.Sequential(nn.Linear(Xtr.shape[1], 256), nn.SiLU(), nn.Dropout(0.1), nn.Linear(256, 256), nn.SiLU(),
                         nn.Linear(256, 16)).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=1e-4)
    Xt = torch.from_numpy((Xtr - fm) / fs).to(dev); Yt = torch.from_numpy((Ytr - mu) / sd).to(dev)
    Xv = torch.from_numpy((Xva - fm) / fs).to(dev)
    rng = np.random.default_rng(0)
    for step in range(1, a.steps + 1):
        idx = torch.from_numpy(rng.integers(0, len(Xt), a.bs)).to(dev)
        o = head(Xt[idx]); m_, lv = o[:, :8], o[:, 8:].clamp(-6, 4)
        loss = (0.5 * ((m_ - Yt[idx]) ** 2 * torch.exp(-lv) + lv)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 2000 == 0:
            print(f"step {step} nll {loss.item():.3f}", flush=True)
    head.eval()
    with torch.no_grad():
        o = head(Xv).cpu().numpy()
    pred = o[:, :8] * sd + mu
    sig = np.exp(0.5 * np.clip(o[:, 8:], -6, 4)) * sd
    vis = cat(va, "vis")
    res = {"probe": metrics(pred, Yva, vis, sig)}
    res["base_mean"] = metrics(np.repeat(mu[None], len(Yva), 0), Yva, vis)
    straight = np.zeros_like(Yva); straight[:, 3], straight[:, 5], straight[:, 7] = 5.0, 10.0, 20.0
    res["base_straight"] = metrics(straight, Yva, vis)
    # curvature extrapolation from own motion; sign fitted on training data
    best = None
    for sgn in (1.0, -1.0):
        c = sgn * cat(tr, "yaw") / np.maximum(cat(tr, "speed"), 1.0)
        e = 0.0
        for k, d in enumerate(DIST):
            x, z = arc_wp(c, d); e += np.mean(np.hypot(x - Ytr[:, 2 + 2 * k], z - Ytr[:, 3 + 2 * k]))
        best = (e, sgn) if best is None or e < best[0] else best
    c = best[1] * cat(va, "yaw") / np.maximum(cat(va, "speed"), 1.0)
    curv = np.zeros_like(Yva)
    for k, d in enumerate(DIST):
        curv[:, 2 + 2 * k], curv[:, 3 + 2 * k] = arc_wp(c, d)
    res["base_curvature"] = metrics(curv, Yva, vis); res["base_curvature"]["sign"] = best[1]
    # per track (probe vs straight)
    tracks = np.concatenate([[r["track"]] * len(r["y"]) for r in va])
    res["per_track_probe"] = {t: metrics(pred[tracks == t], Yva[tracks == t], vis[tracks == t], sig[tracks == t])
                              for t in sorted(set(tracks))}
    for name, baseline in (("straight", straight), ("curvature", curv)):
        res[f"per_track_{name}"] = {t: metrics(baseline[tracks == t], Yva[tracks == t], vis[tracks == t])
                                    for t in sorted(set(tracks))}
    os.makedirs(a.out, exist_ok=True)
    torch.save({"head": head.state_dict(), "mu": mu, "sd": sd, "fm": fm, "fs": fs, "names": NAMES,
                "val_seeds": a.val_seeds}, os.path.join(a.out, "geo_probe_head.pt"))
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    keys = ["lat_mae", "herr_mae_deg", "wp5_err", "wp10_err", "wp20_err", "wp20_err_vis", "wp20_err_hidden", "calib_1sigma"]
    for name in ("probe", "base_mean", "base_straight", "base_curvature"):
        print(f"{name:15s} " + "  ".join(f"{k}={res[name].get(k) if res[name].get(k) is None else round(res[name][k], 3)}"
                                          for k in keys if k in res[name]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "train"])
    ap.add_argument("--data"); ap.add_argument("--ckpt"); ap.add_argument("--out", required=True)
    ap.add_argument("--feats", nargs="+")
    ap.add_argument("--val-seeds", nargs="+", type=int, default=[7201])
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--backbone-only", action="store_true")
    a = ap.parse_args()
    extract(a) if a.cmd == "extract" else train(a)
