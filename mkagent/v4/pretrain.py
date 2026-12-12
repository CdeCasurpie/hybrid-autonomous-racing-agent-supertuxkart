"""Cache frozen features per race, then train masked recurrent objectives."""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ..bot_demo_v2 import _idx
from ..features import index_to_prev
from .model import StudentV4


def prepare(model, path, dest, device):
    z = np.load(path)
    bot = "frames" in z
    human = "source" in z and str(z["source"]) == "human"
    frames = z["frames" if bot else "frame"]
    n = len(frames) - int(bot)
    if n < 100:
        return
    if bot:
        ctl = z["ctl1"]
        prev = np.stack([index_to_prev(_idx(row)) for row in ctl[:n]])
        act = np.stack([_idx(row) for row in ctl[1:n+1]])
        ticks = np.arange(n) * 2
    else:
        prev, act = z["prev"], z["act"]
        ticks = np.rint(z["t"] * 60).astype(int)
    speed = z["speed"][:n].astype(np.float32)
    geo = np.full((n, 8), np.nan, np.float32)
    if not bot and "wp" in z:
        geo[:] = np.c_[z["lat"], z["herr"], z["wp"].reshape(n, 6)] / [5, 1, 5, 5, 10, 10, 20, 20]
    # Factual next-second outcomes only; impact/collision is not a speed-drop proxy.
    outcomes = np.full((n, 5), np.nan, np.float32)
    for i in range(n - 30):
        if ticks[i+30] - ticks[i] != 60:
            continue
        v = speed[i+1:i+31]
        outcomes[i, 2:4] = [np.mean(np.abs(v) < 2) > .5, np.min(v) < speed[i] - 8]
    drift = act[:, 4].astype(bool)
    phase = np.zeros(n, np.int64)
    for i in range(n):
        phase[i] = 2 if drift[i] else (3 if drift[max(0, i-5):i].any()
                                       else (1 if drift[i+1:i+6].any() else 0))
    xs, ss, bs = [], [], []
    valid = np.arange(2, n)
    valid = valid[(ticks[valid] - ticks[valid-1] == 2) & (ticks[valid-1] - ticks[valid-2] == 2)]
    z_on = z["on_road"] if not bot else None
    if z_on is not None:
        for i in range(n-30):
            if ticks[i+30] - ticks[i] == 60:
                outcomes[i, 1] = np.any(~z_on[i+1:i+31])
    for start in range(0, len(valid), 128):
        ids = valid[start:start+128]
        fr = torch.as_tensor(frames[ids[:, None] - np.arange(3)], device=device)
        x, s, b, _ = model.encode(fr, torch.as_tensor(prev[ids], dtype=torch.float32, device=device))
        for acc, val in zip((xs, ss, bs), (x, s, b)):
            acc.append(val.cpu().numpy().astype(np.float16))
    if not len(valid):
        return
    future_speed = np.r_[speed[30:], np.full(min(30,n), np.nan, np.float32)]
    dynamics = np.c_[speed, future_speed] / 30
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, x=np.concatenate(xs), spatial=np.concatenate(ss), base=np.concatenate(bs), prev=prev[valid],
                 act=act[valid], geometry=geo[valid], dynamics=dynamics[valid], outcome=outcomes[valid],
                 phase=phase[valid], executed=np.stack([index_to_prev(a) for a in act[valid]]),
                 tick=ticks[valid], seed=int(z["seed"]), track=str(z["track"]), expert=bot or human,
                 human=human)
    tmp.replace(dest)


def masked(pred, target, fn):
    valid = target.isfinite()
    return (fn(pred.masked_fill(~valid, 0), target.nan_to_num(), reduction="none") * valid).sum() / valid.sum().clamp_min(1)


def loss(model, batch, expert, burn):
    state = model.initial(batch["x"].shape[0], batch["x"].device)
    logits, heads = [], []
    for i in range(batch["x"].shape[1]):
        with torch.set_grad_enabled(i >= burn):
            l, h, state = model.step(tuple(batch[k][:, i] for k in ("x","spatial","base")),
                                     batch["prev"][:, i], None, state, executed=batch["executed"][:, i])
        if i >= burn:
            logits.append(torch.cat(l, -1))
            heads.append(h)
    from ..features import ACTION_NVEC
    pred = torch.stack(logits, 1).split(tuple(ACTION_NVEC), -1)
    old = batch["base"][:, burn:].split(tuple(ACTION_NVEC), -1)
    y = batch["act"][:, burn:].long()
    m = expert[:, None]
    bc = torch.stack([(F.cross_entropy(p.transpose(1, 2), y[..., j], reduction="none") * m).sum() /
                      (m.sum() * y.shape[1]).clamp_min(1) for j, p in enumerate(pred)]).mean()
    kl = torch.stack([((F.kl_div(p.log_softmax(-1), b.softmax(-1), reduction="none").sum(-1)) * ~m).sum() /
                      ((~m).sum() * y.shape[1]).clamp_min(1) for p,b in zip(pred, old)]).mean()
    h = {k: torch.stack([v[k] for v in heads], 1) for k in ("geometry","dynamics","outcomes","maneuver")}
    geometry = masked(h["geometry"], batch["geometry"][:, burn:], F.smooth_l1_loss)
    dynamics = masked(h["dynamics"], batch["dynamics"][:, burn:], F.smooth_l1_loss)
    risk = masked(h["outcomes"][..., :4], batch["outcome"][:, burn:, :4], F.binary_cross_entropy_with_logits)
    maneuver = F.cross_entropy(h["maneuver"].transpose(1, 2), batch["phase"][:, burn:].long())
    return bc + .2*kl + .5*geometry + .2*dynamics + .2*risk + .2*maneuver


def main(a):
    if a.human_share is not None and not a.checkpoint_steps:
        a.checkpoint_steps = 300
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = StudentV4().to(dev)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=True)["model"])
    model.champion.load_state_dict(torch.load(a.champion, map_location="cpu", weights_only=True)["model"])
    a.out.mkdir(parents=True, exist_ok=True)
    cache = a.out / "features"
    cache.mkdir(exist_ok=True)
    val = set(a.val_seeds)
    for directory in a.data:
        for path in sorted(directory.glob("*.npz")):
            dst = cache / (directory.name + "_" + path.name)
            if not dst.exists():
                prepare(model, path, dst, dev)
                print("cached", path.name, flush=True)
    races = []
    files = sorted(cache.glob("*.npz"))
    for src in a.cache_from:
        files.extend(sorted(src.glob("*.npz")))
    for p in files:
        with np.load(p) as z:
            seed, expert = int(z["seed"]), bool(z["expert"])
            human = "human" in z and bool(z["human"])
            if seed in val:
                continue
            r = {k: z[k] for k in ("x","spatial","base","prev","act","geometry","dynamics","outcome","phase","executed")}
            t = z["tick"]
        starts = np.where(t[95:] - t[:-95] == 190)[0]
        if len(starts):
            races.append((r, starts, expert, human))
    if not races:
        raise ValueError("No contiguous training sequences")
    print("training races:", len(races), "expert:", sum(r[2] for r in races), flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    config = {k: str(v) if isinstance(v, Path) else v for k,v in vars(a).items() if k not in ("data","cache_from")}
    config["data"] = list(map(str,a.data))
    config["cache_from"] = list(map(str,a.cache_from))
    (a.out / "config.json").write_text(json.dumps(config, indent=2))
    latest = a.out / "latest.pt"
    step0 = 0
    if a.resume:
        state = torch.load(latest, map_location=dev, weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        step0 = state["step"]
        random.setstate(state["rng"])
    last = time.monotonic()
    start = last
    humans = [r for r in races if r[3]]
    others = [r for r in races if not r[3]]
    if a.human_share is not None and not (0 < a.human_share < 1 and humans and others):
        raise ValueError("Human mixing needs both cohorts and a share strictly between 0 and 1")
    for step in range(step0+1, a.steps+1):
        rows, ex = [], []
        for _ in range(a.batch):
            pool = races if a.human_share is None else (humans if random.random() < a.human_share else others)
            r, starts, expert, _ = random.choice(pool)
            i = random.choice(starts)
            rows.append({k: v[i:i+96] for k,v in r.items()})
            ex.append(expert)
        b = {k: torch.as_tensor(np.stack([r[k] for r in rows]), device=dev).float() for k in rows[0]}
        obj = loss(model, b, torch.tensor(ex, device=dev), 32)
        opt.zero_grad()
        obj.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        now = time.monotonic()
        if step == 1 or step % 100 == 0:
            print(f"step={step} loss={obj.item():.4f} grad={grad.item():.4f} steps/s={(step-step0)/(now-start):.2f}", flush=True)
        expired = a.hours and now-start >= a.hours*3600
        if step == 1 or step == a.steps or expired or now-last >= 1800 or (
                a.checkpoint_steps and step % a.checkpoint_steps == 0):
            tmp = latest.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), step=step,
                            rng=random.getstate()), tmp)
            tmp.replace(latest)
            if step > 1:
                import shutil
                shutil.copy2(latest, a.out / f"step_{step:07d}.pt")
            last = now
        if expired:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", type=Path, required=True)
    p.add_argument("--champion", type=Path, required=True)
    p.add_argument("--init", type=Path, help="warm-start a new BC run without touching the source checkpoint")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--val-seeds", nargs="+", type=int, default=[5000, 7201])
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--hours", type=float, default=0)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=104)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--cache-from", nargs="*", type=Path, default=[])
    p.add_argument("--human-share", type=float)
    p.add_argument("--checkpoint-steps", type=int, default=0)
    main(p.parse_args())
