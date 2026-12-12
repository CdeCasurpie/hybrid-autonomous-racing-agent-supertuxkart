"""Train the isolated road-safety PPO experiments."""
import argparse
from collections import deque
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .collect_bots import TRAIN_TRACKS
from .features import K_TRACK, index_to_prev
from .rl_student import gae, log_prob_ent, save_atomic
from .road_student import MapStudent, split_rgb
from .student import IMG_H, IMG_W, N_FRAMES, StudentNet
from .vec_env import VecRace


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=("a", "b", "b-no-map"), required=True)
    p.add_argument("--init", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--hours", type=float, default=12)
    p.add_argument("--updates", type=int)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=187)
    p.add_argument("--device", default="cuda")
    p.add_argument("--rollout", type=int, default=128)
    p.add_argument("--tracks", nargs="+")
    p.add_argument("--kart-mix", nargs="+", type=int)
    p.add_argument("--difficulty", nargs="+", type=int, default=[2, 3])
    p.add_argument("--anchor-floor", type=float, default=0.)
    p.add_argument("--actor-lr", type=float)
    p.add_argument("--road-aux", type=float, default=0.)
    p.add_argument("--reward", type=json.loads, default={})
    p.add_argument("--max-seconds", type=float, default=125.)
    p.add_argument("--fresh-optimizer", action="store_true")
    p.add_argument("--save-every", type=int, default=0, help="Keep a separate snapshot every N updates")
    a = p.parse_args()
    if a.kind == "a" and a.init is None:
        p.error("A requires the frozen @2170 checkpoint")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    torch.set_num_threads(2)
    dev = torch.device(a.device)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/"args.json").write_text(json.dumps(vars(a), default=str, indent=2))
    with_map = a.kind == "b"
    policy = (MapStudent() if with_map else StudentNet(pretrained=False)).to(dev)
    anchor = None
    if a.kind == "a":
        weights = torch.load(a.init, map_location="cpu", weights_only=True)["model"]
        policy.load_state_dict(weights)
        anchor = StudentNet(pretrained=False).to(dev).eval().requires_grad_(False)
        anchor.load_state_dict(weights)
    # PPO must use identical normalization in collection and optimization.
    # Random policies retain identity running stats; A retains its pretrained stats.
    policy.eval()
    reward = dict(road_safety=True, progress_mode="max", overtake=0., finish_per_place=0.,
                  finish=12., stuck=.12, stuck_terminal=10., stuck_terminate_s=8.)
    reward.update(a.reward)
    held_out = {"snowmountain", "hacienda", "black_forest"}
    tracks = a.tracks or [t for t in TRAIN_TRACKS if t not in held_out]
    mix = [1]*4+[2, 3, 4]+[8]*3 if anchor is not None else [1]*7+[2, 3, 4, 8]
    mix = a.kart_mix or mix
    env = VecRace(a.workers, 1, seed=a.seed, render=True, tracks=tracks,
                  img_size=(640, 360) if with_map else (IMG_W, IMG_H),
                  kart_mix=mix, laps_choices=(1,), difficulty_choices=a.difficulty,
                  max_seconds=a.max_seconds, reward=reward)
    critic = nn.Sequential(nn.Linear(env.obs.shape[1], 256), nn.SiLU(),
                           nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 1)).to(dev)
    optimizer = torch.optim.Adam([
        {"params": policy.parameters(), "lr": a.actor_lr or (4e-5 if anchor is not None else 1e-4)},
        {"params": critic.parameters(), "lr": 3e-4},
    ], eps=1e-5)
    update = 0
    if a.resume:
        ck = torch.load(a.resume, map_location=dev, weights_only=True)
        if ck["kind"] != a.kind:
            p.error("resume checkpoint kind differs")
        policy.load_state_dict(ck["model"])
        if not a.fresh_optimizer:
            critic.load_state_dict(ck["critic"])
            optimizer.load_state_dict(ck["optimizer"])
        update = ck["update"]
    prev = np.zeros((env.n, 8), np.float32)
    hist = np.zeros((env.n, N_FRAMES, IMG_H, IMG_W, 3), np.uint8)
    hud = None

    def frames(reset):
        nonlocal hud
        small, crops = zip(*(split_rgb(rgb) for rgb in env.rgb))
        hist[:, 1:] = hist[:, :-1].copy()
        hist[:, 0] = small
        hist[reset] = hist[reset, :1]
        if with_map:
            hud = np.stack(crops)

    def forward(x, past, minimap=None):
        return (policy(x, past, minimap) if with_map else policy(x, past)[0])[:2]

    def tensor(x):
        return torch.as_tensor(x, device=dev)

    def checkpoint(name="last.pt"):
        save_atomic(dict(model=policy.state_dict(), critic=critic.state_dict(),
                         optimizer=optimizer.state_dict(), kind=a.kind, update=update), a.out/name)

    frames(np.ones(env.n, bool))
    episodes = deque(maxlen=100)
    deadline = time.monotonic()+a.hours*3600
    try:
        while time.monotonic() < deadline and (a.updates is None or update < a.updates):
            started = time.monotonic()
            rows = []
            for _ in range(a.rollout):
                with torch.no_grad():
                    logits = forward(tensor(hist), tensor(prev), tensor(hud) if with_map else None)
                    action = torch.stack([torch.distributions.Categorical(logits=l).sample() for l in logits], -1)
                    lp, _ = log_prob_ent(logits, action)
                    values = critic(tensor(env.obs)).squeeze(-1).cpu()
                native = np.zeros((env.n, 8), np.int64)
                native[:, :2] = action.cpu().numpy()
                obs = env.obs
                _, valid, rew, done, info = env.step(native)
                episodes.extend(info)
                rows.append((hist.copy(), prev.copy(), obs, action.cpu(), lp.cpu(), values,
                             rew, done, hud))
                prev[:] = [index_to_prev(x) for x in native]
                reset = done | ~valid
                prev[reset] = 0.
                frames(reset)
            x, past, obs, actions, old, v, rew, done, maps = zip(*rows)
            with torch.no_grad():
                adv, ret = gae(torch.tensor(np.stack(rew)), torch.stack(v),
                               torch.tensor(np.stack(done), dtype=torch.float32),
                               critic(tensor(env.obs)).squeeze(-1).cpu(), .997, .95)
            adv = adv.flatten()
            adv = (adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
            ret = ret.flatten()
            x, past, obs = (np.concatenate(q) for q in (x, past, obs))
            maps = np.concatenate(maps) if with_map else None
            actions, old = torch.cat(actions), torch.cat(old)
            last_loss = None
            kl_weight = max(a.anchor_floor, .15*max(0., 1.-update/600.))
            for _ in range(3):
                for ids in np.array_split(rng.permutation(len(x)), max(1, (len(x)+63)//64)):
                    xb, pb = tensor(x[ids]), tensor(past[ids])
                    if a.road_aux:
                        if with_map:
                            logits, predicted = policy(xb, pb, tensor(maps[ids]), with_aux=True)
                        else:
                            logits, _, predicted = policy(xb, pb)
                        logits = logits[:2]
                    else:
                        logits = forward(xb, pb, tensor(maps[ids]) if with_map else None)
                    lp, ent = log_prob_ent(logits, tensor(actions[ids]))
                    ratio = (lp-tensor(old[ids])).exp()
                    ab = tensor(adv[ids])
                    loss = -torch.minimum(ratio*ab, ratio.clamp(.85, 1.15)*ab).mean()-.01*ent.mean()
                    labels = tensor(obs[ids])
                    loss += .5*F.smooth_l1_loss(critic(labels).squeeze(-1), tensor(ret[ids]))
                    if a.road_aux:
                        n = K_TRACK*4
                        # Simulator geometry is a supervision target only.
                        # Weight short-range offsets and road-relative heading.
                        cols = [0, 4, 8, 12, 16, n, n+1, n+2, n+10]
                        weight = tensor(np.array([8., 8., 6., 4., 3., 1., 1., 1., 1.], np.float32))
                        loss += a.road_aux*F.smooth_l1_loss(
                            predicted[:, cols]*weight, labels[:, cols]*weight)
                    if anchor is not None and kl_weight > 0:
                        with torch.no_grad():
                            targets = anchor(xb, pb)[0][:2]
                        loss += kl_weight*sum(F.kl_div(l.log_softmax(-1), t.softmax(-1), reduction="batchmean")
                                              for l, t in zip(logits, targets))
                    if not torch.isfinite(loss):
                        raise RuntimeError("non-finite PPO loss")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), .5)
                    nn.utils.clip_grad_norm_(critic.parameters(), 1.)
                    optimizer.step()
                    last_loss = loss.detach()
            update += 1
            metrics = dict(update=update, loss=float(last_loss), return_step=float(np.mean(rew)),
                           fps=len(x)/(time.monotonic()-started), restarts=env.restarts, episodes=len(episodes))
            if episodes:
                for k in ("finished", "exits", "offtrack_s", "clean_progress"):
                    metrics[k] = float(np.mean([e[k] for e in episodes]))
                metrics["clean_finish"] = float(np.mean([e["finished"] and not e["offtrack_s"] for e in episodes]))
                metrics["clean_m_s"] = sum(e["clean_progress"] for e in episodes)/max(
                    1., sum(max(0., e["time"]-5.) for e in episodes))
                metrics["bots"] = sorted({e["bots"] for e in episodes})
                metrics["tracks"] = sorted({e["track"] for e in episodes})
            print(json.dumps(metrics), flush=True)
            if update == 1 or update % 10 == 0:
                checkpoint()
            if a.save_every and update % a.save_every == 0:
                checkpoint(f"update_{update:06d}.pt")
    finally:
        try:
            checkpoint()
        finally:
            env.close()


if __name__ == "__main__":
    main()
