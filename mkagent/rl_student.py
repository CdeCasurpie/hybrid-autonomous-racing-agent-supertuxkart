"""PPO fine-tuning of the VISUAL student, with a privileged critic and a KL anchor to the teacher.

actor  : StudentNet(frames, prev_action) -> factorized action logits (RGB only, as in the competition)
critic : MLP on the teacher's privileged features (only used for training), initialised from the teacher's critic
loss   : PPO clip + value + kl_w * KL(teacher(x) || student(frames))   (kl_w decays to kl_min)

python -m mkagent.rl_student --init runs/sel_dagger.pt --teacher runs/teacher_F17M.pt --out runs/rl_A
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .features import ACTION_NVEC, index_to_prev
from .model import load_teacher
from .status import Status
from .collect_bots import TRAIN_TRACKS
from .student import IMG_H, IMG_W, N_FRAMES, StudentNet
from .vec_env import VecRace


def log_prob_ent(logits, act, free=None):
    """Sum over heads of log-prob and entropy; heads with free==0 (overridden by the env) are excluded."""
    lp, ent = 0.0, 0.0
    for i, l in enumerate(logits):
        ls = F.log_softmax(l.float(), -1)
        w = 1.0 if free is None else free[:, i]
        lp = lp + w * ls.gather(-1, act[:, i:i + 1]).squeeze(-1)
        ent = ent + w * -(ls.exp() * ls).sum(-1)
    return lp, ent


def save_atomic(obj, path):
    """torch.save to a temp file then rename: readers never see a half-written checkpoint."""
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def gae(rew, val, done, last_v, gamma, lam):
    """GAE over (T, N) tensors. done[t]=1 means the episode ended AFTER step t (no bootstrap through it)."""
    T = rew.shape[0]
    adv = torch.zeros_like(rew); g = torch.zeros_like(last_v)
    for t in reversed(range(T)):
        nv = last_v if t == T - 1 else val[t + 1]
        nt = 1.0 - done[t]
        delta = rew[t] + gamma * nv * nt - val[t]
        g = delta + gamma * lam * nt * g
        adv[t] = g
    return adv, adv + val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="student checkpoint")
    ap.add_argument("--teacher", required=True, help="privileged teacher (critic init + KL anchor)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--learners", type=int, default=4)
    ap.add_argument("--rollout", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatch", type=int, default=384)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--critic-lr", type=float, default=3e-4)
    ap.add_argument("--clip", type=float, default=0.15)
    ap.add_argument("--gamma", type=float, default=0.997)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--ent", type=float, default=0.0005)
    ap.add_argument("--kl", type=float, default=1.0, help="initial KL(teacher||student) weight")
    ap.add_argument("--kl-min", type=float, default=0.1)
    ap.add_argument("--kl-updates", type=int, default=600, help="updates to decay kl -> kl-min")
    ap.add_argument("--critic-warmup", type=int, default=5)
    ap.add_argument("--difficulty", default="2,3")
    ap.add_argument("--laps", default="1,2,3")
    ap.add_argument("--reward", default='{"auto_rescue_s": 1.5, "stuck": 0.1, "offtrack": 0.3}')
    ap.add_argument("--hours", type=float, default=48)
    ap.add_argument("--track-weights", default="{}", help='JSON {track: weight} curriculum (default uniform)')
    ap.add_argument("--base-student", default=None, help="frozen RGB reference policy for KL(base||student)")
    ap.add_argument("--kl-base", type=float, default=0.0, help="weight of KL(base_student||student)")
    ap.add_argument("--aux-w", type=float, default=0.0,
                    help="keep the aux head supervised on privileged features during RL (protects the speed guard)")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    st = Status(out, f"rl_student:{out.name}", unit="updates")
    dev = "cuda"
    torch.backends.cudnn.benchmark = True

    student = StudentNet(pretrained=False).to(dev)
    student.load_state_dict(torch.load(args.init, map_location=dev)["model"])
    actor = copy.deepcopy(student).eval()                       # acts with BN running stats, like the deployed agent
    teacher = load_teacher(args.teacher, dev).eval()
    base = None
    if args.base_student and args.kl_base > 0:
        base = StudentNet(pretrained=False).to(dev).eval()
        base.load_state_dict(torch.load(args.base_student, map_location=dev)["model"])
        for p_ in base.parameters():
            p_.requires_grad_(False)
    critic = copy.deepcopy(teacher.critic).to(dev).train()      # privileged value function, starts from F's critic
    opt = torch.optim.Adam(student.parameters(), lr=args.lr, eps=1e-5)
    copt = torch.optim.Adam(critic.parameters(), lr=args.critic_lr, eps=1e-5)

    st.update(0, phase="starting simulators")
    env = VecRace(args.workers, args.learners, seed=31, render=True, img_size=(IMG_W, IMG_H),
                  laps_choices=[int(x) for x in args.laps.split(",")],
                  difficulty_choices=[int(x) for x in args.difficulty.split(",")],
                  reward=json.loads(args.reward), track_weights=json.loads(args.track_weights),
                  tracks=TRAIN_TRACKS)                                     # never 'mines' (segfaults)
    N, T = env.n, args.rollout
    obs_dim = env.obs.shape[1]
    hist = np.zeros((N, N_FRAMES, IMG_H, IMG_W, 3), np.uint8)
    hist_len = np.zeros(N, np.int64)
    prev = np.zeros((N, 8), np.float32)

    def push_frames(rgb, valid):
        nonlocal hist, hist_len
        hist[:, 1:] = hist[:, :-1].copy()
        hist[:, 0] = rgb
        hist_len = np.where(valid, np.minimum(hist_len + 1, N_FRAMES), 0)
        for k in range(1, N_FRAMES):                            # pad missing history with the oldest real frame
            short = hist_len <= k
            if short.any():
                hist[short, k] = hist[short, max(0, k - 1)]

    push_frames(env.rgb, env.valid)
    buf_f = torch.zeros(T, N, N_FRAMES, IMG_H, IMG_W, 3, dtype=torch.uint8)
    buf_p = torch.zeros(T, N, 8)
    buf_o = torch.zeros(T, N, obs_dim)
    buf_a = torch.zeros(T, N, len(ACTION_NVEC), dtype=torch.long)
    buf_lp = torch.zeros(T, N); buf_v = torch.zeros(T, N); buf_r = torch.zeros(T, N)
    buf_d = torch.zeros(T, N); buf_m = torch.zeros(T, N)
    buf_free = torch.ones(T, N, len(ACTION_NVEC))       # 0 where the env overrode the head (auto-rescue)
    eps = collections.deque(maxlen=200)
    t_end = time.time() + args.hours * 3600
    upd, best = 0, -1e9
    try:
        while time.time() < t_end:
            t0 = time.time()
            for t in range(T):
                with torch.no_grad():
                    fr = torch.from_numpy(hist).to(dev)
                    pv = torch.from_numpy(prev).to(dev)
                    ob = torch.from_numpy(env.obs).to(dev)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits, _, _ = actor(fr, pv)
                    a = torch.stack([torch.distributions.Categorical(logits=l.float()).sample() for l in logits], -1)
                    lp, _ = log_prob_ent(logits, a)
                    v = critic(ob).squeeze(-1)
                buf_f[t] = torch.from_numpy(hist); buf_p[t] = torch.from_numpy(prev); buf_o[t] = ob.cpu()
                buf_a[t] = a.cpu(); buf_lp[t] = lp.cpu(); buf_v[t] = v.cpu()
                buf_m[t] = torch.from_numpy(env.valid.astype(np.float32))
                act = a.cpu().numpy()
                _, valid, rew, done, infos = env.step(act)
                if getattr(env, "forced", None) is not None:
                    buf_free[t] = torch.from_numpy(~env.forced).float()
                    buf_lp[t] = log_prob_ent(logits, a, buf_free[t].to(dev))[0].cpu()   # old logp, forced heads masked
                buf_r[t] = torch.from_numpy(rew); buf_d[t] = torch.from_numpy(done.astype(np.float32))
                eps.extend(infos)
                for i in range(N):
                    prev[i] = index_to_prev(act[i]) if valid[i] and not done[i] else 0
                push_frames(env.rgb, valid & ~done)
            collect_s = time.time() - t0
            # ---- GAE with the privileged critic
            with torch.no_grad():
                last_v = critic(torch.from_numpy(env.obs).to(dev)).squeeze(-1).cpu()
            adv, ret = gae(buf_r, buf_v, buf_d, last_v, args.gamma, args.lam)
            m = buf_m.reshape(-1) > 0
            idx_all = torch.nonzero(m).squeeze(-1)
            A = adv.reshape(-1)[m]; A = (A - A.mean()) / (A.std() + 1e-8)
            flat = lambda x: x.reshape(T * N, *x.shape[2:])
            Fr, Pv, Ob, Ac, Fz = flat(buf_f), flat(buf_p), flat(buf_o), flat(buf_a), flat(buf_free)
            LP, R = buf_lp.reshape(-1), ret.reshape(-1)
            kl_w = max(args.kl_min, args.kl - (args.kl - args.kl_min) * upd / max(1, args.kl_updates))
            stats = collections.defaultdict(list)
            student.eval()   # BN frozen (running stats) so new/old log-probs match the acting copy
            for _ in range(args.epochs):
                perm = idx_all[torch.randperm(len(idx_all))]
                adv_lookup = torch.zeros(T * N); adv_lookup[m] = A
                for s in range(0, len(perm), args.minibatch):
                    b = perm[s:s + args.minibatch]
                    fr = Fr[b].to(dev, non_blocking=True); pv = Pv[b].to(dev); ob = Ob[b].to(dev)
                    ac = Ac[b].to(dev); old = LP[b].to(dev); ab = adv_lookup[b].to(dev); rb = R[b].to(dev)
                    vloss = F.smooth_l1_loss(critic(ob).squeeze(-1), rb)
                    copt.zero_grad(set_to_none=True); vloss.backward(); copt.step()
                    stats["vloss"].append(vloss.item())
                    if upd < args.critic_warmup:
                        continue
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits, _, aux = student(fr, pv)
                    lp, ent = log_prob_ent(logits, ac, Fz[b].to(dev))
                    ratio = (lp - old).exp()
                    pg = -torch.min(ratio * ab, ratio.clamp(1 - args.clip, 1 + args.clip) * ab).mean()
                    with torch.no_grad():
                        tl, _ = teacher.logits(ob)
                    kl = sum((F.softmax(t_, -1) * (F.log_softmax(t_, -1) - F.log_softmax(s_.float(), -1))).sum(-1).mean()
                             for t_, s_ in zip(tl, logits))
                    loss = pg - args.ent * ent.mean() + kl_w * kl
                    if base is not None:
                        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                            bl, _, _ = base(fr, pv)
                        klb = sum((F.softmax(b_.float(), -1) * (F.log_softmax(b_.float(), -1) - F.log_softmax(s_.float(), -1)))
                                  .sum(-1).mean() for b_, s_ in zip(bl, logits))
                        loss = loss + args.kl_base * klb
                        stats["kl_base"].append(klb.item())
                    if args.aux_w > 0:
                        la = F.smooth_l1_loss(aux.float()[:, :-8], ob[:, :-8])
                        loss = loss + args.aux_w * la
                        stats["aux"].append(la.item())
                    opt.zero_grad(set_to_none=True); loss.backward()
                    torch.nn.utils.clip_grad_norm_(student.parameters(), 0.5)
                    opt.step()
                    stats["pg"].append(pg.item()); stats["kl_teacher"].append(kl.item())
                    stats["clipfrac"].append(((ratio - 1).abs() > args.clip).float().mean().item())
                    stats["ent"].append(ent.mean().item())
                    stats["approx_kl"].append(((ratio - 1) - (lp - old)).mean().item())   # k3 estimator, old->new
            actor.load_state_dict(student.state_dict())
            upd += 1
            met = {k: float(np.mean(v)) for k, v in stats.items()}
            if eps:
                met.update(finish=float(np.mean([e["finished"] for e in eps])),
                           mean_pos=float(np.mean([e["position"] for e in eps])),
                           win=float(np.mean([e["finished"] and e["position"] == 1 for e in eps])),
                           rescues=float(np.mean([e.get("rescues", 0) for e in eps])),
                           offtrack_s=float(np.mean([e.get("offtrack_s", 0) for e in eps])), eps=len(eps))
            met.update(kl_w=kl_w, fps=int(m.sum()) / collect_s, update_s=time.time() - t0)
            met.update(restarts=env.restarts)
            if upd % 50 == 0 and eps:
                tc = collections.Counter(e.get("track") for e in eps)
                print("track_counts " + json.dumps(dict(tc.most_common())), flush=True)
            print(f"upd {upd} " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in met.items()),
                  flush=True)
            st.update(upd, phase="critic warmup" if upd <= args.critic_warmup else "training", **met)
            if upd % 10 == 0:
                save_atomic({"model": student.state_dict(), "update": upd, "metrics": met}, out / "last.pt")
                if len(eps) >= 100:
                    score = -met["mean_pos"] + met["finish"]
                    if score > best:
                        best = score
                        save_atomic({"model": student.state_dict(), "update": upd, "metrics": met}, out / "best.pt")
        st.finish()
    except Exception as e:
        st.finish("failed", error=repr(e)[:300])
        raise
    finally:
        save_atomic({"model": student.state_dict(), "update": upd}, out / "last.pt")
        env.close()


if __name__ == "__main__":
    main()
