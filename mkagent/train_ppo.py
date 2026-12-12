"""PPO for the privileged teacher, initialised from the BC checkpoint.

python -m mkagent.train_ppo --init /data/mariokar/runs/teacher_bc/teacher_bc.pt --out /data/mariokar/runs/ppo_A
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

from .model import TeacherNet, load_teacher
from .status import Status
from .vec_env import VecRace


def pbt_step(args, state, net, opt, env, steps, metrics, ep_stats, ret_hist, dev):
    """Publish this member's checkpoint + fitness; apply a new controller instruction if present."""
    d = Path(args.pbt_dir)
    torch.save(net.checkpoint(steps=steps), d / "ckpt.tmp")
    (d / "ckpt.tmp").replace(d / "ckpt.pt")
    member = {"steps": steps, "time": time.time(), "metrics": metrics, "lr": opt.param_groups[0]["lr"],
              "arch": net.arch,
              "ent": args.ent, "reward": state["reward"], "applied": state["applied"]}
    (d / "member.tmp").write_text(json.dumps(member))
    (d / "member.tmp").replace(d / "member.json")
    ins_path = d / "instruction.json"
    if not ins_path.exists():
        return state
    try:
        ins = json.loads(ins_path.read_text())
    except json.JSONDecodeError:
        return state
    if ins.get("id") == state["applied"]:
        return state
    if ins.get("load"):
        sd = torch.load(ins["load"], map_location=dev)["model"]
        net.load_state_dict(sd)
        opt.state.clear()                       # fresh moments for the copied weights
    if "lr" in ins:
        for g in opt.param_groups:
            g["lr"] = float(ins["lr"])
    if "ent" in ins:
        args.ent = float(ins["ent"])
    if "reward" in ins:
        state["reward"] = ins["reward"]
        env.set_reward(ins["reward"])
    ep_stats.clear(); ret_hist.clear()          # fitness must reflect the new weights/settings only
    state["applied"] = ins.get("id")
    print(f"PBT applied instruction {ins.get('id')}: {ins}", flush=True)
    return state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default=None, help="BC checkpoint (actor init); omit to start from scratch")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--learners", type=int, default=4)
    ap.add_argument("--rollout", type=int, default=256)
    ap.add_argument("--total-steps", type=float, default=100e6)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--gamma", type=float, default=0.997)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=8192)
    ap.add_argument("--ent", type=float, default=0.003)
    ap.add_argument("--bc-kl", type=float, default=0.5, help="initial KL(bc||pi) weight, decays linearly")
    ap.add_argument("--bc-kl-steps", type=float, default=20e6)
    ap.add_argument("--critic-warmup", type=int, default=10, help="updates training only the critic")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reward", default="{}", help="JSON overrides of RewardCfg")
    ap.add_argument("--difficulty", default="2")
    ap.add_argument("--laps", default="1,2,3")
    ap.add_argument("--track-weights", default="{}", help='JSON {track: weight}, e.g. oversample tracks it fails on')
    ap.add_argument("--hidden", type=int, default=0, help="teacher width (0 = from --init, else 256)")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--device", default="cuda", help="cpu frees the GPU for student training (tiny MLP)")
    ap.add_argument("--threads", type=int, default=4, help="torch CPU threads when --device cpu")
    ap.add_argument("--pbt-dir", default=None, help="PBT member dir: publish member.json/ckpt.pt, obey instruction.json")
    ap.add_argument("--pbt-every", type=int, default=20, help="updates between PBT publish/check")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    st = Status(out, f"ppo:{out.name}", total=int(args.total_steps), unit="steps")
    torch.manual_seed(args.seed)
    dev = args.device
    if dev == "cpu":
        torch.set_num_threads(args.threads)
    bc = None
    if args.init:
        net = load_teacher(args.init, dev)
        if args.hidden and (net.arch["hidden"], net.arch["layers"]) != (args.hidden, args.layers):
            raise ValueError(f"--init arch {net.arch} != requested {args.hidden}x{args.layers}")
    else:
        net = TeacherNet(hidden=args.hidden or 256, layers=args.layers).to(dev)
    if args.init:
        bc = copy.deepcopy(net).eval()
        for p in bc.parameters():
            p.requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)

    st.update(0, phase="starting simulators")
    env = VecRace(args.workers, args.learners, seed=args.seed,
                  laps_choices=[int(x) for x in args.laps.split(",")],
                  difficulty_choices=[int(x) for x in args.difficulty.split(",")],
                  reward=json.loads(args.reward), track_weights=json.loads(args.track_weights))
    N, T = env.n, args.rollout
    obs_dim = env.obs.shape[1]
    buf_obs = torch.zeros(T, N, obs_dim, device=dev)
    buf_act = torch.zeros(T, N, 8, dtype=torch.long, device=dev)
    buf_logp = torch.zeros(T, N, 8, device=dev)      # per-head log-probs
    buf_free = torch.ones(T, N, 8, device=dev)       # 1 = head chosen by the policy, 0 = overridden by the env
    buf_val = torch.zeros(T, N, device=dev)
    buf_rew = torch.zeros(T, N, device=dev)
    buf_done = torch.zeros(T, N, device=dev)
    buf_valid = torch.zeros(T, N, device=dev)
    ep_stats = collections.deque(maxlen=400)
    ep_ret = np.zeros(N)
    ret_hist = collections.deque(maxlen=400)
    steps, update, best_score = 0, 0, -1e9
    obs = torch.from_numpy(env.obs).to(dev)
    valid = torch.from_numpy(env.valid.astype(np.float32)).to(dev)
    t_start = time.time()
    pbt_state = {"applied": None, "reward": json.loads(args.reward)}
    st.update(0, phase="training")
    try:
        while steps < args.total_steps:
            net.eval()
            t0 = time.time()
            for t in range(T):
                with torch.no_grad():
                    logits, _ = net.logits(obs)
                    act = torch.stack([torch.distributions.Categorical(logits=lg).sample() for lg in logits], -1)
                    logp = net.head_logps(logits, act)
                    val = net.value(obs)
                buf_obs[t], buf_act[t], buf_logp[t], buf_val[t], buf_valid[t] = obs, act, logp, val, valid
                o, v, r, d, infos = env.step(act.cpu().numpy())
                if getattr(env, "forced", None) is not None:
                    buf_free[t] = torch.from_numpy(~env.forced).to(dev).float()
                buf_rew[t] = torch.from_numpy(r).to(dev)
                buf_done[t] = torch.from_numpy(d.astype(np.float32)).to(dev)
                ep_ret += r * buf_valid[t].cpu().numpy()
                for k in np.nonzero(d)[0]:
                    ret_hist.append(ep_ret[k]); ep_ret[k] = 0.0
                ep_stats.extend(infos)
                obs = torch.from_numpy(o).to(dev)
                valid = torch.from_numpy(v.astype(np.float32)).to(dev)
            n_valid = int(buf_valid.sum().item())
            steps += n_valid
            sps = n_valid / (time.time() - t0)
            # GAE
            with torch.no_grad():
                next_val = net.value(obs)
                adv = torch.zeros_like(buf_rew)
                last = torch.zeros(N, device=dev)
                for t in reversed(range(T)):
                    nv = next_val if t == T - 1 else buf_val[t + 1]
                    nonterm = 1.0 - buf_done[t]
                    delta = buf_rew[t] + args.gamma * nv * nonterm - buf_val[t]
                    last = delta + args.gamma * args.lam * nonterm * last
                    adv[t] = last
                ret = adv + buf_val
            m = buf_valid.reshape(-1) > 0
            b_obs, b_act = buf_obs.reshape(-1, obs_dim)[m], buf_act.reshape(-1, 8)[m]
            b_free = buf_free.reshape(-1, 8)[m]
            b_logp = (buf_logp.reshape(-1, 8)[m] * b_free).sum(-1)
            b_adv, b_ret = adv.reshape(-1)[m], ret.reshape(-1)[m]
            with torch.no_grad():       # critic diagnostic: fraction of return variance explained by V
                b_val = buf_val.reshape(-1)[m]
                expl_var = float(1 - (b_ret - b_val).var() / (b_ret.var() + 1e-8))
                ret_mean = float(b_ret.mean())
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
            kl_w = args.bc_kl * max(0.0, 1.0 - steps / args.bc_kl_steps) if bc is not None else 0.0
            critic_only = update < args.critic_warmup and bc is not None
            net.train()
            stats = collections.defaultdict(list)
            for _ in range(args.epochs):
                perm = torch.randperm(len(b_obs), device=dev)
                for s in range(0, len(perm), args.minibatch):
                    idx = perm[s:s + args.minibatch]
                    logits, _ = net.logits(b_obs[idx])
                    free = b_free[idx]
                    ent = (net.head_entropies(logits) * free).sum(-1)       # no entropy bonus on forced heads
                    logp = (net.head_logps(logits, b_act[idx]) * b_free[idx]).sum(-1)
                    ratio = (logp - b_logp[idx]).exp()
                    pg = -torch.min(ratio * b_adv[idx], ratio.clamp(1 - args.clip, 1 + args.clip) * b_adv[idx]).mean()
                    vloss = F.smooth_l1_loss(net.value(b_obs[idx]), b_ret[idx])
                    loss = 0.5 * vloss
                    if not critic_only:
                        loss = loss + pg - args.ent * ent.mean()
                        if kl_w > 0:
                            with torch.no_grad():
                                bl, _ = bc.logits(b_obs[idx])
                            kl = sum(((F.softmax(b, -1) * (F.log_softmax(b, -1) - F.log_softmax(l, -1))).sum(-1)
                                      * free[:, k]).mean() for k, (l, b) in enumerate(zip(logits, bl)))
                            loss = loss + kl_w * kl
                            stats["kl_bc"].append(kl.item())
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    stats["pg"].append(pg.item()); stats["vloss"].append(vloss.item())
                    stats["ent"].append(ent.mean().item())
                    stats["clipfrac"].append(((ratio - 1).abs() > args.clip).float().mean().item())
            update += 1
            fin = [e for e in ep_stats]
            metrics = {k: float(np.mean(v)) for k, v in stats.items()}
            if fin:
                done_eps = [e for e in fin if e["finished"]]
                metrics.update(
                    finish_rate=len(done_eps) / len(fin),
                    mean_pos=float(np.mean([e["position"] for e in fin])),
                    win_rate=float(np.mean([e["position"] == 1 and e["finished"] for e in fin])),
                    stuck_rate=float(np.mean([e["stuck_out"] for e in fin])),
                    eps=len(fin))
            if ret_hist:
                metrics["ep_return"] = float(np.mean(ret_hist))
            metrics.update(sps=sps, kl_w=kl_w, update=update, expl_var=expl_var, ret_mean=ret_mean)
            if args.pbt_dir and update % args.pbt_every == 0:
                pbt_state = pbt_step(args, pbt_state, net, opt, env, steps, metrics, ep_stats, ret_hist, dev)
            line = f"upd {update} steps {steps:,} " + " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                                                             for k, v in metrics.items())
            print(line, flush=True)
            st.update(steps, phase="critic warmup" if critic_only else "training", **metrics)
            if update % 10 == 0:
                torch.save(net.checkpoint(steps=steps, metrics=metrics), out / "last.pt")
                if fin and len(fin) >= 100:
                    score = -metrics["mean_pos"] + 2 * metrics["finish_rate"]
                    if score > best_score:
                        best_score = score
                        torch.save(net.checkpoint(steps=steps, metrics=metrics), out / "best.pt")
                with open(out / "metrics.jsonl", "a") as f:
                    f.write(json.dumps({"steps": steps, "time": time.time() - t_start, **metrics}) + "\n")
        st.finish()
    except Exception as e:
        st.finish("failed", error=repr(e)[:300])
        raise
    finally:
        torch.save(net.checkpoint(steps=steps), out / "last.pt")
        env.close()


if __name__ == "__main__":
    main()
