"""Online teacher->student distillation (DAgger, no dataset on disk).

A collector thread runs VecRace with rendering: the executed action comes from the student (or, with
probability beta, from the teacher; plus DART-style random steering noise), every frame is labelled by the
privileged teacher and written into a RAM ring buffer. The main thread trains the StudentNet on random
minibatches from that ring. A fixed subset of karts is always driven by the pure student so its real
racing performance (finish rate / position vs bots) is measured live.

python -m mkagent.distill --teacher runs/ppo_A_base/best.pt --out runs/student_A
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import queue
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .features import index_to_prev
from .model import TeacherNet, load_teacher
from .status import Status
from .student import IMG_H, IMG_W, N_FRAMES, StudentNet
from .vec_env import VecRace


class Ring:
    """One entry per (agent, policy step). Frame history is stored as pointers to earlier entries."""

    def __init__(self, cap, obs_dim, z_dim):
        self.cap = cap
        self.frame = np.zeros((cap, IMG_H, IMG_W, 3), np.uint8)
        self.hist = np.full((cap, N_FRAMES - 1), -1, np.int64)   # global write counters of previous frames
        self.prev = np.zeros((cap, 8), np.float32)
        self.t_probs = np.zeros((cap, sum([9, 3, 2, 2, 2, 2, 2, 2])), np.float16)
        self.t_z = np.zeros((cap, z_dim), np.float16)
        self.t_obs = np.zeros((cap, obs_dim), np.float16)
        self.count = 0           # total writes so far
        self.lock = threading.Lock()

    def add(self, frames, hist, prev, probs, z, obs):
        n = len(frames)
        with self.lock:
            ids = np.arange(self.count, self.count + n)
            slots = ids % self.cap
            self.frame[slots] = frames
            self.hist[slots] = hist
            self.prev[slots] = prev
            self.t_probs[slots] = probs
            self.t_z[slots] = z
            self.t_obs[slots] = obs
            self.count += n
        return ids

    def sample(self, bs, margin):
        with self.lock:
            hi = self.count
        # Copies happen without the lock: the oldest `margin` entries are never sampled, so the collector
        # (which only overwrites the oldest slots) does not race with these reads in practice.
        lo = max(0, hi - self.cap + margin)
        if hi - lo < bs:
            return None
        ids = np.random.randint(lo, hi, bs)
        s = ids % self.cap
        frames = np.empty((bs, N_FRAMES, IMG_H, IMG_W, 3), np.uint8)
        frames[:, 0] = self.frame[s]
        for k in range(N_FRAMES - 1):
            h = self.hist[s, k]
            h = np.where((h >= 0) & (h >= hi - self.cap + margin), h, ids)   # missing history -> repeat frame
            frames[:, k + 1] = self.frame[h % self.cap]
        return (frames, self.prev[s].copy(), self.t_probs[s].astype(np.float32),
                self.t_z[s].astype(np.float32), self.t_obs[s].astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default=None, help="student checkpoint to resume from")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--learners", type=int, default=4)
    ap.add_argument("--ring", type=int, default=150_000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--total-updates", type=int, default=200_000)
    ap.add_argument("--beta-start", type=float, default=0.8, help="prob. the teacher drives (non-eval karts)")
    ap.add_argument("--beta-end", type=float, default=0.1)
    ap.add_argument("--beta-updates", type=int, default=40_000)
    ap.add_argument("--noise", type=float, default=0.1, help="DART: prob. of a random steer bin")
    ap.add_argument("--eval-frac", type=float, default=0.25, help="fraction of karts always driven by the student")
    ap.add_argument("--w-z", type=float, default=0.5)
    ap.add_argument("--w-aux", type=float, default=0.5)
    ap.add_argument("--difficulty", default="2,3")
    ap.add_argument("--laps", default="1,2,3")
    ap.add_argument("--min-fill", type=int, default=20_000)
    ap.add_argument("--sync-every", type=int, default=100, help="updates between actor refreshes")
    ap.add_argument("--auto-rescue", type=float, default=1.5, help="same guard as the teacher/agent (0=off)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    st = Status(out, f"distill:{out.name}", total=args.total_updates, unit="updates")
    dev = "cuda"
    torch.backends.cudnn.benchmark = True

    teacher = load_teacher(args.teacher, dev).eval()
    student = StudentNet(pretrained=args.init is None).to(dev).to(memory_format=torch.channels_last)
    if args.init:
        student.load_state_dict(torch.load(args.init, map_location=dev)["model"])
    else:
        student.init_head_from_teacher(teacher)
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)

    st.update(0, phase="starting simulators")
    env = VecRace(args.workers, args.learners, seed=17, render=True, img_size=(IMG_W, IMG_H),
                  laps_choices=[int(x) for x in args.laps.split(",")],
                  difficulty_choices=[int(x) for x in args.difficulty.split(",")],
                  reward={"auto_rescue_s": args.auto_rescue})
    N = env.n
    ring = Ring(args.ring, env.obs.shape[1], 64)
    is_eval = np.zeros(N, bool)
    is_eval[np.random.default_rng(0).permutation(N)[:max(1, int(N * args.eval_frac))]] = True
    shared = {"update": 0, "stop": False, "env_steps": 0, "error": None}
    student_eps = collections.deque(maxlen=200)
    mixed_eps = collections.deque(maxlen=200)
    # The collector drives with a separate eval-mode copy (BatchNorm uses running stats, as in the deployed
    # agent), refreshed every --sync-every updates; training never blocks on it.
    actor = copy.deepcopy(student).eval()
    act_lock = threading.Lock()

    def collector():
        try:
            last_ids = np.full((N, N_FRAMES - 1), -1, np.int64)     # history pointers per agent
            prev_act = np.zeros((N, 8), np.float32)
            rng = np.random.default_rng(1)
            obs, valid, rgb = env.obs, env.valid, env.rgb
            while not shared["stop"]:
                beta = max(args.beta_end, args.beta_start - (args.beta_start - args.beta_end)
                           * shared["update"] / max(args.beta_updates, 1))
                with torch.no_grad():
                    t_obs = torch.from_numpy(obs).to(dev)
                    t_logits, _ = teacher.logits(t_obs)
                    t_z = teacher.encoder(t_obs)
                    t_probs = torch.cat([F.softmax(l, -1) for l in t_logits], -1)
                    t_act = torch.stack([l.argmax(-1) for l in t_logits], -1).cpu().numpy()
                    hist_frames = np.empty((N, N_FRAMES, IMG_H, IMG_W, 3), np.uint8)
                    hist_frames[:, 0] = rgb
                    # history comes from the ring (frames written earlier for the same agent)
                    for k in range(N_FRAMES - 1):
                        h = last_ids[:, k]
                        ok = h >= max(0, ring.count - ring.cap)
                        hist_frames[:, k + 1] = np.where(ok[:, None, None, None], ring.frame[h % ring.cap], rgb)
                    with act_lock:
                        s_act = actor.act(torch.from_numpy(hist_frames).to(dev),
                                            torch.from_numpy(prev_act).to(dev), greedy=False).cpu().numpy()
                use_teacher = (rng.random(N) < beta) & ~is_eval
                act = np.where(use_teacher[:, None], t_act, s_act)
                noisy = (rng.random(N) < args.noise) & ~is_eval
                act[noisy, 0] = rng.integers(0, 9, noisy.sum())
                # store labelled frames of valid agents
                v = np.nonzero(valid)[0]
                if len(v):
                    ids = ring.add(rgb[v], last_ids[v], prev_act[v], t_probs[v].cpu().numpy().astype(np.float16),
                                   t_z[v].cpu().numpy().astype(np.float16), obs[v].astype(np.float16))
                    last_ids[v, 1:] = last_ids[v, :-1]
                    last_ids[v, 0] = ids
                obs, valid, rew, done, infos = env.step(act)
                rgb = env.rgb
                for i in range(N):
                    prev_act[i] = index_to_prev(act[i])
                # episode bookkeeping: infos come in agent order of the done flags
                done_idx = np.nonzero(done)[0]
                for i, info in zip(done_idx, infos):
                    (student_eps if is_eval[i] else mixed_eps).append(info)
                reset = done | ~valid
                last_ids[reset] = -1
                prev_act[reset] = 0
                shared["env_steps"] += len(v)
        except Exception as e:  # surface collector errors in the main thread
            import traceback
            shared["error"] = traceback.format_exc()

    th = threading.Thread(target=collector, daemon=True)
    th.start()

    batches = queue.Queue(maxsize=4)

    def sampler():
        margin = N * (N_FRAMES + 2)
        while not shared["stop"]:
            if ring.count < args.min_fill:
                time.sleep(1)
                continue
            b = ring.sample(args.batch, margin=margin)
            if b is None:
                time.sleep(0.5)
                continue
            b = [torch.from_numpy(x).pin_memory() for x in b]
            while not shared["stop"]:
                try:
                    batches.put(b, timeout=1)
                    break
                except queue.Full:
                    pass

    samplers = [threading.Thread(target=sampler, daemon=True) for _ in range(2)]
    for t in samplers:
        t.start()
    t0 = time.time()
    last_save = time.time()
    stats = collections.defaultdict(lambda: collections.deque(maxlen=200))
    best = -1e9
    try:
        while shared["update"] < args.total_updates:
            if shared["error"]:
                raise RuntimeError("collector failed:\n" + shared["error"])
            if ring.count < args.min_fill:
                st.update(0, phase=f"filling buffer {ring.count:,}/{args.min_fill:,}",
                          env_steps=shared["env_steps"], fps=shared["env_steps"] / (time.time() - t0))
                time.sleep(5)
                continue
            try:
                batch = batches.get(timeout=5)
            except queue.Empty:
                continue
            frames, prev, probs, tz, tobs = [x.to(dev, non_blocking=True) for x in batch]
            student.train()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, z, aux = student(frames, prev)
            logits = [l.float() for l in logits]
            off, kl = 0, 0.0
            for l in logits:
                n = l.shape[-1]
                p = probs[:, off:off + n]
                kl = kl + (p * (torch.log(p + 1e-8) - F.log_softmax(l, -1))).sum(-1).mean()
                off += n
            lz = F.mse_loss(z.float(), tz)
            laux = F.smooth_l1_loss(aux.float()[:, :-8], tobs[:, :-8])
            loss = kl + args.w_z * lz + args.w_aux * laux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            shared["update"] += 1
            u = shared["update"]
            if u % args.sync_every == 0:
                with act_lock:
                    actor.load_state_dict(student.state_dict())
            with torch.no_grad():
                agree = float(np.mean([(l.argmax(-1) == p.argmax(-1)).float().mean().item()
                                       for l, p in zip(logits[:2], (probs[:, :9], probs[:, 9:12]))]))
            for k, v in (("kl", kl.item()), ("z_mse", lz.item()), ("aux", laux.item()), ("agree_steer_acc", agree)):
                stats[k].append(v)
            if u % 50 == 0:
                m = {k: float(np.mean(v)) for k, v in stats.items()}
                m.update(fps=shared["env_steps"] / (time.time() - t0), buffer=min(ring.count, ring.cap),
                         beta=max(args.beta_end, args.beta_start - (args.beta_start - args.beta_end) * u / args.beta_updates))
                if student_eps:
                    m.update(student_finish=float(np.mean([e["finished"] for e in student_eps])),
                             student_pos=float(np.mean([e["position"] for e in student_eps])),
                             student_win=float(np.mean([e["finished"] and e["position"] == 1 for e in student_eps])),
                             student_eps=len(student_eps))
                st.update(u, phase="training", **m)
                if u % 500 == 0:
                    print(f"upd {u} " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                                 for k, v in m.items()), flush=True)
            if time.time() - last_save > 300:
                last_save = time.time()
                ck = {"model": student.state_dict(), "update": shared["update"]}
                torch.save(ck, out / "last.pt")
                if len(student_eps) >= 40:
                    score = float(np.mean([e["finished"] for e in student_eps])) * 2 - \
                        float(np.mean([e["position"] for e in student_eps]))
                    if score > best:
                        best = score
                        torch.save(ck, out / "best.pt")
        st.finish()
    except Exception as e:
        st.finish("failed", error=repr(e)[:300])
        raise
    finally:
        shared["stop"] = True
        th.join(30)
        torch.save({"model": student.state_dict(), "update": shared["update"]}, out / "last.pt")
        env.close()


if __name__ == "__main__":
    main()
