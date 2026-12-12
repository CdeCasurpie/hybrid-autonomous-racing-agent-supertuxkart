"""Online DAgger distillation for StudentNetV2 (bigger CNN + GRU memory + future-prediction aux).

Like distill.py, but the RAM ring stores, for every entry, a pointer to the previous entry of the same kart, so the
trainer can rebuild contiguous SEQUENCES (truncated BPTT with burn-in) for the recurrent student.

python -m mkagent.distill2 --teacher runs/teacher_F17M.pt --out runs/student2_A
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

from .features import ACTION_NVEC, index_to_prev
from .model import load_teacher
from .status import Status
from .student2 import DEFAULT_ARCH, StudentNetV2
from .vec_env import VecRace

NA = sum(ACTION_NVEC)


class SeqRing:
    def __init__(self, cap, h, w, obs_dim, z_dim):
        self.cap = cap
        self.frame = np.zeros((cap, h, w, 3), np.uint8)
        self.back = np.full(cap, -1, np.int64)        # global id of the previous entry of the same kart (-1 = start)
        self.prev = np.zeros((cap, 8), np.float32)
        self.probs = np.zeros((cap, NA), np.float16)
        self.z = np.zeros((cap, z_dim), np.float16)
        self.obs = np.zeros((cap, obs_dim), np.float16)
        self.prio = np.ones(cap, np.float32)          # >1 = hard state (off-road, stuck, disagreement, pre-rescue)
        self.count = 0
        self.lock = threading.Lock()

    def add(self, frames, back, prev, probs, z, obs, prio=None):
        n = len(frames)
        with self.lock:
            ids = np.arange(self.count, self.count + n)
            s = ids % self.cap
            self.frame[s] = frames; self.back[s] = back; self.prev[s] = prev
            self.probs[s] = probs; self.z[s] = z; self.obs[s] = obs
            self.prio[s] = 1.0 if prio is None else prio
            self.count += n
        return ids

    hard_w = 1.0

    def mark_before(self, gid, steps, value):
        """Raise priority of the `steps` entries preceding global id `gid` along its kart chain (pre-failure)."""
        with self.lock:
            oldest = self.count - self.cap
            cur = gid
            for _ in range(steps):
                if cur < max(0, oldest):
                    break
                self.prio[cur % self.cap] = max(self.prio[cur % self.cap], value)
                cur = self.back[cur % self.cap]

    def sample(self, batch, length, n_frames, margin):
        with self.lock:
            hi = self.count
        lo = max(0, hi - self.cap + margin)
        if hi - lo < batch * 4:
            return None
        oldest = hi - self.cap + margin
        S = np.full((batch, length), -1, np.int64)
        if self.hard_w > 1.0:
            cand = np.random.randint(lo, hi, batch * 8)      # prioritized: oversample hard states, keep diversity
            w = self.prio[cand % self.cap].astype(np.float64)
            S[:, -1] = np.random.choice(cand, batch, p=w / w.sum())
        else:
            S[:, -1] = np.random.randint(lo, hi, batch)
        for k in range(length - 2, -1, -1):          # walk back along each kart's chain
            nxt = S[:, k + 1]
            ok = nxt >= 0
            b = np.where(ok, self.back[np.where(ok, nxt, 0) % self.cap], -1)
            S[:, k] = np.where(b >= max(0, oldest), b, -1)
        valid = S >= 0
        Sf = np.where(valid, S, S[:, -1:])          # padded positions point to a real entry (masked later)
        idx = Sf % self.cap
        h, w = self.frame.shape[1:3]
        frames = np.empty((batch, length, n_frames, h, w, 3), np.uint8)
        frames[:, :, 0] = self.frame[idx]
        cur = Sf
        for f in range(1, n_frames):                 # frame stacking from the same chain
            b = self.back[cur % self.cap]
            cur = np.where(b >= max(0, oldest), b, cur)
            frames[:, :, f] = self.frame[cur % self.cap]
        return (frames, self.prev[idx], self.probs[idx].astype(np.float32), self.z[idx].astype(np.float32),
                self.obs[idx].astype(np.float32), valid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default=None)
    ap.add_argument("--backbone", default=DEFAULT_ARCH["backbone"])
    ap.add_argument("--img-w", type=int, default=DEFAULT_ARCH["img_w"])
    ap.add_argument("--img-h", type=int, default=DEFAULT_ARCH["img_h"])
    ap.add_argument("--frames", type=int, default=DEFAULT_ARCH["frames"])
    ap.add_argument("--gru", type=int, default=DEFAULT_ARCH["gru"])
    ap.add_argument("--fut-k", type=int, default=DEFAULT_ARCH["fut_k"])
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--learners", type=int, default=4)
    ap.add_argument("--ring", type=int, default=100_000)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--burn-in", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16, help="sequences per batch")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--total-updates", type=int, default=200_000)
    ap.add_argument("--beta-start", type=float, default=0.5)
    ap.add_argument("--beta-end", type=float, default=0.05)
    ap.add_argument("--beta-updates", type=int, default=20_000)
    ap.add_argument("--noise", type=float, default=0.15)
    ap.add_argument("--eval-frac", type=float, default=0.25)
    ap.add_argument("--w-z", type=float, default=0.5)
    ap.add_argument("--w-aux", type=float, default=0.5)
    ap.add_argument("--w-fut", type=float, default=0.25)
    ap.add_argument("--difficulty", default="2,3")
    ap.add_argument("--laps", default="1,2,3")
    ap.add_argument("--min-fill", type=int, default=20_000)
    ap.add_argument("--auto-rescue", type=float, default=1.5)
    ap.add_argument("--reward", default="{}", help="extra RewardCfg (e.g. drift/nitro hold macros of the teacher)")
    ap.add_argument("--sync-every", type=int, default=100)
    ap.add_argument("--hard-w", type=float, default=1.0, help="sampling weight of hard states (1 = uniform)")
    ap.add_argument("--max-replay", type=float, default=0.0,
                    help="cap on (trained frames / collected frames); 0 = no cap. Throttles training so it cannot outrun the collector")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    st = Status(out, f"distill2:{out.name}", total=args.total_updates, unit="updates")
    dev = "cuda"
    torch.backends.cudnn.benchmark = True
    arch = {"backbone": args.backbone, "img_w": args.img_w, "img_h": args.img_h, "frames": args.frames,
            "gru": args.gru, "fut_k": args.fut_k}
    teacher = load_teacher(args.teacher, dev).eval()
    student = StudentNetV2(arch, pretrained=args.init is None).to(dev)
    if args.init:
        student.load_state_dict(torch.load(args.init, map_location=dev)["model"])
    else:
        student.init_head_from_teacher(teacher)
    actor = copy.deepcopy(student).eval()
    act_lock = threading.Lock()
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)

    st.update(0, phase="starting simulators")
    env = VecRace(args.workers, args.learners, seed=41, render=True, img_size=(args.img_w, args.img_h),
                  laps_choices=[int(x) for x in args.laps.split(",")],
                  difficulty_choices=[int(x) for x in args.difficulty.split(",")],
                  reward={"auto_rescue_s": args.auto_rescue, **json.loads(args.reward)})
    N = env.n
    ring = SeqRing(args.ring, args.img_h, args.img_w, env.obs.shape[1], 64)
    ring.hard_w = args.hard_w
    is_eval = np.zeros(N, bool)
    is_eval[np.random.default_rng(0).permutation(N)[:max(1, int(N * args.eval_frac))]] = True
    shared = {"update": 0, "stop": False, "env_steps": 0, "error": None}
    student_eps = collections.deque(maxlen=200)
    hstats = collections.Counter()

    def collector():
        try:
            last = np.full(N, -1, np.int64)
            prev = np.zeros((N, 8), np.float32)
            h = torch.zeros(1, N, args.gru, device=dev)
            rng = np.random.default_rng(1)
            obs, valid, rgb = env.obs, env.valid, env.rgb
            hist = np.repeat(rgb[:, None], args.frames, 1)
            while not shared["stop"]:
                beta = max(args.beta_end, args.beta_start - (args.beta_start - args.beta_end)
                           * shared["update"] / max(args.beta_updates, 1))
                with torch.no_grad():
                    t_obs = torch.from_numpy(obs).to(dev)
                    tl, _ = teacher.logits(t_obs)
                    t_z = teacher.encoder(t_obs)
                    t_probs = torch.cat([F.softmax(l, -1) for l in tl], -1)
                    # teacher interventions are SAMPLED (greedy teachers drive worse: measured on m04)
                    t_act = torch.stack([torch.distributions.Categorical(logits=l).sample() for l in tl], -1).cpu().numpy()
                    t_steer_p = F.softmax(tl[0], -1).cpu().numpy()
                    with act_lock, torch.autocast("cuda", dtype=torch.bfloat16):
                        sl, h = actor.step(torch.from_numpy(hist).to(dev), torch.from_numpy(prev).to(dev), h)
                    s_act = torch.stack([torch.distributions.Categorical(logits=l.float()).sample() for l in sl],
                                        -1).cpu().numpy()
                use_t = (rng.random(N) < beta) & ~is_eval
                act = np.where(use_t[:, None], t_act, s_act)
                noisy = (rng.random(N) < args.noise) & ~is_eval
                act[noisy, 0] = rng.integers(0, 9, noisy.sum())
                v = np.nonzero(valid)[0]
                if len(v):
                    off, slow = obs[v, 58] < 0.5, np.abs(obs[v, 52]) < 0.1                # verified offsets
                    dis = t_steer_p[v, s_act[v, 0]] < 0.05      # teacher gives <5% to the student's steer bin
                    hard = off | slow | dis
                    hstats["off"] += int(off.sum()); hstats["slow"] += int(slow.sum())
                    hstats["dis"] += int(dis.sum()); hstats["any"] += int(hard.sum()); hstats["n"] += len(v)
                    ids = ring.add(rgb[v], last[v], prev[v], t_probs[v].cpu().numpy().astype(np.float16),
                                   t_z[v].cpu().numpy().astype(np.float16), obs[v].astype(np.float16),
                                   np.where(hard, args.hard_w, 1.0).astype(np.float32))
                    last[v] = ids
                obs, valid, rew, done, infos = env.step(act)
                rgb = env.rgb
                if args.hard_w > 1.0 and getattr(env, "forced", None) is not None:
                    for i in np.nonzero(env.forced[:, 6])[0]:          # auto-rescue fired: the 3 s before it are hard
                        hstats["rescue"] += 1
                        if last[i] >= 0:
                            ring.mark_before(int(last[i]), 90, args.hard_w)
                for i, info in zip(np.nonzero(done)[0], infos):
                    if is_eval[i]:
                        student_eps.append(info)
                for i in range(N):
                    prev[i] = index_to_prev(act[i])
                reset = done | ~valid
                last[reset] = -1
                prev[reset] = 0
                h[:, torch.from_numpy(reset).to(dev)] = 0
                hist = np.concatenate([rgb[:, None], hist[:, :-1]], 1)
                hist[reset] = np.repeat(rgb[reset][:, None], args.frames, 1)
                shared["env_steps"] += len(v)
        except Exception:
            import traceback
            shared["error"] = traceback.format_exc()

    threading.Thread(target=collector, daemon=True).start()
    batches = queue.Queue(maxsize=3)

    def sampler():
        margin = N * (args.seq_len + args.frames + 2)
        while not shared["stop"]:
            if ring.count < args.min_fill:
                time.sleep(1); continue
            b = ring.sample(args.batch, args.seq_len, args.frames, margin)
            if b is None:
                time.sleep(0.5); continue
            b = [torch.from_numpy(x).pin_memory() if x.dtype != bool else torch.from_numpy(x) for x in b]
            while not shared["stop"]:
                try:
                    batches.put(b, timeout=1); break
                except queue.Full:
                    pass

    for _ in range(3):
        threading.Thread(target=sampler, daemon=True).start()
    t0, last_save, best = time.time(), time.time(), -1e9
    stats = collections.defaultdict(lambda: collections.deque(maxlen=200))
    K, Lb = args.fut_k, args.burn_in
    try:
        while shared["update"] < args.total_updates:
            if shared["error"]:
                raise RuntimeError("collector failed:\n" + shared["error"])
            if ring.count < args.min_fill:
                st.update(0, phase=f"filling buffer {ring.count:,}/{args.min_fill:,}",
                          fps=shared["env_steps"] / (time.time() - t0)); time.sleep(5); continue
            if args.max_replay > 0 and shared["update"] * args.batch * args.seq_len > \
                    args.max_replay * max(shared["env_steps"] - args.min_fill, 1):
                time.sleep(0.05); continue                       # let the collector catch up (fresh data)
            try:
                frames, prev, probs, tz, tobs, valid = batches.get(timeout=5)
            except queue.Empty:
                continue
            frames, prev, probs, tz, tobs = [x.to(dev, non_blocking=True) for x in (frames, prev, probs, tz, tobs)]
            valid = valid.to(dev)
            student.train()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                res, _ = student(frames, prev)
            mask = valid.clone(); mask[:, :Lb] = False                  # burn-in steps only warm the GRU
            mf = mask.float(); denom = mf.sum().clamp(min=1)
            kl, off = 0.0, 0
            for l, n in zip(res["logits"], ACTION_NVEC):
                p = probs[..., off:off + n]; off += n
                kl = kl + ((p * (torch.log(p + 1e-8) - F.log_softmax(l.float(), -1))).sum(-1) * mf).sum() / denom
            lz = (((res["z"].float() - tz) ** 2).mean(-1) * mf).sum() / denom
            la = ((F.smooth_l1_loss(res["aux"].float()[..., :-8], tobs[..., :-8], reduction="none").mean(-1)) * mf).sum() / denom
            fm = (mask[:, :-K] & valid[:, K:]).float()                    # future target must exist in the same chain
            lf = ((F.smooth_l1_loss(res["fut"].float()[:, :-K, :-8], tobs[:, K:, :-8], reduction="none").mean(-1)) * fm).sum() \
                / fm.sum().clamp(min=1)
            loss = kl + args.w_z * lz + args.w_aux * la + args.w_fut * lf
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0); opt.step()
            shared["update"] += 1
            u = shared["update"]
            if u % args.sync_every == 0:
                with act_lock:
                    actor.load_state_dict(student.state_dict())
            for k_, v_ in (("kl", kl.item()), ("z", lz.item()), ("aux", la.item()), ("fut", lf.item())):
                stats[k_].append(v_)
            if u % 50 == 0:
                m = {k_: float(np.mean(v_)) for k_, v_ in stats.items()}
                m.update(fps=shared["env_steps"] / (time.time() - t0), buffer=min(ring.count, ring.cap))
                if hstats["n"]:
                    m.update(hard_off=hstats["off"] / hstats["n"], hard_slow=hstats["slow"] / hstats["n"],
                             hard_dis=hstats["dis"] / hstats["n"], hard_any=hstats["any"] / hstats["n"],
                             rescues_seen=hstats["rescue"],
                             upd_per_s=u / (time.time() - t0))
                if student_eps:
                    m.update(student_finish=float(np.mean([e["finished"] for e in student_eps])),
                             student_pos=float(np.mean([e["position"] for e in student_eps])),
                             student_win=float(np.mean([e["finished"] and e["position"] == 1 for e in student_eps])),
                             student_rescues=float(np.mean([e.get("rescues", 0) for e in student_eps])),
                             student_eps=len(student_eps))
                st.update(u, phase="training", **m)
                if u % 500 == 0:
                    print(f"upd {u} " + " ".join(f"{k_}={v_:.4f}" if isinstance(v_, float) else f"{k_}={v_}"
                                                 for k_, v_ in m.items()), flush=True)
            if time.time() - last_save > 300:
                last_save = time.time()
                ck = {"model": student.state_dict(), "arch": student.arch, "update": u}
                torch.save(ck, out / "last.pt")
                if len(student_eps) >= 40:
                    score = float(np.mean([e["finished"] for e in student_eps])) * 2 - \
                        float(np.mean([e["position"] for e in student_eps]))
                    if score > best:
                        best = score
                        torch.save(ck, out / "best.pt")
        st.finish()
    except Exception as e:
        st.finish("failed", error=repr(e)[:300]); raise
    finally:
        shared["stop"] = True
        torch.save({"model": student.state_dict(), "arch": student.arch, "update": shared["update"]}, out / "last.pt")
        env.close()


if __name__ == "__main__":
    main()
