"""Closed-loop evaluation of a visual student: 1 student kart vs 7 bots, RGB only (+ auto-rescue guard).

Same seeds/conditions as eval_teacher (VecRace seed), so student and teacher results are comparable.
python -m mkagent.eval_student --ckpt runs/student_F1/last.pt --out runs/eval_studentF1_d2 --races 24
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import torch

from .features import index_to_prev
from .status import Status
from .student import IMG_H, IMG_W, N_FRAMES, StudentNet
from .student2 import StudentNetV2
from .vec_env import VecRace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--races", type=int, default=24)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--difficulty", type=int, default=2)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--auto-rescue", type=float, default=1.5)
    ap.add_argument("--submission", default=None,
                    help="dir with submission/agent.py: drive each kart with the graded Agent class on full 640x360 RGB, "
                         "its own image-based rescue guard, and NO simulator auto-rescue")
    ap.add_argument("--num-karts", type=int, default=8, help="karts per race (1 = solo, no traffic)")
    ap.add_argument("--manifest", default=None, help="JSON list of explicit race configs (paired evaluation)")
    ap.add_argument("--record", default=None, help="npz: per call the Agent's own pred_on/pred_speed + privileged truth (calibration only)")
    ap.add_argument("--agent-config", default="{}", help="extra JSON config for the submission Agent")
    ap.add_argument("--h-reset", type=int, default=0, help="v2: zero the GRU state every N steps (0=never)")
    args = ap.parse_args()
    out = Path(args.out)
    st = Status(out, f"eval_student:{out.name}", total=args.races, unit="karts")
    dev = "cuda"
    if args.submission:
        return run_submission(args, st, out)
    ck = torch.load(args.ckpt, map_location=dev)
    v2 = "gru" in (ck.get("arch") or {})
    if v2:
        net = StudentNetV2(ck["arch"], pretrained=False).to(dev).eval()
        nf, iw, ih = net.arch["frames"], net.arch["img_w"], net.arch["img_h"]
    else:
        net, nf, iw, ih = StudentNet(pretrained=False).to(dev).eval(), N_FRAMES, IMG_W, IMG_H
    net.load_state_dict(ck["model"])
    sched, ids = load_schedule(args); seen = set()
    env = VecRace(args.workers, 1, num_karts=args.num_karts, seed=args.seed, laps_choices=[args.laps], difficulty_choices=[args.difficulty],
                  max_seconds=600.0, render=True, img_size=(iw, ih), schedule=sched,
                  reward={"auto_rescue_s": args.auto_rescue})
    N = env.n
    hist = [[] for _ in range(N)]
    prev = np.zeros((N, 8), np.float32)
    h = torch.zeros(1, N, net.arch["gru"], device=dev) if v2 else None
    results = []
    rgb, valid = env.rgb, env.valid
    try:
        while len(results) < args.races:
            frames = np.empty((N, nf, ih, iw, 3), np.uint8)
            for i in range(N):
                hist[i] = ([rgb[i]] + hist[i])[:nf]
                stack = hist[i] + [hist[i][-1]] * (nf - len(hist[i]))
                frames[i] = np.stack(stack)
            with torch.no_grad():
                if v2:
                    step_i = locals().get("step_i", 0) + 1
                    if args.h_reset and step_i % args.h_reset == 0:
                        h.zero_()
                    logits, h = net.step(torch.from_numpy(frames).to(dev), torch.from_numpy(prev).to(dev), h)
                else:
                    logits, _, _ = net(torch.from_numpy(frames).to(dev), torch.from_numpy(prev).to(dev))
                if args.temperature > 0:
                    act = torch.stack([torch.multinomial(torch.softmax(l / args.temperature, -1), 1)[:, 0]
                                       for l in logits], -1)
                else:
                    act = torch.stack([l.argmax(-1) for l in logits], -1)
            act = act.cpu().numpy()
            _, valid, _, done, infos = env.step(act)
            rgb = env.rgb
            for i in range(N):
                prev[i] = index_to_prev(act[i])
                if done[i] or not valid[i]:
                    hist[i], prev[i] = [], 0
                    if v2:
                        h[:, i] = 0
            collect(results, infos, ids, seen)
            if infos:
                st.update(len(results), phase="racing",
                          finish_rate=float(np.mean([r["finished"] for r in results])),
                          mean_pos=float(np.mean([r["position"] for r in results])),
                          win_rate=float(np.mean([r["finished"] and r["position"] == 1 for r in results])))
    finally:
        env.close()
    results = results[:args.races]
    summary = {
        "races": len(results),
        "finish_rate": float(np.mean([r["finished"] for r in results])),
        "mean_pos": float(np.mean([r["position"] for r in results])),
        "win_rate": float(np.mean([r["finished"] and r["position"] == 1 for r in results])),
        "podium_rate": float(np.mean([r["finished"] and r["position"] <= 3 for r in results])),
        "rescues": float(np.mean([r.get("rescues", 0) for r in results])),
        "agent_rescues": float(np.mean([r.get("agent_rescues", 0) for r in results])),
        "offtrack_s": float(np.mean([r.get("offtrack_s", 0) for r in results])),
        "time": float(np.mean([r.get("time", 0) for r in results])),
        "positions": sorted(collections.Counter(r["position"] for r in results).items()),
    }
    (out / "summary.json").write_text(json.dumps({"summary": summary, "results": results}, indent=2))
    print(json.dumps(summary))
    st.finish(**{k: v for k, v in summary.items() if k != "positions"})


def load_schedule(args):
    """manifest -> (schedule {wid: [specs]}, set of ids). Specs are dealt round-robin to workers."""
    if not args.manifest:
        return None, None
    man = json.load(open(args.manifest))
    sched = {}
    for i, sp in enumerate(man):
        sched.setdefault(str(i % args.workers), []).append(sp)
    args.races = len(man)
    return sched, {sp["id"] for sp in man}


def collect(results, infos, ids, seen):
    """Append infos; with a manifest keep only manifest races, first result per id (restarts may rerun one)."""
    for x in infos:
        if ids is None:
            results.append(x)
        elif x.get("race_id") in ids and x["race_id"] not in seen:
            seen.add(x["race_id"]); results.append(x)


def summarize(results, out, st):
    summary = {
        "races": len(results),
        "finish_rate": float(np.mean([r["finished"] for r in results])),
        "mean_pos": float(np.mean([r["position"] for r in results])),
        "win_rate": float(np.mean([r["finished"] and r["position"] == 1 for r in results])),
        "podium_rate": float(np.mean([r["finished"] and r["position"] <= 3 for r in results])),
        "rescues": float(np.mean([r.get("rescues", 0) for r in results])),
        "offtrack_s": float(np.mean([r.get("offtrack_s", 0) for r in results])),
        "time": float(np.mean([r.get("time", 0) for r in results])),
        "positions": sorted(collections.Counter(r["position"] for r in results).items()),
    }
    (out / "summary.json").write_text(json.dumps({"summary": summary, "results": results}, indent=2))
    print(json.dumps(summary))
    st.finish(**{k: v for k, v in summary.items() if k != "positions"})


def run_submission(args, st, out):
    """Competition path: one submission Agent per kart, act(full RGB) -> action dict, guard inside the agent."""
    import sys
    from .features import native_to_index
    sched, ids = load_schedule(args); seen = set()
    env = VecRace(args.workers, 1, num_karts=args.num_karts, seed=args.seed, laps_choices=[args.laps], difficulty_choices=[args.difficulty],
                  max_seconds=600.0, render=True, img_size=(640, 360), schedule=sched,
                  reward={"auto_rescue_s": 0.0, "stuck_terminate_s": 1e9})   # competition: no env guard, no early stop
    sys.path.append(args.submission)          # after spawning workers, and last: dev mkagent keeps precedence
    import agent as sub_agent
    N = env.n
    agents = [sub_agent.Agent({"checkpoint": args.ckpt, "temperature": args.temperature, "seed": i,
                               **json.loads(args.agent_config)}) for i in range(N)]
    results, rgb = [], env.rgb
    presses = np.zeros(N, int)
    rec = {k: [] for k in ("p_on", "v_hat", "on", "v", "valid", "ep")} if args.record else None
    ep, nxt = np.arange(N), N
    try:
        while len(results) < args.races:
            act = np.stack([native_to_index(agents[i].act(rgb[i])) for i in range(N)])
            presses += act[:, 6] > 0
            if rec is not None:                    # the deployed Agent's own predictions, actions untouched
                rec["p_on"].append([getattr(a_, "pred_on", np.nan) for a_ in agents])
                rec["v_hat"].append([getattr(a_, "pred_speed", np.nan) for a_ in agents])
                rec["on"].append(env.obs[:, 58] > 0.5); rec["v"].append(env.obs[:, 52] * 30)
                rec["valid"].append(env.valid.copy()); rec["ep"].append(ep.copy())
            _, valid, _, done, infos = env.step(act)
            rgb = env.rgb
            for i, info in zip(np.nonzero(done)[0], infos):       # infos are ordered like the done karts
                info["agent_rescues"] = int(presses[i])
                info["guards"] = dict(getattr(agents[i], "guard_log", {}))
            for i in range(N):
                if done[i] or not valid[i]:
                    agents[i].reset(); presses[i] = 0
                    if done[i]:
                        ep[i] = nxt; nxt += 1
            collect(results, infos, ids, seen)
            if infos:
                st.update(len(results), phase="racing",
                          finish_rate=float(np.mean([r["finished"] for r in results])),
                          mean_pos=float(np.mean([r["position"] for r in results])))
    finally:
        env.close()
    if rec is not None:
        np.savez_compressed(args.record, **{k: np.array(v) for k, v in rec.items()})
    summarize(results[:args.races], out, st)


if __name__ == "__main__":
    main()
