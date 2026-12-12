"""Closed-loop evaluation of a teacher checkpoint: 1 teacher kart vs 7 built-in bots, greedy actions.

python -m mkagent.eval_teacher --ckpt runs/teacher_bc/teacher_bc.pt --races 42 --out runs/eval_bc
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import torch

from .collect_bots import TRAIN_TRACKS as TRACKS
from .model import TeacherNet, load_teacher
from .status import Status
from .vec_env import VecRace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--races", type=int, default=42)
    ap.add_argument("--workers", type=int, default=21)
    ap.add_argument("--learners", type=int, default=1)
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--difficulty", type=int, default=2)
    ap.add_argument("--sample", action="store_true", help="sample instead of greedy")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tracks", nargs="+", default=None)
    ap.add_argument("--binary-greedy", action="store_true", help="sample steer/accel, argmax the 6 buttons")
    ap.add_argument("--auto-rescue", type=float, default=0.0, help="seconds stuck before forced rescue (0=off)")
    args = ap.parse_args()
    out = Path(args.out)
    st = Status(out, f"eval:{out.name}", total=args.races * args.learners, unit="karts")
    dev = args.device
    net = load_teacher(args.ckpt, dev).eval()
    env = VecRace(args.workers, args.learners, seed=args.seed, laps_choices=[args.laps],
                  difficulty_choices=[args.difficulty], max_seconds=600.0,
                  reward={"auto_rescue_s": args.auto_rescue}, tracks=args.tracks)
    results = []
    obs = env.obs
    try:
        while len(results) < args.races * args.learners:
            with torch.no_grad():
                if args.binary_greedy:
                    logits, _ = net.logits(torch.from_numpy(obs).to(dev))
                    act = torch.stack([torch.distributions.Categorical(logits=l).sample() if i < 2 else l.argmax(-1)
                                       for i, l in enumerate(logits)], -1).cpu().numpy()
                else:
                    act = net.act(torch.from_numpy(obs).to(dev), greedy=not args.sample).cpu().numpy()
            obs, valid, rew, done, infos = env.step(act)
            results.extend(infos)
            if infos:
                fin = [r for r in results if r["finished"]]
                st.update(len(results), phase="racing", finish_rate=len(fin) / len(results),
                          mean_pos=float(np.mean([r["position"] for r in results])),
                          win_rate=float(np.mean([r["finished"] and r["position"] == 1 for r in results])))
    finally:
        env.close()
    by_track = collections.defaultdict(list)
    for r in results:
        by_track[r["track"]].append(r)
    summary = {
        "races": len(results),
        "finish_rate": float(np.mean([r["finished"] for r in results])),
        "mean_pos": float(np.mean([r["position"] for r in results])),
        "win_rate": float(np.mean([r["finished"] and r["position"] == 1 for r in results])),
        "podium_rate": float(np.mean([r["finished"] and r["position"] <= 3 for r in results])),
        "per_track": {t: {"n": len(v), "mean_pos": float(np.mean([x["position"] for x in v])),
                          "finish": float(np.mean([x["finished"] for x in v]))} for t, v in sorted(by_track.items())},
    }
    (out / "summary.json").write_text(json.dumps({"summary": summary, "results": results}, indent=2))
    print(json.dumps(summary, indent=2))
    st.finish(**{k: v for k, v in summary.items() if k != "per_track"})


if __name__ == "__main__":
    main()
