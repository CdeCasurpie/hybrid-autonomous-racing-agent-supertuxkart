"""Population-Based Training controller for the privileged teacher (runs on 001).

Members are ordinary `train_ppo --pbt-dir ...` jobs spread over the nodes. Every `--interval` seconds:
  1. read each member's member.json (published every --pbt-every PPO updates),
  2. fitness = -mean_pos + 3*win_rate + finish_rate over the episodes since its last instruction
     (all members race against the same bot difficulty, so it is comparable),
  3. the bottom quartile (with enough episodes) copies a random top-quartile member's weights ("exploit")
     and perturbs lr / entropy / reward weights x0.8 or x1.25 ("explore"),
  4. the best member's checkpoint is archived as the champion.

python -m mkagent.pbt --members 001:m01 001:m02 009:m03 ... --interval 1800
"""
from __future__ import annotations

import argparse
import json
import random
import shlex
import subprocess
import time
from pathlib import Path

from .status import Status

ROOT = "/data/mariokar/runs/pbt"
ALIAS = {"001": None, "009": "n009", "015": "n015", "021": "n021"}       # None = local (controller host)
MUTABLE_REWARD = ("overtake", "finish_per_place", "time_cost", "offtrack", "stuck", "rescue", "nitro_use", "item_use", "drift_hold_steps", "nitro_hold_steps")


def sh(host, cmd, timeout=60):
    alias = ALIAS[host]
    full = ["bash", "-c", cmd] if alias is None else ["ssh", "-o", "BatchMode=yes", "-x", alias, cmd]
    r = subprocess.run(full, capture_output=True, text=True, timeout=timeout)
    return r.stdout


def copy_ckpt(src_host, src_path, dst_host, dst_path):
    a, b = ALIAS[src_host], ALIAS[dst_host]
    if a is None and b is None:
        subprocess.run(["cp", src_path, dst_path], check=True)
    else:
        s = src_path if a is None else f"{a}:{src_path}"
        d = dst_path if b is None else f"{b}:{dst_path}"
        subprocess.run(["scp", "-3", "-q", "-o", "BatchMode=yes", s, d], check=True, timeout=120)


def fitness(m, min_eps):
    met = m.get("metrics") or {}
    if met.get("eps", 0) < min_eps or "mean_pos" not in met:
        return None
    return -met["mean_pos"] + 3.0 * met.get("win_rate", 0.0) + met.get("finish_rate", 0.0)


def mutate(m, rng):
    f = lambda v: float(v) * rng.choice((0.8, 1.25))
    reward = dict(m["reward"])
    for k in MUTABLE_REWARD:
        holds = ("drift_hold_steps", "nitro_hold_steps")
        if k in reward or k in ("nitro_use", "item_use") or (k not in holds and rng.random() < 0.3):
            base = reward.get(k, {"overtake": 1.0, "finish_per_place": 5.0, "time_cost": 0.02, "offtrack": 0.1,
                                  "stuck": 0.1, "rescue": 0.5, "nitro_use": 0.05, "item_use": 0.3,
                                  "drift_hold_steps": 30, "nitro_hold_steps": 12}[k])
            reward[k] = round(f(base), 5)
    if reward.get("progress_mode") == "max":
        # championship group: reward consequences (progress, place, time), never button presses
        for k in ("nitro_use", "item_use"):
            reward.pop(k, None)
    return {"lr": min(1e-3, max(2e-5, f(m["lr"]))), "ent": min(0.03, max(5e-4, f(m["ent"]))), "reward": reward}


def main():
    global ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", nargs="+", required=True, help="host:name, e.g. 009:m03")
    ap.add_argument("--interval", type=float, default=1800)
    ap.add_argument("--min-eps", type=int, default=150)
    ap.add_argument("--frac", type=float, default=0.25)
    ap.add_argument("--hours", type=float, default=12)
    ap.add_argument("--root", default="/data/mariokar/runs/pbt")
    args = ap.parse_args()
    ROOT = args.root
    rng = random.Random(0)
    members = [tuple(x.split(":")) for x in args.members]
    Path(ROOT).mkdir(parents=True, exist_ok=True)
    log = open(f"{ROOT}/controller.log", "a")
    st = Status(f"{ROOT}/_controller", "pbt:controller", total=int(args.hours * 3600 / args.interval), unit="rounds")
    best_ever, rnd, t_end = -1e9, 0, time.time() + args.hours * 3600
    while time.time() < t_end:
        wake = time.time() + args.interval
        while time.time() < wake:            # heartbeat so the monitor does not flag the controller as hung
            st.update(rnd, phase=f"esperando ronda {rnd + 1} ({int((wake - time.time()) / 60)} min)")
            time.sleep(min(60, max(1, wake - time.time())))
        rnd += 1
        table = []
        for host, name in members:
            try:
                m = json.loads(sh(host, f"cat {ROOT}/{name}/member.json") or "{}")
            except (json.JSONDecodeError, subprocess.TimeoutExpired):
                m = {}
            if m:
                table.append((host, name, m, fitness(m, args.min_eps)))
        ready = sorted([t for t in table if t[3] is not None], key=lambda t: -t[3])
        lines = [f"round {rnd} {time.strftime('%H:%M')}:"] + [
            f"  {h}:{n} fit={fi:+.3f} pos={m['metrics'].get('mean_pos'):.2f} win={m['metrics'].get('win_rate'):.3f} "
            f"fin={m['metrics'].get('finish_rate'):.2f} eps={m['metrics'].get('eps')} lr={m['lr']:.2e} ent={m['ent']:.4f} "
            f"steps={m['steps']:,}" for h, n, m, fi in ready]
        if len(ready) >= 3:
            h0, n0, m0, f0 = ready[0]
            if f0 > best_ever:
                best_ever = f0
                dst = f"{ROOT}/champion_r{rnd:03d}_{n0}.pt"
                copy_ckpt(h0, f"{ROOT}/{n0}/ckpt.pt", "001", dst)
                copy_ckpt("001", dst, "001", f"{ROOT}/champion.pt")
                (Path(ROOT) / "champion.json").write_text(json.dumps({"round": rnd, "member": f"{h0}:{n0}",
                                                                       "fitness": f0, "member_state": m0}, indent=1))
                lines.append(f"  NEW CHAMPION {h0}:{n0} fit={f0:+.3f} arch={m0.get('arch')} -> {dst}")
            groups = {}
            for t in ready:     # weights can only be copied between members with the same architecture
                key = dict(t[2].get("arch") or {"hidden": 256, "layers": 2})
                key["macros"] = "drift_hold_steps" in (t[2].get("reward") or {})   # macro / no-macro evolve separately
                key["pmode"] = (t[2].get("reward") or {}).get("progress_mode", "delta")
                groups.setdefault(json.dumps(key, sort_keys=True), []).append(t)
            for arch, grp in groups.items():
                if len(grp) < 3:
                    continue
                k = max(1, int(len(grp) * args.frac))
                top, bottom = grp[:k], grp[-k:]
                for hb, nb, mb, fb in bottom:
                    hs, ns, ms, fs = rng.choice(top)
                    if ns == nb:
                        continue
                    src_copy = f"{ROOT}/{nb}/from_{ns}_r{rnd:03d}.pt"
                    copy_ckpt(hs, f"{ROOT}/{ns}/ckpt.pt", hb, src_copy)
                    ins = {"id": f"r{rnd:03d}", "load": src_copy, **mutate(ms, rng), "from": f"{hs}:{ns}"}
                    payload = shlex.quote(json.dumps(ins))
                    sh(hb, f"echo {payload} > {ROOT}/{nb}/instruction.tmp && mv {ROOT}/{nb}/instruction.tmp {ROOT}/{nb}/instruction.json")
                    lines.append(f"  exploit {hb}:{nb} (fit {fb:+.3f}) <- {hs}:{ns} (fit {fs:+.3f}) [{arch}]; lr={ins['lr']:.2e} "
                                 f"ent={ins['ent']:.4f} reward={ins['reward']}")
        else:
            lines.append(f"  only {len(ready)} members ready; waiting")
        log.write("\n".join(lines) + "\n"); log.flush()
        print("\n".join(lines), flush=True)
        st.update(rnd, phase="evolving", members=len(table), ready=len(ready),
                  best_fit=round(ready[0][3], 3) if ready else None,
                  best=f"{ready[0][0]}:{ready[0][1]}" if ready else None,
                  best_pos=ready[0][2]["metrics"].get("mean_pos") if ready else None,
                  best_win=ready[0][2]["metrics"].get("win_rate") if ready else None,
                  champion_fit=round(best_ever, 3))
    st.finish()


if __name__ == "__main__":
    main()
