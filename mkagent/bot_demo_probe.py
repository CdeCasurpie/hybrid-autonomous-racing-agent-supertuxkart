"""Feasibility probe for d3-bot imitation: ~N RGB/action pairs from ONE difficulty-3 bot seen through ITS OWN camera.

The observed kart is Participant(kind="bot", observe=True): STK's AI drives it, we only render its camera. Per policy
step (2 engine ticks, 30 Hz) we store the 640x360 frame rendered on the 2nd tick (exactly what an agent sees at
decision time) and race.get_kart_action(slot) on BOTH ticks.

Checks reported:
  * sync      : how often the two ticks inside one policy step carry different controls (what a 30 Hz policy
                cannot reproduce; the label is the 1st tick's control, applied for both ticks)
  * quantize  : steer / accel error of native -> our discrete bins -> back (ACTION_NVEC bins)
  * camera    : the frame really is the bot's view (mean |delta| vs the previous frame > 0 while driving, and the
                bot's speed > 0 in the same step)
Saves an npz (frames JPEG-compressed, actions as discrete indices + raw floats, speed, track) for later use.

python -m mkagent.bot_demo_probe --pairs 5000 --tracks fortmagma zengarden olivermath --out probe.npz
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np

from .bench_difficulty import settings_with_difficulty
from .features import ACCEL_BINS, STEER_BINS, index_to_action, native_to_index
from .vec_env import make_backend


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=5000)
    ap.add_argument("--tracks", nargs="+", default=["fortmagma", "zengarden", "olivermath", "ravenbridge_mansion"])
    ap.add_argument("--difficulty", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from stk_agent.config import Participant
    b = make_backend(render=True)
    frames, idx, raw, speed, trk, mism, dpix = [], [], [], [], [], 0, []
    bin_mism, dsteer = np.zeros(8), []
    steps = 0
    seed = 0
    while len(frames) < a.pairs:
        track = a.tracks[seed % len(a.tracks)]
        s = settings_with_difficulty(b.settings, a.difficulty, track=track, seed=700 + seed, laps=1, num_karts=8,
                                     max_seconds=200)
        seed += 1
        r = b.reset(s, [Participant("obs", 0, kind="bot", observe=True)])
        prev_img = None
        for t in range(200 * 30):
            s1 = b.step({}, render=False)
            a1 = b.race.get_kart_action(0)
            n1 = (a1.steer, a1.acceleration, a1.brake, a1.nitro, a1.drift, a1.fire)
            s2 = b.step({}, render=True)
            a2 = b.race.get_kart_action(0)
            n2 = (a2.steer, a2.acceleration, a2.brake, a2.nitro, a2.drift, a2.fire)
            k0 = next(k for k in s2["state"]["karts"] if k["id"] == 0)
            if s2["state"]["phase"] not in ("GO_PHASE", "MUSIC_PHASE", "RACE_PHASE") or "obs" not in s2.get("rgb", {}):
                continue
            if k0["has_finished_race"] or not s2.get("running", True):
                break
            img = s2["rgb"]["obs"]
            steps += 1
            mism += int(n1 != n2)
            bin_mism += native_to_index(a1) != native_to_index(a2)
            dsteer.append(abs(a1.steer - a2.steer))
            if prev_img is not None:
                dpix.append(float(np.abs(img[::8, ::8].astype(int) - prev_img[::8, ::8].astype(int)).mean()))
            prev_img = img
            frames.append(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1])
            idx.append(native_to_index(a1)); raw.append([a1.steer, a1.acceleration]); speed.append(k0["speed"])
            trk.append(track)
            if len(frames) >= a.pairs:
                break
    b.close()
    idx, raw, speed = np.array(idx), np.array(raw, np.float32), np.array(speed, np.float32)
    back = np.array([[index_to_action(i)["steer"], index_to_action(i)["acceleration"]] for i in idx], np.float32)
    err = np.abs(back - raw)
    print(f"pairs {len(frames)} from {seed} races; tracks {sorted(set(trk))}")
    print(f"SYNC raw: two ticks differ (any float): {mism / max(steps, 1):.3f}; |d steer| mean {np.mean(dsteer):.4f} "
          f"p95 {np.percentile(dsteer, 95):.4f}")
    names = ("steer", "accel", "brake", "nitro", "drift", "fire", "rescue", "look_back")
    print("SYNC per discrete head (fraction of steps whose BIN changes between the two ticks): " +
          ", ".join(f"{n} {v / max(steps, 1):.3f}" for n, v in zip(names, bin_mism)))
    print(f"QUANTIZE: steer |err| mean {err[:, 0].mean():.3f} max {err[:, 0].max():.3f} (bins {len(STEER_BINS)}); "
          f"accel |err| mean {err[:, 1].mean():.3f} (bins {ACCEL_BINS.tolist()})")
    print(f"CAMERA: mean |dpixel| between consecutive frames {np.mean(dpix):.2f} (0 = frozen); bot speed mean "
          f"{speed.mean():.1f} m/s, frames with speed>5: {np.mean(speed > 5):.2f}")
    print("action marginals: steer bins", np.bincount(idx[:, 0], minlength=9).tolist(), " drift", idx[:, 4].mean().round(3),
          " nitro", idx[:, 3].mean().round(3), " brake", idx[:, 2].mean().round(3))
    np.savez_compressed(a.out, frames=np.array(frames, dtype=object), idx=idx, raw=raw, speed=speed, track=np.array(trk))
    print("saved", a.out)


if __name__ == "__main__":
    main()
