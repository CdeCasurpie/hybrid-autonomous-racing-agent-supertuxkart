"""Full RGB + 60 Hz applied-control and state rows, with explicit observation ticks."""
import argparse
import json
from pathlib import Path

import numpy as np

from ..bench_difficulty import settings_with_difficulty
from ..vec_env import make_backend

CONTROLS = ("steer", "acceleration", "brake", "nitro", "drift", "fire", "rescue", "look_back")


def native_action(b, slot):
    action = b.race.get_kart_action(slot)
    return [float(getattr(action, k, 0)) for k in CONTROLS]


def main(a):
    from stk_agent.config import Participant

    out = a.out / f"{a.track}_s{a.seed}_slot0"
    out.mkdir(parents=True, exist_ok=False)
    b = make_backend(render=True)
    s = settings_with_difficulty(b.settings, 3, track=a.track, seed=a.seed, num_karts=8, laps=3, max_seconds=300)
    frames, ids, rows, used = [], [], [], []
    slot, part = 0, 0

    def flush():
        nonlocal part
        if not rows:
            return
        with (out / f"chunk_{part:04d}.npz").open("xb") as f:
            np.savez_compressed(f, rgb=np.asarray(frames), rgb_tick=np.asarray(ids), applied=np.asarray(used),
                                applied_tick=np.arange(tick-len(rows)+1,tick+1))
        with (out / f"state_{part:04d}.jsonl").open("x") as f:
            f.writelines(row + "\n" for row in rows)
        frames.clear(); ids.clear(); rows.clear(); used.clear()
        part += 1

    def jsonify(v):
        if isinstance(v, (np.ndarray, np.generic)):
            return v.tolist()
        raise TypeError(type(v))

    try:
        b.reset(s, [Participant("obs", slot, kind="bot", observe=True)])
        for tick in range(1, 300 * 60 + 1):
            snap = b.step({}, render=tick % 2 == 0)
            used.append(native_action(b, slot))
            st = snap["state"]
            me = next(k for k in st["karts"] if k["id"] == slot)
            rows.append(json.dumps({"tick": tick, "state": st}, default=jsonify, separators=(",", ":")))
            if "obs" in snap.get("rgb", {}):
                frame = snap["rgb"]["obs"]
                if frame.shape != (360,640,3):
                    raise ValueError(frame.shape)
                frames.append(frame.copy()); ids.append(tick)
            if tick % 256 == 0:
                flush()
            if me["has_finished_race"] or not snap["running"]:
                break
        flush()
        (out / "manifest.json").write_text(json.dumps(dict(track=a.track, seed=a.seed, slot=slot,
            difficulty=3, frames_shape=[360,640,3], action_columns=CONTROLS, requested=None,
            requested_reason="Native bot does not expose pre-physics requests", tick_hz=60,
            action_alignment="Applied[t] produced state[t] and RGB[t]; predict Applied[t+1] from RGB[t]",
            finished=bool(me["has_finished_race"]), position=int(me["position"]), ticks=tick), indent=2))
    finally:
        b.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--track", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args())
