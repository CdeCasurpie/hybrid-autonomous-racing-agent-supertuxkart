"""Turn recorded HUMAN episodes (stk_agent collect format) into teacher BC data: features -> human action indices.

python -m mkagent.human_dataset --episodes <dir> [<dir> ...] --out human_bc.npz
Uses the same kart_features() the teacher sees, at policy rate (every 2 ticks), driving phases only.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import h5py
import numpy as np

from .features import TrackInfo, index_to_prev, kart_features, native_to_index

DRIVING = {"GO_PHASE", "MUSIC_PHASE", "RACE_PHASE"}
NAMES = ("steer", "acceleration", "brake", "nitro", "drift", "fire", "rescue")


def episode_samples(ep_dir, stride=2):
    meta = json.loads((ep_dir / "meta.json").read_text())
    slot = int(meta["human_slot"])
    s = meta["settings"]
    with np.load(ep_dir / "track.npz") as t:
        tinfo = TrackInfo({k: t[k] for k in t.files})
    X, A = [], []
    with h5py.File(ep_dir / "data.h5", "r") as f:
        acts = f["actions/value"][:]
        phases = f["frames/phase"][:].astype(str)
        offs = f["privileged/state_offsets"][:]
        raw = f["privileged/state_bytes"]
        prev = np.zeros(8, np.float32)
        for t in range(0, len(acts), stride):
            if phases[t] not in DRIVING:
                continue
            state = json.loads(bytes(raw[offs[t]:offs[t + 1]]).decode("utf-8"))
            if not any(k["id"] == slot for k in state["karts"]):
                continue
            me = next(k for k in state["karts"] if k["id"] == slot)
            if me.get("has_finished_race"):
                break
            x = kart_features(state, tinfo, slot, prev, s["num_karts"], s["laps"])
            a = native_to_index({**dict(zip(NAMES, acts[t].tolist())), "look_back": 0})
            X.append(x); A.append(a)
            prev = index_to_prev(a)
    return np.asarray(X, np.float16), np.asarray(A, np.int8), meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", nargs="+", required=True, help="directories containing episode folders")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    Xs, As, info = [], [], []
    for root in args.episodes:
        for m in sorted(glob.glob(f"{root}/*/meta.json")):
            ep = Path(m).parent
            try:
                X, A, meta = episode_samples(ep)
            except Exception as e:  # skip broken episodes but report them
                print(f"skip {ep.name}: {e!r}")
                continue
            if len(X) == 0:
                print(f"skip {ep.name}: no driving samples")
                continue
            r = meta.get("result") or {}
            info.append({"episode": ep.name, "track": meta["settings"]["track"], "samples": len(X),
                         "finished": r.get("finished"), "position": r.get("native_position")})
            Xs.append(X); As.append(A)
            print(f"{ep.name} {meta['settings']['track']}: {len(X)} samples, pos {r.get('native_position')}")
    X, A = np.concatenate(Xs), np.concatenate(As)
    np.savez_compressed(args.out, obs=X, act=A)
    Path(args.out).with_suffix(".json").write_text(json.dumps(info, indent=1))
    print(f"total {len(X):,} samples from {len(info)} episodes -> {args.out}")


if __name__ == "__main__":
    main()
