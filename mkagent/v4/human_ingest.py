"""Hash-check published human races and convert them for isolated V4 BC."""
import argparse
import json
from pathlib import Path

import cv2
import h5py
import numpy as np

from ..features import BINARY_NAMES, index_to_prev, native_to_index


def indices(x):
    return native_to_index(dict(zip(("steer","acceleration",*BINARY_NAMES), x)))


def convert(path, out):
    from stk_agent.dataset import Episode
    from stk_agent.recording import validate_episode
    check = validate_episode(path, verify_hashes=True)
    if not check["valid"]:
        raise ValueError(check["errors"])
    ep = Episode(path, include_optional=True)
    if ep.meta["source"] != "human":
        raise ValueError("Not a human demonstration")
    if ep.settings["tick_hz"] != 60:
        raise ValueError("Expected 60 Hz simulation")
    slot = ep.settings["player_slot"]
    data = {k:[] for k in ("frame","prev","act","t","speed","on_road")}
    drifts = []
    with h5py.File(path/"data.h5","r") as f:
        for row in ep.iter_transitions(privileged=True, phases=("GO_PHASE","MUSIC_PHASE","RACE_PHASE")):
            a = row["frame_id"]
            if row["substeps"] != 2:
                continue
            k = next(k for k in row["privileged"]["karts"] if k["id"]==slot)
            before = ep._actions(f,a-1,a)[0] if a else np.zeros(8)
            drift = row["action_sequence"][:,4].astype(bool)
            drifts.extend((a+i,bool(v)) for i,v in enumerate(drift))
            vals = (cv2.resize(row["observation"],(256,144),interpolation=cv2.INTER_AREA),
                    index_to_prev(indices(before)),indices(row["action"]),a/60,k["speed"],k["is_on_road"])
            for name,v in zip(data,vals):
                data[name].append(v)
    if len(data["t"]) < 96:
        raise ValueError("Fewer than 96 usable 30 Hz decisions")
    path_out = out/(path.name+".npz")
    with path_out.open("xb") as f:
        np.savez_compressed(f,**{k:np.asarray(v) for k,v in data.items()}, source="human",
                            seed=int(ep.settings["seed"]),track=ep.settings["track"],episode_id=ep.meta["episode_id"])
    print(json.dumps(dict(episode=path.name, samples=len(data["t"]), seed=ep.settings["seed"],
                          track=ep.settings["track"], drift_fraction=float(np.mean([v for _,v in drifts])),
                          offroad_fraction=float(np.mean(~np.asarray(data["on_road"],bool))))),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--limit",type=int)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    for path in sorted(a.root.rglob("READY.json"))[:a.limit]:
        if not (a.out/(path.parent.name+".npz")).exists():
            convert(path.parent,a.out)
