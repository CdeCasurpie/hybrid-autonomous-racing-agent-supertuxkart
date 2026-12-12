"""Measure recorded human races from synchronized 60 Hz state/actions."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np


def spans(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(edges[::2], edges[1::2])


def race(path):
    m = json.loads((path/"meta.json").read_text())
    slot = m.get("human_slot",m["settings"]["player_slot"])
    with h5py.File(path/"data.h5","r") as f:
        a = f["actions/value"][:]
        ids = f["rgb/frame_id"][:]
        if not np.all(np.diff(ids)>0) or ids[0]<0 or ids[-1]>len(a):
            raise ValueError(f"Invalid RGB/action alignment: {path}")
        offsets = f["privileged/state_offsets"][:]
        buf = f["privileged/state_bytes"][:].tobytes()
    active = [[], [], [], []]
    splits, last_lap = [],0
    begin = None
    for i in range(len(offsets)-1):
        row = json.loads(buf[offsets[i]:offsets[i+1]])
        if row["phase"] not in ("GO_PHASE","MUSIC_PHASE","RACE_PHASE"):
            continue
        k = next(z for z in row["karts"] if z["id"]==slot)
        if begin is None:
            begin = i
        lap = int(k["finished_laps"])
        if lap > last_lap:
            splits.append(float(k["finish_time"]) if k["has_finished_race"] else (i-begin)/60)
            last_lap = lap
        if k["has_finished_race"] or i>=len(a):
            break
        for seq,v in zip(active,(float(k["speed"]),not k["is_on_road"],a[i,4]>0,a[i,6]>0)):
            seq.append(v)
    speed, off, drift, rescue = map(np.asarray,active)
    if m["result"]["finished"] and len(splits)<m["settings"]["laps"]:
        splits.append(m["result"]["finish_time"])
    off_episodes = [(a,b) for a,b in spans(off) if b-a>=15]
    recovery = [(b-a)/60 for a,b in off_episodes if b+30<=len(off) and not off[b:b+30].any()]
    return dict(race=path.name, seed=m["settings"]["seed"], track=m["settings"]["track"],
                difficulty=m["settings"]["difficulty"], slot=slot, **m["result"],
                lap_times=np.diff([0.]+splits).tolist(), active_ticks=len(drift),
                applied_drift_ticks=int(drift.sum()), drift_holds_s=[(b-a)/60 for a,b in spans(drift)],
                speed_mean_m_s=float(speed.mean()),speed_p95_m_s=float(np.quantile(speed,.95)),
                offroad_s=float(off.sum()/60),offroad_episodes=len(off_episodes),recoveries_s=recovery,
                rescue_presses=sum(1 for _ in spans(rescue)),rgb_steps=int(len(ids)),
                rgb_gaps=int((np.diff(ids)!=2).sum()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    a=p.parse_args()
    print(json.dumps([race(x.parent) for x in sorted(a.root.glob("*/READY.json"))],indent=2))
