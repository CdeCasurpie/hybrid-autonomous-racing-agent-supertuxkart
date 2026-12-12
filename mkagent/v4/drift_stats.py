"""Native d3 applied drift-button duty cycle and contiguous hold durations."""
import argparse
import json
from pathlib import Path

import numpy as np

PHASES = ("GO_PHASE", "MUSIC_PHASE", "RACE_PHASE")


def summarize(race):
    meta = json.loads((race/"manifest.json").read_text())
    durations, hold, total, drift_steps, previous = [],0,0,0,None
    for path in sorted(race.glob("chunk_*.npz")):
        with np.load(path) as z:
            ticks, actions = z["applied_tick"],z["applied"]
        states = race / path.name.replace("chunk_", "state_").replace(".npz",".jsonl")
        with states.open() as rows:
            for t, action, line in zip(ticks, actions, rows, strict=True):
                row = json.loads(line)
                if row["tick"] != t:
                    raise ValueError(f"Tick mismatch: {race}")
                if row["state"]["phase"] not in PHASES:
                    continue
                active = bool(action[4])
                if hold and (not active or t != previous+1):
                    durations.append(hold/60)
                    hold = 0
                hold += active
                total += 1
                drift_steps += active
                previous = t
    if hold:
        durations.append(hold/60)
    return dict(track=meta["track"],seed=meta["seed"],n_ticks=total,drift_ticks=drift_steps,
                duty_cycle=drift_steps/total,holds_s=durations)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    a = p.parse_args()
    print(json.dumps([summarize(x.parent) for x in sorted(a.root.glob("*/manifest.json"))]))
