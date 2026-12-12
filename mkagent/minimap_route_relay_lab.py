"""Paired solo Relevo vs. RGB junction memory; native state only scores runs."""
import argparse
from collections import Counter
import json
import os
import subprocess
import sys

from .minimap_relay import Agent as Relevo
from .minimap_route_relay import Agent


def race(track, seed, laps, seconds, mode):
    from stk_agent.config import Participant, RaceSettings
    from stk_agent.backend import PySTKBackend

    settings = RaceSettings(track=track, seed=seed, laps=laps, num_karts=1,
                            max_seconds=max(120., seconds))
    agent = (Relevo if mode == "original" else Agent)(
        dict(device="cpu", route_shadow=mode == "shadow"))
    engine = PySTKBackend(settings)
    owners, reasons = Counter(), Counter()
    lap_ends, samples = [], []
    offroad = rescues = 0
    first_gas = None
    try:
        snap = engine.reset(settings, [Participant("ego", 0, kart="amanda")])["snapshot"]
        for tick in range(round(seconds*30)):
            k = snap["state"]["karts"][0]
            lap = max(0, int(k["finished_laps"]))
            if lap > len(lap_ends):
                lap_ends.append(dict(lap=lap, t=round(tick/30, 3), offroad_ticks=offroad,
                                     neural_frames=owners["neural"]))
            if k["has_finished_race"] or not snap["running"]:
                break
            action = agent.act(snap["rgb"]["ego"])
            if first_gas is None and action["acceleration"] > 0.:
                first_gas = round(tick/30, 3)
            if snap["state"]["phase"] in ("GO_PHASE", "MUSIC_PHASE", "RACE_PHASE"):
                owners[agent.mode] += 1
                offroad += not k["is_on_road"]
            if agent.mode == "neural":
                reasons[agent.reason] += 1
            rescues += action["rescue"]
            if tick % 150 == 0:
                samples.append([tick/30, int(k["node"]), round(float(k["overall_distance"]), 1)])
            engine.step({"ego": action}, render=False)
            snap = engine.step({"ego": action}, render=True)
        k = snap["state"]["karts"][0]
        memory = getattr(agent, "route_memory", None)
        return dict(mode=mode, track=track, seed=seed, laps=laps,
                    finished=bool(k["has_finished_race"]), lap_ends=lap_ends,
                    offroad_ticks=offroad, rescues=rescues, owners=owners,
                    first_gas_s=first_gas,
                    neural_reasons=reasons, samples=samples,
                    memory=dict(memory.counts) if memory is not None else {},
                    decisions=memory.decisions if memory is not None else [])
    finally:
        engine.close()
        agent.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--track", default="zengarden")
    p.add_argument("--seed", type=int, default=187)
    p.add_argument("--laps", type=int, default=2)
    p.add_argument("--seconds", type=float, default=103.)
    p.add_argument("--mode", nargs="+", choices=("original", "shadow", "memory"),
                   default=("original", "shadow", "memory"))
    a = p.parse_args()
    os.environ.pop("DISPLAY", None)
    os.environ.pop("WAYLAND_DISPLAY", None)
    if len(a.mode) > 1:
        # Native initialization is process-scoped. Keep one simulator at a
        # time, but do not reuse the process across independent conditions.
        for mode in a.mode:
            cmd = [sys.executable, "-B", "-m", __spec__.name,
                   "--track", a.track, "--seed", str(a.seed), "--laps", str(a.laps),
                   "--seconds", str(a.seconds), "--mode", mode]
            subprocess.run(cmd, check=True)
        return
    import torch
    torch.set_num_threads(1)
    for mode in a.mode:
        print(json.dumps(race(a.track, a.seed, a.laps, a.seconds, mode)), flush=True)


if __name__ == "__main__":
    main()
