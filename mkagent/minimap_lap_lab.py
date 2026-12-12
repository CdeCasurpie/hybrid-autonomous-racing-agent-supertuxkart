"""Evaluate solo laps and paired features without native state in the controller."""
import argparse
from collections import Counter, deque
import json
from math import isfinite
from pathlib import Path

import cv2 as cv
import numpy as np
from stk_agent.backend import PySTKBackend
from stk_agent.config import Participant, RaceSettings
from stk_agent.types import Action

from .bench_difficulty import settings_with_difficulty
from .minimap_d3 import VisualD3Config, VisualD3Pulse, make_visual_d3_driver, new_map_memory
from .minimap_fast import PaceConfig, make_fast_driver, save_trajectory
from .minimap_lap import make_lap_driver
from .minimap_pulse import GAS, StraightPulse, observe_start
from .minimap_speed import read_speed_m_s
from .minimap_start import MarkerTemplates, crop_hud, templates
from .minimap_validate import Reference


def race(backend, detector, rear, track, kart, seed, seconds, repel, debug=False,
         pace=None, trajectory=None, laps=1, micro_splits=False, visual_d3=None,
         bots=0, difficulty=3, slot=0):
    paced = pace is not None or visual_d3 is not None
    settings = RaceSettings(track=track, kart=kart, num_karts=bots+1, seed=seed, laps=laps)
    if bots:
        settings = settings_with_difficulty(settings, difficulty)
    backend.reset(settings, [Participant("ego", slot, kart=kart)])
    ref = Reference(track)
    names, history, pulse, drive = [], [], None, None
    samples = deque(maxlen=48)
    fusion = new_map_memory(visual_d3, detector)
    stats = Counter()
    per_lap = [Counter() for _ in range(laps)]
    lap_ends, checkpoints, drift_bouts = [], [], []
    previous_drift = False
    skid_factor_max = 0.
    gauge_errors, velocities, sector_times = [], [], []
    track_length = float(backend.track["length"])
    progress = 0.
    stall = 0
    for tick in range(int((seconds+10)*settings.policy_hz)):
        gas, steer = drive.action() if drive else (GAS if pulse else 0., 0.)
        action = Action(acceleration=gas, steer=steer, brake=bool(paced and drive and drive.brake),
                        drift=bool(paced and drive and drive.drift),
                        rescue=bool(visual_d3 and drive and drive.rescue))
        backend.step({"ego": action}, render=False)
        snap = backend.step({"ego": action}, render=True)
        rgb = snap["rgb"]["ego"]
        frame = cv.cvtColor(rgb, cv.COLOR_RGB2BGR)
        hud = crop_hud(frame)
        k = next(k for k in snap["state"]["karts"] if k["id"] == slot)
        if drive:
            # action() has already selected the command for this frame.
            used_memory = bool(pace and drive.memory_preview is not None and drive.target_speed > 0)
            drive.observe(hud, gas, steer, frame=frame)
            stats["reason:"+drive.reason] += 1
            stats["marker"] += drive.motion.sensor is not None
            stats["offroad"] += not k["is_on_road"]
            stats["brake"] += action.brake
            stats["drift"] += action.drift
            if visual_d3:
                stats["rescue"] += action.rescue
            skid_factor = float(k["skeed_factor"] or 0)
            skid_factor_max = max(skid_factor_max, skid_factor)
            stats["skid"] += skid_factor > 1.05
            stats["skid_rising"] += action.drift and skid_factor > 1.05
            stats["front"] += drive.front.center is not None
            stats["front_adjusted"] += drive.front.center is not None and abs(drive.front.force) > .04
            xy = ref.project(np.asarray(k["location"])[[0, 2]])
            distance_to_mask = drive.map.outside_px(xy)
            stats["outside_mask"] += distance_to_mask > 0
            stats["outside_mask_2px"] += distance_to_mask > 2
            along = float(k["overall_distance"])
            v = float(k["speed"])
            clock = float(snap["state"]["time"])
            counts = per_lap[min(len(lap_ends), laps-1)]
            counts["steps"] += 1
            counts["offroad"] += not k["is_on_road"]
            counts["drift"] += action.drift
            counts["skid"] += skid_factor > 1.05
            counts["memory"] += used_memory
            if action.drift and not previous_drift:
                drift_bouts.append(dict(start_s=clock, start_m=along, start_speed=v,
                                        side=int(np.sign(steer)), peak_skid=skid_factor))
            elif action.drift and drift_bouts:
                drift_bouts[-1]["peak_skid"] = max(drift_bouts[-1]["peak_skid"], skid_factor)
            if previous_drift and not action.drift:
                drift_bouts[-1].update(end_s=clock, end_m=along, end_speed=v)
                if visual_d3 and visual_d3.sustained:
                    drift_bouts[-1]["release_reason"] = drive.drift_trial.release_reason
            previous_drift = action.drift
            while micro_splits and (len(checkpoints)+1)*10 <= min(along, track_length*laps):
                checkpoints.append(dict(m=(len(checkpoints)+1)*10, t=round(clock, 3), v=round(v, 3)))
            lap_count = min(laps, max(0, int(k["finished_laps"])))
            if lap_count > len(lap_ends):
                end = float(k["finish_time"]) if k["has_finished_race"] else clock
                lap_ends.append(end)
            gauge = drive.gauge if paced else read_speed_m_s(rgb)
            velocities.append(v)
            if gauge is not None and 0 <= v < 39:
                gauge_errors.append(abs(gauge-v))
            while len(sector_times) < 4*laps and along >= track_length*(len(sector_times)+1)/4:
                sector_times.append(clock)
            if along > progress+.4:
                progress, stall = along, 0
            else:
                stall += 1
            if debug and drive.steps % 30 == 0:
                print("DBG", drive.steps/30, drive.reason, round(along, 1), bool(k["is_on_road"]),
                      "truth", xy.round(1), "estimate", drive.motion.x.round(2),
                      "goal", drive.goal, "steer", round(steer, 2), "force", round(drive.front.force, 2),
                      "road-center", drive.front.center,
                      "v / target", round(v, 1), round(drive.target_speed, 1) if paced else None,
                      flush=True)
            if (k["has_finished_race"] or not snap["running"]
                    or drive.steps >= seconds*settings.policy_hz or stall >= 5*settings.policy_hz):
                finished = bool(k["has_finished_race"])
                if finished and len(sector_times) == 4*laps-1:
                    sector_times.append(float(k["finish_time"]))
                elif finished and len(sector_times) == 4*laps:
                    sector_times[-1] = float(k["finish_time"])
                if previous_drift and drift_bouts and "end_s" not in drift_bouts[-1]:
                    drift_bouts[-1].update(end_s=clock, end_m=along, end_speed=v, open_end=True)
                saved = None
                if trajectory is not None and pace and finished:
                    saved = str(save_trajectory(trajectory, drive, track, kart, seed, pace.allow_brake))
                return dict(track=track, kart=kart, seed=seed, repulsion=repel, fast=pace is not None,
                            bots=bots, difficulty=difficulty if bots else None, slot=slot,
                            native_position=k.get("position"),
                            visual_d3=visual_d3 is not None,
                            observed_map=bool(fusion),
                            map_pixels=int(fusion.road.sum()) if fusion else None,
                            map_added=fusion.added if fusion else None,
                            map_removed=fusion.removed if fusion else None,
                            d3_drift=visual_d3.drift if visual_d3 else None,
                            d3_sustained=bool(visual_d3 and visual_d3.sustained),
                            d3_countersteer_ticks=drive.countersteer_ticks if visual_d3 else None,
                            d3_drift_reasons=drive.drift_reasons if visual_d3 else None,
                            requested_laps=laps, memory=bool(pace and pace.memory),
                            memory_pace=bool(pace and pace.memory_pace),
                            drift=bool((pace and pace.drift) or (visual_d3 and visual_d3.drift != "off")),
                            drift_hold=float(pace.drift_hold) if pace else None,
                            brake=bool(pace and pace.allow_brake),
                            finished=finished, laps=int(k["finished_laps"]),
                            finish_time=float(k["finish_time"]) if finished else None,
                            elapsed=float(snap["state"]["time"]), distance=along,
                            track_length=track_length, steps=drive.steps,
                            stall=stall/settings.policy_hz, stats=dict(stats),
                            mean_speed_m_s=float(np.mean(velocities)),
                            speed_gauge_samples=len(gauge_errors),
                            speed_gauge_mae_m_s=float(np.mean(gauge_errors)) if gauge_errors else None,
                            speed_gauge_p95_m_s=float(np.percentile(gauge_errors, 95)) if gauge_errors else None,
                            scale_px_per_m=drive.scale.value if paced else None,
                            reference_px_per_m=ref.scale,
                            sector_times_s=np.round(np.diff([0.]+sector_times), 3).tolist(),
                            lap_times_s=np.round(np.diff([0.]+lap_ends), 3).tolist(),
                            per_lap=[dict(c) for c in per_lap],
                            memory_nodes=len(drive.memory.points) if pace and drive.memory else 0,
                            memory_report=drive.memory_report if pace else None,
                            memory_checks=drive.memory_checks if pace else 0,
                            memory_used=drive.memory_uses if pace else 0,
                            hud_lap_reads=drive.lap_reads if pace else 0,
                            hud_lap_attempts=drive.lap_attempts if pace else 0,
                            hud_lap=drive.lap_reader.lap if pace else None,
                            skid_ticks=stats["skid"], drift_ticks=stats["drift"],
                            skid_factor_max=skid_factor_max,
                            drift_bouts=drift_bouts, checkpoints=checkpoints,
                            trajectory_file=saved)
        elif pulse:
            if pulse.observe(rgb, hud):
                if visual_d3:
                    drive = make_visual_d3_driver(pulse, samples, detector, settings.policy_hz,
                                                   repel, visual_d3, fusion)
                else:
                    drive = (make_fast_driver(pulse, samples, detector, settings.policy_hz, repel, pace)
                             if pace else make_lap_driver(pulse, samples, detector, settings.policy_hz, repel))
                if drive is None:
                    break
        else:
            _, name, marker, ms = observe_start(rgb, tick, detector, rear, names, history)
            history = history[-5:]
            if marker is not None:
                pulse_type = VisualD3Pulse if visual_d3 else StraightPulse
                pulse = pulse_type(detector, name, marker, ms, settings.policy_hz)
        if not drive and tick % 6 == 0:
            samples.append(hud.copy())
            if fusion is not None:
                fusion.observe(hud, pulse.marker if pulse else None)
    return dict(track=track, kart=kart, seed=seed, bots=bots, slot=slot, error="No completed trial")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tracks", nargs="+", default=["ampfing"])
    p.add_argument("--karts", nargs="+", default=["amanda"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seconds", type=float, help="Timeout after calibration (default: 150 s/lap)")
    p.add_argument("--laps", type=int, choices=(1, 2, 3))
    p.add_argument("--no-repulsion", action="store_true")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--visual-d3", action="store_true", help="Experimental RGB d3-style planner")
    p.add_argument("--d3-drift", choices=("off", "short", "auto"), help="Visual d3 drift policy (default: off)")
    p.add_argument("--d3-sustained", action="store_true", help="Use the new sustained-skid planner")
    p.add_argument("--d3-no-countersteer", action="store_true", help="Ablate countersteering in --d3-sustained")
    p.add_argument("--visual-map", action="store_true", help="Build a persistent RGB map with occlusion masks")
    p.add_argument("--bots", type=int, choices=range(8), default=0)
    p.add_argument("--difficulty", type=int, choices=range(4), default=3)
    p.add_argument("--slot", type=int, help="Ego grid slot (default: back of the grid)")
    p.add_argument("--fast-brake", action="store_true")
    feature = p.add_mutually_exclusive_group()
    feature.add_argument("--memory", action="store_true", help="Reuse the first visual lap in a three-lap race")
    feature.add_argument("--drift", action="store_true", help="Experimental isolated drift requests")
    p.add_argument("--memory-pace", action="store_true",
                   help="Also cap pace with the remembered first lap (requires --memory)")
    p.add_argument("--drift-hold", type=float,
                   help="Maximum drift request in seconds (default: .34; 1.1 reaches the first bonus)")
    p.add_argument("--micro-splits", action="store_true", help="Score time and speed every 10 native track meters")
    p.add_argument("--cruise", type=float, default=PaceConfig.cruise)
    p.add_argument("--trajectory-dir", type=Path, help="Save visual paths of completed fast laps only")
    a = p.parse_args()
    slot = a.bots if a.slot is None else a.slot
    if not 0 <= slot <= a.bots:
        p.error("--slot must select a kart in the grid")
    if a.visual_d3 and a.fast:
        p.error("--visual-d3 and --fast are separate controllers")
    if (a.d3_drift is not None or a.d3_sustained or a.visual_map) and not a.visual_d3:
        p.error("--d3-drift, --d3-sustained and --visual-map require --visual-d3")
    if a.d3_no_countersteer and not a.d3_sustained:
        p.error("--d3-no-countersteer requires --d3-sustained")
    if (a.fast_brake or a.trajectory_dir or a.memory or a.drift or a.memory_pace
            or a.drift_hold is not None) and not a.fast:
        p.error("--fast-brake, --memory, --drift and --trajectory-dir require --fast")
    if a.memory_pace and not a.memory:
        p.error("--memory-pace requires --memory")
    if a.drift_hold is not None and not a.drift:
        p.error("--drift-hold requires --drift")
    if not isfinite(a.cruise) or not 5 <= a.cruise <= 16:
        p.error("--cruise must be in [5, 16] px/s")
    drift_hold = .34 if a.drift_hold is None else a.drift_hold
    if not isfinite(drift_hold) or not .1 <= drift_hold <= 1.2:
        p.error("--drift-hold must be in [.1, 1.2] s")
    laps = a.laps or (3 if a.memory else 1)
    if a.memory and laps != 3:
        p.error("--memory currently requires the 3-lap HUD")
    seconds = a.seconds if a.seconds is not None else 150*laps
    if not isfinite(seconds) or seconds <= 0:
        p.error("--seconds must be positive and finite")
    pace = (PaceConfig(cruise=a.cruise, allow_brake=a.fast_brake, memory=a.memory,
                       memory_pace=a.memory_pace, drift=a.drift, drift_hold=drift_hold)
            if a.fast else None)
    visual_d3 = (VisualD3Config(drift=a.d3_drift or ("auto" if a.d3_sustained else "off"),
                                traffic=bool(a.bots), sustained=a.d3_sustained,
                                countersteer=not a.d3_no_countersteer, observed_map=a.visual_map)
                 if a.visual_d3 else None)
    detector = MarkerTemplates()
    rear = list(templates(Path("research_v4/kart_gallery/sin_fondo")))
    backend = PySTKBackend(RaceSettings())
    try:
        for track in a.tracks:
            for kart in a.karts:
                result = race(backend, detector, rear, track, kart, a.seed, seconds, not a.no_repulsion,
                              a.debug, pace, a.trajectory_dir, laps, a.micro_splits,
                              visual_d3, a.bots, a.difficulty, slot)
                print(json.dumps(result), flush=True)
    finally:
        backend.close()


if __name__ == "__main__":
    main()
