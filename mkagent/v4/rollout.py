"""One RGB learner per native process; final and reset observations are separate."""
import os
import random
import traceback

import cv2
import numpy as np

from ..bench_difficulty import settings_with_difficulty
from ..features import TrackInfo, index_to_action, index_to_prev, kart_features
from ..vec_env import make_backend
from .ppo_core import ProgressReward, competitive_shaping, race_potential


def worker(pipe, spec):
    for k in ("DISPLAY", "WAYLAND_DISPLAY"):
        os.environ.pop(k, None)
    from stk_agent.config import Participant
    engine = make_backend(True)
    rng = random.Random(spec["seed"])
    try:
        while True:
            nk = 8
            if spec.get("fixed"):
                track, seed, diff, slot, *field = spec["fixed"]
                nk = field[0] if field else 8
            else:
                track, seed = rng.choice(spec["tracks"]), rng.randrange(2**31)
                if spec.get("competitive"):
                    nk,diff = rng.choices([(1,3),(8,2),(8,3)],[2,2,6])[0]
                else:
                    diff = rng.choices([2,3],[3,7])[0]
                slot = rng.randrange(nk)
            s = settings_with_difficulty(engine.settings, diff, track=track, seed=seed, num_karts=nk,
                                         laps=spec["laps"], max_seconds=spec["max_s"])
            r = engine.reset(s, [Participant("v4", slot)])
            info = TrackInfo(r["track"])
            snap = r["snapshot"]
            prev = np.zeros(8, np.float32)
            progress = None
            sums = dict(drift=0, accel=0., brakes=0, offroad=0, rescues=0, drift_off=0,
                        drift_loss=0, drops=0, active=0)
            lap_times, last_lap, start = [], 0, None
            prev_rescue = False
            phi = None
            leader_time = None
            reward_total = np.zeros(3)  # base performance, shaping, costs
            pace = None
            if spec.get("fixed"):
                from .pace import Pace
                pace = Pace(info.length,spec["laps"])
            drift_runs, drift_steps = [], 0
            brake_audit = {k:[0,0] for k in ("straight","approach","curve","unknown")}
            seg = info.nodes[:,1]-info.nodes[:,0]
            headings = np.arctan2(seg[:,0],seg[:,2])
            changes = abs((headings[info.next]-headings+np.pi)%(2*np.pi)-np.pi)
            def category(k):
                j = int(k["node"])
                if not 0<=j<len(seg) or not k["is_on_road"]:
                    return "unknown"
                if changes[j]>=.14:
                    return "curve"
                d=0.
                for _ in range(len(seg)):
                    d+=float(np.linalg.norm(seg[j]))
                    j=info.next[j]
                    if d>25: break
                    if changes[j]>=.14: return "approach"
                return "straight"

            def observe():
                state = snap["state"]
                rgb = cv2.resize(snap["rgb"]["v4"], (256,144), interpolation=cv2.INTER_AREA)
                x = kart_features(state, info, slot, prev, nk, spec["laps"])
                return rgb, x

            pipe.send(("reset", observe()))
            for tick in range(2, int(spec["max_s"] * 60)+1, 2):
                indices = pipe.recv()
                if indices is None:
                    return
                before = next(k for k in snap["state"]["karts"] if k["id"] == slot)
                action = index_to_action(indices)
                engine.step({"v4": action}, render=False)
                snap = engine.step({"v4": action}, render=True)
                prev = index_to_prev(indices)
                after = next(k for k in snap["state"]["karts"] if k["id"] == slot)
                bots = [k for k in snap["state"]["karts"] if k["id"]!=slot]
                completed = [float(k["finish_time"]) for k in bots if k["has_finished_race"]]
                if completed:
                    leader_time = min(completed)
                driving = snap["state"]["phase"] in ("GO_PHASE", "MUSIC_PHASE", "RACE_PHASE")
                finished = bool(after["has_finished_race"])
                timeout = tick >= int(spec["max_s"] * 60)
                done = finished or timeout or not snap["running"]
                score = (0., 0.)
                if driving:
                    if spec.get("brake_audit"):
                        counts = brake_audit[category(before)]
                        counts[0] += 1
                        counts[1] += bool(action["brake"])
                    d0, d1 = map(float, (before["overall_distance"], after["overall_distance"]))
                    if progress is None:
                        progress = ProgressReward(d0)
                        start = tick
                    if pace is not None:
                        clock=float(after["finish_time"]) if finished else (tick-start+2)/60
                        pace.update(d0,d1,clock,2/60,float(after["speed"]),rescue=bool(action["rescue"]),finish=finished)
                    off = not bool(after["is_on_road"])
                    rescue = action["rescue"] and not prev_rescue
                    drop = (float(before["speed"]) - float(after["speed"]) > 6
                            and not action["brake"] and not action["rescue"])
                    score = progress.step(d0, d1, offroad=off, rescue=action["rescue"],
                                          rescue_cost_event=rescue, speed_drop=drop, finished=finished,
                                          final_dnf=done and not finished, position=int(after["position"]),karts=nk)
                    shaping=0.
                    if spec.get("competitive"):
                        potential=race_potential(after,bots,info.length,nk)
                        if phi is not None:
                            shaping=competitive_shaping(phi,potential,done)
                        phi=potential
                    reward_total += [score[0],shaping,score[1]]
                    score=(score[0]+shaping,score[1])
                    for key, delta in (("active",1), ("drift",action["drift"]), ("accel",action["acceleration"]),
                                       ("brakes",action["brake"]), ("offroad",off), ("rescues",rescue),
                                       ("drift_off",off and action["drift"]), ("drops",drop),
                                       ("drift_loss",drop and action["drift"])):
                        sums[key] += delta
                    if action["drift"]:
                        drift_steps += 1
                    elif drift_steps:
                        drift_runs.append(drift_steps)
                        drift_steps = 0
                    prev_rescue = action["rescue"]
                    lap = int(after["finished_laps"])
                    if lap > last_lap:
                        lap_times.append(float(after["finish_time"]) if finished else (tick-start)/60)
                        last_lap = lap
                report = None
                if done:
                    if finished and len(lap_times) < spec["laps"]:
                        lap_times.append(float(after["finish_time"]))
                    report = dict(track=track, seed=seed, difficulty=diff, slot=slot, karts=nk, finished=finished,
                                  position=int(after["position"]), time=float(after["finish_time"]) if finished else None,
                                  winner_time=(min(float(after["finish_time"]),leader_time) if leader_time is not None
                                               and finished else leader_time if not finished else float(after["finish_time"])),
                                  behind_at_exit_m=max(0., max((float(b["overall_distance"]) for b in bots),
                                                              default=float(after["overall_distance"]))
                                                       -float(after["overall_distance"])),
                                  reward_total=reward_total.tolist(),
                                  pace=pace.summary() if pace is not None else None,
                                  lap_times=np.diff([0.]+lap_times).tolist(),
                                  drift_runs_s=[v/30 for v in drift_runs + ([drift_steps] if drift_steps else [])],
                                  brake_audit=brake_audit if spec.get("brake_audit") else None,
                                  **sums)
                # The evaluation timeout is the task's DNF terminal. Rollout
                # cuts are not terminals and bootstrap the carried observation.
                pipe.send(("step", (observe(), score, done, report)))
                if done:
                    break
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        pipe.send(("error", traceback.format_exc()))
    finally:
        engine.close()
