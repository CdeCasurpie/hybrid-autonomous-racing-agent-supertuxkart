"""Vectorized no-render STK racing env for the privileged teacher.

Each worker process owns one PySTKBackend running one race with `n_learners` externally
controlled karts (random slots) and built-in bots in the remaining slots. The learner
process batches all agents' features, picks actions on GPU, and sends them back.

Agent indices are (worker, learner). An agent that finishes its race emits done=True and is then
inactive (valid=False) until its worker resets the race.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import random

import numpy as np

from .features import OBS_DIM, K_TRACK, TrackInfo, kart_features, index_to_action, index_to_prev
from .collect_bots import TRAIN_TRACKS as TRACKS

LATERAL_IDX = K_TRACK * 4          # position of the lateral-offset feature
DRIVING = ("GO_PHASE", "MUSIC_PHASE", "RACE_PHASE")


class RewardCfg:
    road_safety = False
    road_exit = 4.
    road_outside = .65
    road_center = .12
    road_heading = 0.
    road_timeout_penalty = 8.
    road_outside_limit = 90
    progress = 1.0          # per metre of overall_distance progress
    progress_clip = (-2.0, 5.0)
    progress_mode = "delta"  # "max": pay only progress beyond the furthest distance reached (no double pay after rescues)
    time_cost = 0.02        # per policy step
    overtake = 1.0          # per position gained (lost = negative)
    offtrack = 0.1          # |lateral| > 1.2 half-widths
    rescue = 0.5            # rising edge of the rescue button
    stuck = 0.05            # per step while stuck (speed < 2 m/s after the start)
    finish = 20.0
    finish_per_place = 5.0  # * (num_karts - position)
    stuck_terminate_s = 20.0
    stuck_terminal = 0.0    # extra one-off penalty when the episode is cut for being stuck
    auto_rescue_s = 0.0     # >0: force the rescue button after this many seconds stuck (mirrors the agent's guard)
    nitro_use = 0.0         # per step: nitro pressed while nitro energy is available (teacher hoarded nitro)
    item_use = 0.0          # fire pressed while holding a powerup (teacher almost never used items)
    drift_hold_steps = 0    # >0: once drift starts it is held for at least this many policy steps (skid bonus needs >=1 s)
    nitro_hold_steps = 0    # >0: once nitro starts it is held for at least this many policy steps (tap, not 1-step blips)

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


def progress_step(rc, maxd, d_before, d_after):
    """Progress reward for one policy step. Returns (reward, new_maxd).

    delta mode: clip(d_after - d_before).  max mode: pay only distance beyond the furthest point reached so far,
    so driving back over the same metres after a rescue/teleport is never paid twice (and going backwards is 0).
    """
    if rc.progress_mode == "max":
        if maxd is None:
            maxd = d_before
        step, clip = d_after - d_before, rc.progress_clip[1]
        if step > clip:
            # discontinuity (impossible in one policy step). Start-line reset (negative -> >=0 distance):
            # rebase the frontier to the new reference. Any other forward jump: leave the frontier alone.
            dprog = 0.0
            if maxd < 0 <= d_after:
                maxd = d_after
        elif d_before > maxd + clip:
            # still sitting in a region reached only by a jump: not physically connected to the frontier
            dprog = 0.0
        else:
            dprog = max(0.0, d_after - max(d_before, maxd))
            maxd = max(maxd, d_after)        # frontier = furthest distance actually reached
    else:
        dprog = d_after - d_before
    return rc.progress * float(np.clip(dprog, *rc.progress_clip)), maxd


def make_backend(render):
    """PySTKBackend; without rendering it is started with NO graphics context (no GPU memory, ~9% faster).

    The vendor backend always enables rendering, so in this (child) process pystk2.init is wrapped to keep
    render=False, and reset()'s initial snapshot is told not to read camera images.
    """
    from stk_agent.backend import PySTKBackend
    from stk_agent.config import RaceSettings
    if render:
        return PySTKBackend(RaceSettings())
    import pystk2
    orig_init = pystk2.init

    def init_no_gfx(graphics):
        graphics.render = False
        return orig_init(graphics)
    pystk2.init = init_no_gfx
    backend = PySTKBackend(RaceSettings())
    backend.snapshot = lambda render=False: PySTKBackend.snapshot(backend, render=False)   # never read cameras
    return backend


def _worker(wid, conn, cfg):
    os.environ.pop("DISPLAY", None)
    os.environ.pop("WAYLAND_DISPLAY", None)
    from stk_agent.backend import PySTKBackend
    from stk_agent.config import RaceSettings, Participant
    rc = RewardCfg(**cfg.get("reward", {}))
    rng = random.Random(cfg["seed"] * 1000 + wid)
    n_l, nk = cfg["n_learners"], cfg["num_karts"]
    backend = make_backend(render=bool(cfg.get("render")))
    tracks = cfg.get("tracks") or TRACKS
    installed = set(backend.assets()["tracks"])
    missing = sorted(set(tracks)-installed)
    tracks = [track for track in tracks if track in installed]
    if missing and wid == 0:
        print(f"VecRace: excluding tracks not installed: {missing}", flush=True)

    sched = list((cfg.get("schedule") or {}).get(str(wid), []))      # fixed evaluation manifest for this worker
    unavailable = sorted({entry["track"] for entry in sched}-installed)
    if unavailable or not (tracks or sched):
        backend.close()
        raise ValueError(f"No usable track or missing scheduled tracks: {unavailable or missing}")
    sched_i = [0]

    def new_race():
        nonlocal nk
        race_id = None
        if sched_i[0] < len(sched):                       # explicit config from the manifest (paired evaluation)
            sp = sched[sched_i[0]]; sched_i[0] += 1
            track, laps, diff, slots, rseed, race_id = sp["track"], sp["laps"], sp["difficulty"], sp["slots"], sp["seed"], sp["id"]
        else:
            nk = rng.choice(cfg["kart_mix"]) if cfg.get("kart_mix") else cfg["num_karts"]
            tw = cfg.get("track_weights") or {}
            track = rng.choices(tracks, weights=[float(tw.get(t, 1.0)) for t in tracks])[0] if tw else rng.choice(tracks)
            laps = rng.choice(cfg["laps_choices"])
            diff = rng.choice(cfg["difficulty_choices"])
            slots = sorted(rng.sample(range(nk), n_l))
            rseed = rng.randrange(2 ** 31)
        from .bench_difficulty import settings_with_difficulty
        s = settings_with_difficulty(backend.settings, diff, track=track, seed=rseed,
                                     num_karts=nk, laps=laps, max_seconds=cfg["max_seconds"])
        parts = [Participant(f"a{i}", sl) for i, sl in enumerate(slots)]
        r = backend.reset(s, parts)
        return dict(track=track, laps=laps, slots=slots, s=s, tinfo=TrackInfo(r["track"]), race_id=race_id,
                    state=r["snapshot"]["state"], prev=[np.zeros(8, np.float32) for _ in slots],
                    prev_rescue=[False] * n_l, active=[True] * n_l, stuck=[0.0] * n_l, tick=0, maxd=[None] * n_l,
                    rescues=[0] * n_l, offtrack=[0] * n_l, drift_hold=[0] * n_l, nitro_hold=[0] * n_l,
                    road_clear=[3] * n_l, exits=[0] * n_l, outside_run=[0] * n_l,
                    clean_progress=[0.] * n_l,
                    rgb=r["snapshot"].get("rgb", {}))

    def kart(state, slot):
        return next(k for k in state["karts"] if k["id"] == slot)

    R = new_race()

    render = bool(cfg.get("render"))
    fast = bool(cfg.get("fast", True))
    feat_cache = {}
    img_w, img_h = cfg.get("img_size", (256, 144))
    if render:
        import cv2

    def observe():
        obs = np.zeros((n_l, OBS_DIM), np.float32)
        rgb = np.zeros((n_l, img_h, img_w, 3), np.uint8) if render else None
        for i, sl in enumerate(R["slots"]):
            if R["active"][i]:
                cached = feat_cache.get(i) if fast else None
                obs[i] = cached if cached is not None else kart_features(R["state"], R["tinfo"], sl, R["prev"][i], nk, R["laps"])
                if render and f"a{i}" in R["rgb"]:
                    rgb[i] = cv2.resize(R["rgb"][f"a{i}"], (img_w, img_h), interpolation=cv2.INTER_AREA)
        return obs, rgb

    try:
        o, im = observe()
        conn.send(("obs", o, np.array(R["active"]), None, im))
        while True:
            cmd, data = conn.recv()
            if cmd == "close":
                break
            if cmd == "reward":          # PBT mutation: new reward weights, no reply
                rc = RewardCfg(**{**cfg.get("reward", {}), **data})
                continue
            acts = data  # (n_l, 8) int
            before = {sl: kart(R["state"], sl) for sl in R["slots"]}
            actions = {}
            acts = np.array(acts, copy=True)
            forced = np.zeros(acts.shape, bool)       # heads whose executed value was NOT chosen by the policy
            if rc.road_safety:
                acts[:, 2:] = 0
                forced[:, 2:] = True
            for i, sl in enumerate(R["slots"]):
                # action macros: sustained drift / nitro (same rule must be applied by the deployed agent)
                for col, key, n in ((4, "drift_hold", rc.drift_hold_steps), (3, "nitro_hold", rc.nitro_hold_steps)):
                    n = int(round(n))
                    if n > 0:
                        if R[key][i] > 0:
                            acts[i][col] = 1
                            forced[i][col] = True
                            R[key][i] -= 1
                        elif acts[i][col]:
                            R[key][i] = n - 1
                if rc.auto_rescue_s > 0 and R["stuck"][i] >= rc.auto_rescue_s:
                    acts[i][6] = 1                       # guard: press rescue (counted as forced, not penalised)
                    forced[i][6] = True
                    R["rescues"][i] += 1
                    R["stuck"][i] = 0.0
                    R["prev_rescue"][i] = True
                a = index_to_action(acts[i]) if R["active"][i] else index_to_action([4, 0, 0, 0, 0, 0, 0, 0])
                actions[f"a{i}"] = a
            snap = None
            for k in range(2):
                if k == 0 and fast:
                    # first tick of the action repeat: advance the engine without extracting the world
                    # state (identical to backend.step minus the unused snapshot)
                    native = [backend.native_action(actions[x.name]) for x in backend.controlled]
                    backend.running = bool(backend.race.step(native) if native else backend.race.step())
                    backend.frame_id += 1
                else:
                    snap = backend.step(actions, render=render and k == 1)
                R["tick"] += 1
            R["state"] = snap["state"]
            feat_cache = {}
            if render:
                R["rgb"] = snap["rgb"]
            driving = R["state"]["phase"] in DRIVING
            rew = np.zeros(n_l, np.float32)
            done = np.zeros(n_l, bool)
            infos = []
            time_up = R["tick"] / R["s"].tick_hz >= cfg["max_seconds"] or not snap["running"]
            for i, sl in enumerate(R["slots"]):
                if not R["active"][i]:
                    continue
                b, a = before[sl], kart(R["state"], sl)
                r = 0.0
                if driving:
                    pr, R["maxd"][i] = progress_step(rc, R["maxd"][i], float(b["overall_distance"]),
                                                     float(a["overall_distance"]))
                    if not rc.road_safety:
                        r += pr
                    r -= rc.time_cost
                    r += rc.overtake * (int(b["position"]) - int(a["position"]))
                    R["prev"][i] = index_to_prev(acts[i])
                    feat_cache[i] = kart_features(R["state"], R["tinfo"], sl, R["prev"][i], nk, R["laps"])
                    lat = feat_cache[i][LATERAL_IDX]
                    if rc.road_safety:
                        if a["is_on_road"]:
                            R["road_clear"][i] = min(3, R["road_clear"][i]+1)
                            R["outside_run"][i] = 0
                            r += pr
                            R["clean_progress"][i] += max(0., pr)/max(rc.progress, 1e-6)
                            r -= rc.road_center * min(1., max(0., (abs(lat)-.45)/.55))**2
                            if a["speed"] > 2.:
                                r -= rc.road_heading * max(0., .9-float(feat_cache[i][LATERAL_IDX+2]))
                        else:
                            if R["road_clear"][i] >= 3:
                                R["exits"][i] += 1
                                r -= rc.road_exit
                            R["road_clear"][i] = 0
                            R["outside_run"][i] += 1
                            R["offtrack"][i] += 1
                            r -= rc.road_outside
                    elif abs(lat) > 1.2:
                        r -= rc.offtrack
                        R["offtrack"][i] += 1
                    if rc.nitro_use and acts[i][3] and float(b["energy"]) > 0:
                        r += rc.nitro_use
                    if rc.item_use and acts[i][5] and int(b["powerup"]["type"]) != 0:
                        r += rc.item_use
                    rescue = bool(acts[i][6])
                    if rescue and not R["prev_rescue"][i]:
                        r -= rc.rescue
                    R["prev_rescue"][i] = rescue
                    if abs(float(a["speed"])) < 2.0 and R["tick"] > 6 * 60:
                        R["stuck"][i] += 2 / 60
                        r -= rc.stuck
                    else:
                        R["stuck"][i] = 0.0
                R["prev"][i] = index_to_prev(acts[i])
                finished = bool(a["has_finished_race"])
                stuck_out = R["stuck"][i] >= rc.stuck_terminate_s
                if finished:
                    r += rc.finish + rc.finish_per_place * (nk - int(a["position"]))
                elif stuck_out:
                    r -= rc.stuck_terminal
                outside_out = rc.road_safety and R["outside_run"][i] >= rc.road_outside_limit
                if outside_out and not finished:
                    r -= rc.road_timeout_penalty
                if finished or stuck_out or time_up or outside_out:
                    done[i] = True
                    R["active"][i] = False
                    infos.append({"finished": finished, "position": int(a["position"]), "track": R["track"],
                                  "laps": R["laps"], "time": R["tick"] / R["s"].tick_hz,
                                  "stuck_out": stuck_out, "dist": float(a["overall_distance"]),
                                  "rescues": R["rescues"][i], "offtrack_s": R["offtrack"][i] * 2 / 60,
                                  "race_id": R.get("race_id"), "exits": R["exits"][i],
                                  "clean_progress": R["clean_progress"][i], "bots": nk-n_l})
                rew[i] = r
            if not any(R["active"]):
                R = new_race()
                feat_cache = {}
            o, im = observe()
            conn.send(("step", o, np.array(R["active"]), (rew, done, infos, forced), im))
    finally:
        backend.close()


class VecRace:
    def __init__(self, n_workers=20, n_learners=4, num_karts=8, seed=0, laps_choices=(1, 2, 3),
                 difficulty_choices=(2,), max_seconds=360.0, tracks=None, reward=None,
                 render=False, img_size=(256, 144), track_weights=None, schedule=None, kart_mix=None):
        self.ctx = mp.get_context("spawn")
        self.cfg = dict(n_learners=n_learners, num_karts=num_karts, seed=seed, laps_choices=list(laps_choices),
                        difficulty_choices=list(difficulty_choices), max_seconds=max_seconds, tracks=tracks,
                        reward=reward or {}, render=render, img_size=tuple(img_size),
                        track_weights=track_weights or {}, schedule=schedule or {}, kart_mix=kart_mix)
        self.n_workers, self.n_learners = n_workers, n_learners
        self.conns, self.procs = [None] * n_workers, [None] * n_workers
        self.restarts = 0
        self.step_timeout = 120.0
        for w in range(n_workers):
            self._spawn(w)
        first = []
        for w in range(n_workers):
            try:
                first.append(self._first(w, timeout=60))
            except (EOFError, OSError, TimeoutError):
                first.append(self._restart(w))
        self.obs = np.concatenate([f[0] for f in first])
        self.valid = np.concatenate([f[1] for f in first])
        self.rgb = np.concatenate([f[2] for f in first]) if render else None

    def _spawn(self, w):
        a, b = self.ctx.Pipe()
        cfg = dict(self.cfg, seed=self.cfg["seed"] * 7919 + self.restarts)   # new races after a restart
        p = self.ctx.Process(target=_worker, args=(w, b, cfg), daemon=True)
        p.start()
        b.close()
        self.conns[w], self.procs[w] = a, p

    def _first(self, w, timeout=900):
        if not self.conns[w].poll(timeout):
            raise TimeoutError(f"worker {w} did not start")
        _, o, v, _, im = self.conns[w].recv()
        return o, v, im

    def _restart(self, w):
        """Kill a dead/hung worker and start a fresh race in its slot."""
        for _ in range(4):
            self.restarts += 1
            if self.procs[w].is_alive():
                self.procs[w].kill()
            self.procs[w].join(5)
            self.conns[w].close()
            self._spawn(w)
            try:
                return self._first(w, timeout=60)
            except (EOFError, OSError, TimeoutError) as exc:
                last_error = exc
                print(f"VecRace: worker {w} could not restart: {exc!r}", flush=True)
        raise RuntimeError(f"worker {w} failed four restart attempts") from last_error

    def set_reward(self, overrides):
        """Change reward weights in all workers (and in respawned ones)."""
        self.cfg["reward"] = {**self.cfg.get("reward", {}), **overrides}
        for c in self.conns:
            try:
                c.send(("reward", overrides))
            except (BrokenPipeError, OSError):
                pass

    @property
    def n(self):
        return self.n_workers * self.n_learners

    def step(self, actions):
        acts = actions.reshape(self.n_workers, self.n_learners, -1)
        broken = set()
        for w, (c, a) in enumerate(zip(self.conns, acts)):
            try:
                c.send(("step", a))
            except (BrokenPipeError, OSError):
                broken.add(w)
        rews, dones, infos, obs, valid, rgbs, forceds = [], [], [], [], [], [], []
        for w, c in enumerate(self.conns):
            res = None
            if w not in broken:
                try:
                    if c.poll(self.step_timeout):
                        res = c.recv()
                except (EOFError, OSError):
                    res = None
            if res is None:
                # Worker crashed or hung: its learners' episodes end here (treated as done, no reward).
                o, v, im = self._restart(w)
                r = np.zeros(self.n_learners, np.float32)
                d = self.valid.reshape(self.n_workers, self.n_learners)[w].astype(bool)
                fz = np.zeros((self.n_learners, 8), bool)
                inf = []
            else:
                _, o, v, (r, d, inf, fz), im = res
            obs.append(o); valid.append(v); rews.append(r); dones.append(d); infos.extend(inf); rgbs.append(im); forceds.append(fz)
        self.obs, self.valid = np.concatenate(obs), np.concatenate(valid)
        self.forced = np.concatenate(forceds)           # (N, 8) heads overridden by the env on the step just taken
        if self.rgb is not None:
            self.rgb = np.concatenate(rgbs)
        return self.obs, self.valid, np.concatenate(rews), np.concatenate(dones), infos

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(10)
            if p.is_alive():
                p.terminate()
