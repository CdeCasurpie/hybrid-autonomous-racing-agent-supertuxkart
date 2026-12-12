"""Paired solo Turbo benchmark, with one disposable simulator process per race."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys


MODES = {"classic": ["--classic"], "grip": ["--classic", "--no-drift"],
         "turbo1": ["--turbo", "1"], "turbo2": ["--turbo", "2"]}
BLOCKED = {"mines", "gravitytrack", "paradise-peaks"}
PRIORITY = ("lighthouse", "ampfing", "zengarden", "xr591")


def run(job):
    track, mode, seed, seconds = job
    args = ["-B", "-m", "mkagent.minimap_hybrid_lab", "smoke", *MODES[mode],
            "--track", track, "--seed", str(seed), "--seconds", str(seconds)]
    row = dict(track=track, mode=mode, seed=seed)
    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    try:
        p = subprocess.run([sys.executable, *args], env=env, timeout=240,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        results = [line for line in p.stdout.splitlines() if line.startswith('{"track":')]
        if p.returncode == 0 and results:
            return {**json.loads(results[-1]), **row}
        return dict(row, error=f"exit {p.returncode}", tail=p.stdout[-500:])
    except subprocess.TimeoutExpired:
        return dict(row, error="wall timeout")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tracks", nargs="+")
    p.add_argument("--modes", nargs="+", choices=MODES, default=["classic", "turbo2"])
    p.add_argument("--seeds", nargs="+", type=int, default=[187])
    p.add_argument("--seconds", type=float, default=100.)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    if a.tracks is None:
        os.environ.pop("DISPLAY", None)
        os.environ.pop("WAYLAND_DISPLAY", None)
        from .vec_env import make_backend
        b = make_backend(True)
        try:
            tracks = sorted(set(b.assets()["tracks"])-BLOCKED,
                            key=lambda t: (PRIORITY.index(t) if t in PRIORITY else len(PRIORITY), t))
        finally:
            b.close()
    else:
        tracks = a.tracks
    print(f"{len(tracks)} tracks, {len(a.modes)} modes, {len(a.seeds)} seeds", flush=True)
    with a.out.open("x") as stream, ThreadPoolExecutor(a.workers) as pool:
        for row in pool.map(run, product(tracks, a.modes, a.seeds, [a.seconds])):
            print(json.dumps(row), file=stream, flush=True)
            print(row["track"], row["mode"], row.get("error") or (
                row["finish_time_s"], row["offroad_ticks"], row["frontier_m"],
                row["turbo_releases_est"]), flush=True)


if __name__ == "__main__":
    main()
