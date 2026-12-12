"""Resume a bounded Relevo search and stop only on a verified D2 four-bot win."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


RELAY_MODES = ("race-line", "race-line-turbo", "sprint", "sprint-map", "map", "hybrid",
               "turbo1", "turbo2", "baseline")


def winner(row, track):
    return (row.get("track") == track and row.get("bots") == 4
            and row.get("difficulty") == 2 and row.get("finished") is True
            and row.get("position") == 1 and row.get("mode") in RELAY_MODES
            and (not row["mode"].startswith("race-line") or row.get("used_racing_line") is True))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog", required=True)
    p.add_argument("--champion-dir", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--track", default="scotland")
    p.add_argument("--seeds", nargs="+", type=int, default=[421, 187, 188, 907])
    p.add_argument("--modes", nargs="+", choices=RELAY_MODES, default=RELAY_MODES)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    errors = 0
    for seed in args.seeds:
        for mode in args.modes:
            run = args.out/f"s{seed}-{mode}"
            result = run/f"{mode}.json"
            if not result.exists():
                cmd = [sys.executable, "-m", "mkagent.known_route.lab",
                       "--track", args.track, "--catalog", args.catalog,
                       "--champion-dir", args.champion_dir,
                       "--seed", str(seed), "--difficulty", "2", "--bots", "4",
                       "--laps", "1", "--seconds", "110", "--mode", mode,
                       "--out", str(run)]
                try:
                    subprocess.run(cmd, check=True, timeout=420)
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                    print(f"{run.name}: {exc}", file=sys.stderr, flush=True)
                    errors += 1
                    continue
            try:
                row = json.loads(result.read_text())
            except (OSError, ValueError) as exc:
                print(f"{result}: {exc}", file=sys.stderr, flush=True)
                errors += 1
                continue
            fastest = min((r["time_s"] for r in row.get("rivals", [])
                           if r["finished"] and r["time_s"] is not None), default=None)
            print(f"{run.name}: puesto={row['position']} tiempo={row['race_time']} "
                  f"rival={fastest} fuera={row['offroad_ticks']} rescates={row['rescues']}", flush=True)
            if winner(row, args.track):
                (args.out/"win.json").write_text(json.dumps(row, indent=2))
                return
    print(f"Sin victoria en esta matriz; errores: {errors}.", flush=True)
    raise SystemExit(2)


if __name__ == "__main__":
    main()
