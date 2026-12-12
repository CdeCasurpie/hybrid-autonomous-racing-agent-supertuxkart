"""Fixed evaluation manifest: N explicit race configs (track, laps, difficulty, our slot, engine seed, id).

python -m mkagent.make_manifest --out eval_manifests/sel_d2.json --n 48 --difficulty 2 --seed 12345
Balanced over tracks (each track appears floor/ceil(N/len) times), everything derived from --seed.
The seed 20261130 is RESERVED for the final evaluation: never use it for selection.
"""
import argparse
import json
import random

from .collect_bots import TRAIN_TRACKS


def make(n, difficulty, seed, laps=3, num_karts=8, prefix="r"):
    rng = random.Random(seed)
    tracks = (TRAIN_TRACKS * (n // len(TRAIN_TRACKS) + 1))[:n]
    rng.shuffle(tracks)
    return [dict(id=f"{prefix}{seed}_{difficulty}_{i:03d}", track=t, laps=laps, difficulty=difficulty,
                 slots=[rng.randrange(num_karts)], seed=rng.randrange(2 ** 31)) for i, t in enumerate(tracks)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--difficulty", type=int, default=2)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--laps", type=int, default=3)
    a = ap.parse_args()
    json.dump(make(a.n, a.difficulty, a.seed, a.laps), open(a.out, "w"), indent=1)
    print("wrote", a.out)
