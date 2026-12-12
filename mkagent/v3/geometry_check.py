"""Cross-check the parsed quads/graph against the running engine (laptop, no render).

* reset()["track"]["path_nodes"] (engine driveline segments) vs our back-mid/front-mid per node
* the engine's per-kart "node" vs our height-aware localise() for a d3 bot driving a full lap
* engine distance_down_track vs our cumulative centre-line distance at the localised node
Writes a 2-D (XZ, coloured by height, shortcut highlighted) and a 3-D plot with the bot trajectory.

python -m mkagent.v3.geometry_check --track fortmagma --out research_v3/geometry
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from ..bench_difficulty import settings_with_difficulty
from ..vec_env import make_backend
from . import track_geometry as tg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="fortmagma")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=150)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    g = tg.load(a.track)
    rep = {"self_check": tg.check(g, verbose=False)}
    from stk_agent.config import Participant
    b = make_backend(render=False)
    s = settings_with_difficulty(b.settings, 3, track=a.track, seed=1, laps=1, num_karts=4, max_seconds=a.seconds)
    r = b.reset(s, [Participant("obs", 0, kind="bot", observe=True)])
    pn = np.asarray(r["track"]["path_nodes"], np.float64)            # (M, 2, 3)
    rep["engine_path_nodes"] = int(len(pn))
    m = min(len(pn), g.n)
    d0 = np.linalg.norm(pn[:m, 0] - g.back_mid[:m], axis=-1)
    d1 = np.linalg.norm(pn[:m, 1] - g.front_mid[:m], axis=-1)
    rep["path_nodes_vs_quads_m"] = {"start_max": float(d0.max()), "end_max": float(d1.max()),
                                    "start_mean": float(d0.mean()), "end_mean": float(d1.mean())}
    main = g.route(0)
    _, cum = g.route_points(main)
    cum_at = {node: cum[k] for k, node in enumerate(main)}
    traj, agree, total, ddiff, hint = [], 0, 0, [], None
    for t in range(int(a.seconds * 60)):
        snap = b.step({}, render=False)
        st = snap["state"]
        k0 = next(k for k in st["karts"] if k["id"] == 0)
        if st["phase"] not in ("GO_PHASE", "MUSIC_PHASE", "RACE_PHASE") or t % 6:
            continue
        if k0["has_finished_race"] or not snap["running"]:
            break
        loc = np.asarray(k0["location"], np.float64)
        mine = g.localise(loc, hint); hint = mine
        traj.append(list(loc) + [int(k0["node"]), int(mine if mine is not None else -1)])
        total += 1; agree += int(mine == int(k0["node"]))
        if mine in cum_at:
            a_ = g.back_mid[mine]; b_ = g.front_mid[mine]; sg = b_ - a_
            f = float(np.clip(np.dot(loc - a_, sg) / max(np.dot(sg, sg), 1e-9), 0, 1))
            ddiff.append(float(k0["distance_down_track"]) - (cum_at[mine] + f * np.linalg.norm(sg)))
    b.close()
    traj = np.array(traj)
    rep["node_agreement"] = agree / max(total, 1)
    rep["samples"] = total
    dd = np.array(ddiff)
    rep["dist_down_track_minus_ours_m"] = {"median": float(np.median(dd)), "p5": float(np.percentile(dd, 5)),
                                           "p95": float(np.percentile(dd, 95))} if len(dd) else None
    print(json.dumps(rep, indent=1))
    json.dump(rep, open(os.path.join(a.out, f"{a.track}_check.json"), "w"), indent=1)
    np.save(os.path.join(a.out, f"{a.track}_bot_traj.npy"), traj)
    _plot(g, traj, a.out)


def _plot(g, traj, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 10))
    main = set(g.route(0))
    for i in range(g.n):
        c = g.corners[i][[0, 1, 2, 3, 0]]
        ax.plot(c[:, 0], c[:, 2], color="0.75" if i in main else "tab:orange", lw=0.6)
    sc = ax.scatter(g.centre[:, 0], g.centre[:, 2], c=g.centre[:, 1], cmap="viridis", s=14, zorder=3)
    for i in range(0, g.n, 5):
        ax.annotate(str(i), g.centre[i][[0, 2]], fontsize=7)
    for br in g.branches():
        ax.scatter(*g.centre[br][[0, 2]], marker="*", s=180, color="red", zorder=4)
    if len(traj):
        ax.plot(traj[:, 0], traj[:, 2], color="tab:red", lw=1, alpha=0.8, label="d3 bot lap")
    ax.set_aspect("equal"); ax.set_title(f"{g.name}: quads (grey main loop, orange shortcut), centres by height, bot lap")
    plt.colorbar(sc, ax=ax, label="height y (m)"); ax.legend()
    fig.savefig(os.path.join(out, f"{g.name}_2d.png"), dpi=120, bbox_inches="tight")
    fig = plt.figure(figsize=(10, 8)); ax = fig.add_subplot(projection="3d")
    seq = g.route(0)
    pts, _ = g.route_points(seq)
    ax.plot(pts[:, 0], pts[:, 2], pts[:, 1], color="0.3", lw=1.5, label="main centre line")
    sc_seq = g.route(0, {b: g.succ[b][-1] for b in g.branches()})
    if sc_seq != seq:
        p2, _ = g.route_points(sc_seq)
        ax.plot(p2[:, 0], p2[:, 2], p2[:, 1], color="tab:orange", lw=1.5, label="shortcut route")
    if len(traj):
        ax.plot(traj[:, 0], traj[:, 2], traj[:, 1], color="tab:red", lw=0.8, label="d3 bot")
    ax.set_xlabel("x"); ax.set_ylabel("z"); ax.set_zlabel("y (up)"); ax.legend(); ax.set_title(f"{g.name} 3-D driveline")
    fig.savefig(os.path.join(out, f"{g.name}_3d.png"), dpi=120, bbox_inches="tight")


if __name__ == "__main__":
    main()
