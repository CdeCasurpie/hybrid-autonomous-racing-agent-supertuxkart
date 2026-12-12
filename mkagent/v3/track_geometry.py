"""True track geometry from SuperTuxKart data files (quads.xml + graph.xml).

quads.xml: each <quad> has 4 corners p0..p3 ("x y z" or "i:k" = corner k of quad i). By construction a quad runs from
its BACK edge (p0, p1) to its FRONT edge (p3, p2); the next quad's back edge is this quad's front edge.
graph.xml: <node-list> maps quads to nodes (here 1:1), <edge-loop from a to b> = a->a+1->...->b->a,
<edge-line from a to b> = a->...->b (no wrap), <edge from a to b> = single edge.

Provides: per-node centre / back-mid / front-mid / width / heading / length, successors, branch detection, the main
loop and alternative routes, cumulative distance, look-ahead point queries along a chosen route, global->kart-local
conversion (same convention as mkagent.features: forward = (front - location) on XZ, right = (f_z, -f_x)),
localisation that is height-aware (overlapping levels), and self-consistency checks.

USED ONLY FOR RESEARCH / LABELS / DIAGNOSIS. Not an input of the submitted agent.
"""
from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np

DATA = os.path.expanduser("~/.cache/PySuperTuxKart2/1.5/data/tracks")


@dataclass
class TrackGeometry:
    name: str
    corners: np.ndarray                 # (N, 4, 3) p0..p3
    succ: list = field(default_factory=list)   # successors per node
    pred: list = field(default_factory=list)

    @property
    def n(self):
        return len(self.corners)

    @property
    def back_mid(self):
        return 0.5 * (self.corners[:, 0] + self.corners[:, 1])

    @property
    def front_mid(self):
        return 0.5 * (self.corners[:, 2] + self.corners[:, 3])

    @property
    def centre(self):
        return self.corners.mean(1)

    @property
    def width(self):                    # front-edge width (m)
        return np.linalg.norm(self.corners[:, 2] - self.corners[:, 3], axis=-1)

    @property
    def length(self):                   # back-mid -> front-mid (3-D, m)
        return np.linalg.norm(self.front_mid - self.back_mid, axis=-1)

    @property
    def heading(self):                  # unit XZ direction back -> front
        d = (self.front_mid - self.back_mid)[:, [0, 2]]
        return d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-6)

    def branches(self):
        return [i for i, s in enumerate(self.succ) if len(s) > 1]

    def merges(self):
        return [i for i, p in enumerate(self.pred) if len(p) > 1]

    def route(self, start=0, choice=None):
        """Node sequence of one lap from `start`; at a branch take `choice[node]` (default: the main-loop successor,
        i.e. successor == node + 1 when available, else the first)."""
        choice = choice or {}
        seq, cur, seen = [start], start, {start}
        while True:
            s = self.succ[cur]
            nxt = choice.get(cur, cur + 1 if (cur + 1) in s else s[0])
            if nxt == start or nxt in seen:
                break
            seq.append(nxt); seen.add(nxt); cur = nxt
        return seq

    def route_points(self, seq):
        """Centre-line polyline of a route: back-mid of each node + front-mid of the last; cumulative distance."""
        pts = np.concatenate([self.back_mid[seq], self.front_mid[seq[-1:]]])
        cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=-1))])
        return pts, cum

    def localise(self, pos, hint=None, window=6, max_dy=3.0):
        """Node index containing `pos` (3-D). Uses the XZ point-in-quad test restricted to quads within `max_dy`
        vertically (overlapping levels), preferring nodes near `hint` (previous node) to stay on the same route."""
        p = np.asarray(pos, np.float64)
        cand = range(self.n) if hint is None else \
            sorted({(hint + k) % self.n for k in range(-2, window)} | set(self.succ[hint]) |
                   {s2 for s in self.succ[hint] for s2 in self.succ[s]})
        best, bd = None, 1e18
        for i in cand:
            c = self.corners[i]
            if abs(p[1] - c[:, 1].mean()) > max_dy + abs(c[:, 1].max() - c[:, 1].min()):
                continue
            if _in_quad_xz(p, c):
                return i
            d = np.linalg.norm(self.centre[i][[0, 2]] - p[[0, 2]]) + 2.0 * abs(self.centre[i][1] - p[1])
            if d < bd:
                best, bd = i, d
        if best is None and hint is not None:
            return self.localise(pos, None, window, max_dy)
        return best

    def lookahead(self, pos, node, dist, choice=None):
        """Point on the centre line `dist` metres ahead of the projection of `pos` on node's segment, following the
        route (choice at branches). Returns (point, nodes_traversed)."""
        choice = choice or {}
        a, b = self.back_mid[node], self.front_mid[node]
        seg = b - a
        t = float(np.clip(np.dot(np.asarray(pos) - a, seg) / max(np.dot(seg, seg), 1e-9), 0.0, 1.0))
        remain = dist + t * np.linalg.norm(seg)
        cur, hops = node, 0
        while hops < self.n:
            L = float(np.linalg.norm(self.front_mid[cur] - self.back_mid[cur]))
            if remain <= L:
                f = remain / max(L, 1e-9)
                return self.back_mid[cur] + f * (self.front_mid[cur] - self.back_mid[cur]), hops
            remain -= L
            s = self.succ[cur]
            cur = choice.get(cur, cur + 1 if (cur + 1) in s else s[0]); hops += 1
        return self.front_mid[cur], hops

    def curvature_ahead(self, node, horizon=40.0, choice=None):
        """Max |heading change| per metre over the next `horizon` metres (rad/m), along the route."""
        choice = choice or {}
        cur, acc, prev_h, kmax = node, 0.0, self.heading[node], 0.0
        while acc < horizon:
            s = self.succ[cur]
            cur = choice.get(cur, cur + 1 if (cur + 1) in s else s[0])
            h = self.heading[cur]
            ang = abs(np.arctan2(prev_h[0] * h[1] - prev_h[1] * h[0], prev_h @ h))
            L = max(float(self.length[cur]), 1e-3)
            kmax = max(kmax, ang / L)
            acc += L; prev_h = h
        return kmax


def to_local(points, loc, front):
    """Global 3-D points -> kart frame (x right, z forward, y up), same convention as mkagent.features."""
    loc = np.asarray(loc, np.float64)
    f = np.asarray(front, np.float64) - loc
    f2 = np.array([f[0], f[2]]); f2 /= max(np.hypot(*f2), 1e-9)
    r2 = np.array([f2[1], -f2[0]])
    d = np.asarray(points, np.float64) - loc
    dxz = d[..., [0, 2]]
    return np.stack([dxz @ r2, d[..., 1], dxz @ f2], -1)


def _in_quad_xz(p, c):
    """Point-in-convex-quad test on XZ (corners in order p0, p1, p2, p3 around the quad)."""
    q = c[:, [0, 2]]; x = np.array([p[0], p[2]])
    s = []
    for k in range(4):
        e = q[(k + 1) % 4] - q[k]; v = x - q[k]
        s.append(e[0] * v[1] - e[1] * v[0])
    s = np.array(s)
    return bool(np.all(s >= -1e-6) or np.all(s <= 1e-6))


def load(track: str, data_dir: str = DATA) -> TrackGeometry:
    d = os.path.join(data_dir, track)
    root = ET.parse(os.path.join(d, "quads.xml")).getroot()
    corners = []
    for q in root.iter("quad"):
        pts = []
        for k in ("p0", "p1", "p2", "p3"):
            v = q.get(k).strip()
            m = re.fullmatch(r"(\d+):(\d+)", v)
            pts.append(corners[int(m.group(1))][int(m.group(2))] if m else [float(x) for x in v.split()])
        corners.append(pts)
    corners = np.asarray(corners, np.float64)
    n = len(corners)
    succ = [[] for _ in range(n)]
    g = ET.parse(os.path.join(d, "graph.xml")).getroot()
    for e in g:
        if e.tag == "edge-loop":
            a, b = int(e.get("from")), int(e.get("to"))
            for i in range(a, b):
                succ[i].append(i + 1)
            succ[b].append(a)
        elif e.tag == "edge-line":
            a, b = int(e.get("from")), int(e.get("to"))
            for i in range(a, b):
                succ[i].append(i + 1)
        elif e.tag == "edge":
            succ[int(e.get("from"))].append(int(e.get("to")))
    pred = [[] for _ in range(n)]
    for i, s in enumerate(succ):
        for j in s:
            pred[j].append(i)
    return TrackGeometry(track, corners, succ, pred)


def check(g: TrackGeometry, verbose=True):
    """Self-consistency: every node has a successor; consecutive nodes share an edge (front of i == back of succ),
    or are joined within tolerance (branch/merge points); widths and lengths positive; main loop closes."""
    rep = {}
    rep["nodes"] = g.n
    rep["no_successor"] = [i for i in range(g.n) if not g.succ[i]]
    gaps = []
    for i in range(g.n):
        for j in g.succ[i]:
            gaps.append((i, j, float(np.linalg.norm(g.front_mid[i] - g.back_mid[j]))))
    rep["max_link_gap_m"] = max(x[2] for x in gaps)
    rep["links_gap_gt_1m"] = [(i, j, round(d, 2)) for i, j, d in gaps if d > 1.0]
    rep["width_m"] = (float(g.width.min()), float(g.width.mean()), float(g.width.max()))
    rep["len_m"] = (float(g.length.min()), float(g.length.mean()), float(g.length.max()))
    main = g.route(0)
    _, cum = g.route_points(main)
    rep["main_loop_nodes"] = len(main)
    rep["main_loop_length_m"] = float(cum[-1] + np.linalg.norm(g.front_mid[main[-1]] - g.back_mid[main[0]]))
    rep["branches"] = {b: g.succ[b] for b in g.branches()}
    rep["merges"] = {m: g.pred[m] for m in g.merges()}
    rep["height_range_m"] = (float(g.corners[..., 1].min()), float(g.corners[..., 1].max()))
    if verbose:
        for k, v in rep.items():
            print(f"  {k}: {v}")
    return rep
