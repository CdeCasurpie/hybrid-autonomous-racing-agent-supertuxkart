"""Planner view of observed ribbon pixels; no morphological bridges."""
import cv2 as cv
import numpy as np

from .minimap_d3_graph import VisualTrackGraph
from .minimap_lap import LapRibbon
from .minimap_world import skeleton


def clean_center(mask):
    # Disjoint curves are useful immediately. Remove tiny objects from the
    # planner graph only; keep the evidence untouched in the viewer.
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    keep = stats[:, cv.CC_STAT_AREA] >= 10
    keep[0] = False
    center = skeleton(keep[labels].astype(np.uint8))
    # Trim very short spurs from a junction, never whole open strands.
    neighbors = lambda p: [
        q for q in ((p[0]+dx, p[1]+dy) for dx, dy in
                    ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)))
        if q in points and not (p[0] != q[0] and p[1] != q[1] and
                                ((p[0], q[1]) in points or (q[0], p[1]) in points))]
    points = {tuple(xy) for xy in np.argwhere(center)[:, ::-1]}
    adjacency = {p: neighbors(p) for p in points}
    for p, adj in adjacency.items():
        if len(adj) != 1:
            continue
        path = [p]
        nxt = adj[0]
        while len(path) <= 3:
            other = [q for q in adjacency[nxt] if q != path[-1]]
            if len(other) != 1:
                if len(other) > 1:
                    for x, y in path:
                        center[y, x] = 0
                break
            path.append(nxt)
            nxt = other[0]
    return center


class ObservedRibbon(LapRibbon):
    def __init__(self, fusion):
        self.fusion = fusion
        self.added = 0
        self.mask = fusion.road.astype(np.uint8)
        self.rebuild()

    def planner_center(self):
        return clean_center(self.mask)

    def add(self, hud, marker):
        changed = self.fusion.observe(hud, marker)
        self.added = self.fusion.added
        if changed:
            self.mask = self.fusion.road.astype(np.uint8)
            self.rebuild()


class ObservedTrackGraph(VisualTrackGraph):
    """Keep local direction on rebuild; resolve only geometrically clear arms."""

    def cursor_order(self, path, pos):
        if not path:
            return {}
        edges = self.ribbon.edges
        # A corrected pixel on the far side of the map must not invalidate
        # the whole cursor. Surviving ordered edges near ego still constrain it.
        old = {p: i for i, p in enumerate(path) if p in edges}
        if any(np.linalg.norm(np.subtract(p, pos)) <= 4.
               and any(old.get(q) == i+1 for q, _, _ in edges[p]) for p, i in old.items()):
            return old
        return {}

    def choose_arm(self, path, options, visited):
        if len(options) < 2:
            return super().choose_arm(path, options, visited)
        start = np.asarray(path[-1], dtype=float)
        tangent = start-np.asarray(path[max(0, len(path)-5)])
        tangent /= max(1e-6, np.linalg.norm(tangent))
        scores = []
        for _, first, _ in options:
            node, prev, seen = first, path[-1], set(visited)
            for _ in range(4):
                seen.add(node)
                next_nodes = [q for q, _, _ in self.ribbon.edges[node] if q != prev and q not in seen]
                if len(next_nodes) != 1:
                    break
                prev, node = node, next_nodes[0]
            delta = np.asarray(node)-start
            distance = np.linalg.norm(delta)
            scores.append(float(delta @ tangent/max(1., distance))-.09*max(0., 3.-distance))
        order = np.argsort(scores)[::-1]
        return options[order[0]] if scores[order[0]] >= .86 else None

    def straight_crossing(self, pos, heading, speed_px, junction=False):
        """Short inertial passage through a visibly connected crossing."""
        forward = np.array([np.cos(heading), np.sin(heading)])
        normal = np.array([-forward[1], forward[0]])
        for distance in (2., 4., 6., 8.):
            center = pos+distance*forward
            if not junction and not all(self.ribbon.outside_px(center + side*6*normal) == 0
                                        for side in (-1, 1)):
                continue
            length = max(distance+6., speed_px*.45)
            trace = pos+np.arange(1., np.ceil(length)+1)[:, None]*forward
            if all(self.ribbon.outside_px(p) <= 1. for p in trace):
                return trace
        return None
