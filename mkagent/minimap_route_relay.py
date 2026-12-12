"""Isolated Relevo experiment: learn directed junction transitions from RGB."""
from collections import Counter, deque
from dataclasses import dataclass

import numpy as np

from .minimap_relay import Agent as Relevo
from .minimap_topology import ObservedTrackGraph
from .minimap_world import BIN_CENTER


def unit(delta):
    length = np.linalg.norm(delta)
    return delta/length if length > .1 else np.zeros(2)


@dataclass
class Turn:
    junction: np.ndarray
    approach: np.ndarray
    incoming: np.ndarray
    exit: np.ndarray
    outgoing: np.ndarray
    visit: int
    conflicted: bool = False


class JunctionMemory(ObservedTrackGraph):
    """Memory selects one live graph edge; it never supplies driving geometry."""

    def __init__(self, drive, previous, shadow):
        super().__init__(previous.ribbon)
        self.previous = previous.previous
        self.drive = drive
        self.shadow = shadow
        self.trace = deque(maxlen=45)
        self.turns = []
        self.counts = Counter()
        self.pending = None
        self.stamp = -2
        self.last_marker = None
        self.learned_at = -100
        self.decisions = []

    def interrupt(self):
        if self.pending is not None:
            self.counts["invalidated"] += 1
        self.pending = None
        self.trace.clear()
        self.last_marker = None

    def observe(self):
        drive, m = self.drive, self.drive.motion
        consecutive = drive.steps == self.stamp+1
        self.stamp = drive.steps
        if not consecutive or drive.tracker_search.get("outcome") in (
                "readquisicion global", "rechazado por filtro"):
            self.interrupt()
        if m.sensor is None or m.sigma > .85:
            self.interrupt()
            return
        point = np.asarray(m.sensor)+BIN_CENTER
        if self.last_marker is not None:
            distance = np.linalg.norm(point-self.last_marker)
            if distance > max(2.3, m.x[3]*drive.dt+1.7):
                self.interrupt()
        self.last_marker = point
        if self.ribbon.outside_px(point) > 1.:
            self.interrupt()
            return
        if not self.trace or np.linalg.norm(point-self.trace[-1]) >= .7:
            self.trace.append(point)
        if self.pending is None:
            return
        turn, last, length, approached = self.pending
        length += np.linalg.norm(point-last)
        radius = np.linalg.norm(point-turn.junction)
        approached |= radius <= 2.7
        if self.stamp-turn.visit > 90 or length > 22 or (not approached and radius > 8):
            self.interrupt()
            return
        self.pending = turn, point, length, approached
        if not approached or radius < 7. or length < 9. or len(self.trace) < 4:
            return
        outgoing = unit(point-self.trace[-4])
        if outgoing @ unit(point-turn.junction) < .55:
            return
        turn.exit, turn.outgoing = point, outgoing
        previous = self.matches(turn.junction, turn.approach, turn.incoming)
        if previous:
            for other in previous:
                if (np.linalg.norm(other.exit-turn.exit) > 4. or
                        other.outgoing @ turn.outgoing < .65):
                    other.conflicted = True
                    self.counts["conflict"] += 1
        elif len(self.turns) < 128:
            self.turns.append(turn)
            self.counts["learned"] += 1
        self.pending = None
        self.learned_at = self.stamp

    def matches(self, node, approach, incoming):
        return [t for t in self.turns if np.linalg.norm(node-t.junction) <= 2.5
                and np.linalg.norm(approach-t.approach) <= 3.5
                and incoming @ t.incoming > .85]

    def observe_junction(self, route):
        if (route is None or route.end != "junction" or self.pending is not None
                or self.stamp-self.learned_at < 20 or len(self.trace) < 4):
            return
        node, point = route.xy[-1], self.trace[-1]
        # Only learn the junction we're actually approaching, not one merely
        # visible at the far end of the planned route.
        if not 2. <= np.linalg.norm(point-node) <= 6.:
            return
        incoming = unit(point-self.trace[-4])
        if incoming @ unit(node-point) < .60:
            return
        self.pending = (Turn(node.copy(), point.copy(), incoming, None, None, self.stamp),
                        point, 0., False)
        self.counts["observed"] += 1

    def preview(self, pos, course, horizon):
        self.observe()
        route = super().preview(pos, course, horizon)
        self.observe_junction(route)
        return route

    def choose_arm(self, path, options, visited):
        baseline = super().choose_arm(path, options, visited)
        if baseline is not None or len(path) < 5 or len(options) < 2 or self.last_marker is None:
            return baseline
        node = np.asarray(path[-1])
        approach = np.asarray(path[max(0, len(path)-5)])
        incoming = unit(node-approach)
        if np.linalg.norm(self.last_marker-node) > 14. or len(self.trace) < 4:
            return baseline
        actual = unit(self.trace[-1]-self.trace[-4])
        if actual @ incoming < .65:
            return baseline
        known = self.matches(node, approach, incoming)
        if len(known) != 1 or known[0].conflicted or self.stamp-known[0].visit < 100:
            return baseline
        turn = known[0]
        if self.drive.front.center is not None and abs(self.drive.front.force) > .30:
            self.counts["front_abstention"] += 1
            return baseline
        scored = []
        for i, (_, first, _) in enumerate(options):
            branch, walked = first, set(visited)
            for _ in range(6):
                walked.add(branch)
                nxt = [q for q, _, _ in self.ribbon.edges[branch] if q not in walked]
                if len(nxt) != 1:
                    break
                branch = nxt[0]
            tip = np.asarray(branch)
            alignment = unit(tip-node) @ unit(turn.exit-node)
            if np.linalg.norm(tip-node) >= 2. and alignment > .78:
                scored.append((float(np.linalg.norm(tip-turn.exit)), i))
        scored.sort()
        if not scored or scored[0][0] > 5. or (len(scored) > 1 and scored[1][0]-scored[0][0] < 2.):
            self.counts["exit_ambiguous"] += 1
            return baseline
        self.counts["suggested" if self.shadow else "used"] += 1
        self.decisions.append((self.stamp, node.tolist(), turn.exit.tolist()))
        # The original graph builds and validates the rest of this preview;
        # its ordinary cut reason is preserved if the branch stops later.
        return baseline if self.shadow else options[scored[0][1]]


class Agent(Relevo):
    def __init__(self, config):
        self.route_shadow = config.get("route_shadow", False)
        super().__init__(config)

    def reset(self):
        super().reset()
        self.route_memory = None

    def act(self, rgb):
        action = super().act(rgb)
        drive = self.classic.drive
        if drive is not None and self.route_memory is None:
            self.route_memory = JunctionMemory(drive, drive.graph, self.route_shadow)
            drive.graph = self.route_memory
        if self.route_memory is not None and (action["rescue"] or
                self.route_memory.stamp != drive.steps or drive.motion.sensor is None):
            self.route_memory.interrupt()
        return action
