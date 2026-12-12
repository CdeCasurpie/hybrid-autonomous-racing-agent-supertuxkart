"""Experimental VisualD3 route provider. No simulator imports."""
from math import atan2

import cv2 as cv
import numpy as np

from ..features import index_to_prev, native_to_index
from ..minimap_clock import read_timer_ms
from ..minimap_d3 import VisualD3Agent, VisualD3Drive
from ..minimap_d3_graph import RoutePreview
from ..minimap_lap import LapDrive, LapRibbon
from ..minimap_relay import Agent as Relevo, FAST_D3
from ..minimap_start import crop_hud
from ..minimap_world import BIN_CENTER, MotionFilter, WorldDrive, wrap
from .catalog import Catalog


class DirectedCycle:
    def __init__(self, xy):
        self.xy = xy
        self.delta = np.roll(xy, -1, axis=0)-xy
        self.length = np.linalg.norm(self.delta, axis=1)
        self.unit = self.delta/self.length[:, None]
        self.starts = np.r_[0., np.cumsum(self.length)]
        self.total = self.starts[-1]
        self.previous = None
        self.pending = None
        self.streak = 0
        self.reason = "sin tramo"

    def sample(self, arc):
        arc = arc % self.total
        i = np.searchsorted(self.starts, arc, side="right")-1
        return self.xy[i]+(arc-self.starts[i])[:, None]*self.unit[i]

    def locate(self, pos, heading, step):
        along = np.clip(((pos-self.xy)*self.unit).sum(axis=1), 0., self.length)
        arc = self.starts[:-1]+along
        distance = np.linalg.norm(self.xy+self.unit*along[:, None]-pos, axis=1)
        alignment = self.unit @ np.array([np.cos(heading), np.sin(heading)])
        score = distance-.9*alignment
        eligible = (distance <= 3.5) & (alignment >= .25)
        old = self.previous if self.previous is not None else self.pending
        if old is not None:
            shift = (arc-old+self.total/2) % self.total-self.total/2
            eligible &= (shift >= -1.5) & (shift <= max(2.5, step+1.5))
        indices = np.flatnonzero(eligible)
        if not len(indices):
            self.previous = self.pending = None
            self.streak = 0
            self.reason = "sin tramo compatible"
            return None
        best = indices[np.argmin(score[indices])]
        if self.previous is None:
            # Check global ambiguity even during acquisition; pending evidence
            # alone must not rule out an indistinguishable overpass.
            separation = abs((arc-arc[best]+self.total/2) % self.total-self.total/2)
            conflict = ((distance <= 3.5) & (alignment >= .25) & (separation > 5.)
                        & (score < score[best]+.65))
            if conflict.any():
                self.pending, self.streak = None, 0
                self.reason = "tramos superpuestos"
                return None
            self.pending = arc[best]
            self.streak += 1
            if self.streak < 3:
                self.reason = "confirmando tramo"
                return None
        self.previous = arc[best]
        self.reason = "tramo confirmado"
        return self.previous

    def preview(self, pos, heading, horizon, step, racing_line=None):
        arc = self.locate(pos, heading, step)
        if arc is None:
            return None
        s = np.arange(0., min(horizon, self.total-1.)+.001, 1.)
        if len(s) < 7:
            return None
        if racing_line is None:
            xy = self.sample(arc+s)
        else:
            station, line = racing_line
            query = ((arc+s) % self.total)/self.total
            xy = np.column_stack([np.interp(query, station, values, period=1.)
                                  for values in line.T])
            length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
            s = np.arange(0., length[-1]+.001, 1.)
            if len(s) < 7:
                return None
            xy = np.column_stack([np.interp(s, length, values) for values in xy.T])
        # The unchanged planner (and relay gate) uses nearest XY as anchor.
        # Exclude a *later* pass of a crossing from that anchor search, while
        # keeping the intended continuation as lookahead when possible.
        dist = np.linalg.norm(xy-pos, axis=1)
        alias = np.flatnonzero((s > 6.) & (dist < dist[:7].min()-1e-6))
        if len(alias):
            xy, s = xy[:alias[0]], s[:alias[0]]
        end = "junction" if len(alias) else "horizon"
        a, b = xy[3:-3]-xy[:-6], xy[6:]-xy[3:-3]
        k = np.zeros(len(s))
        k[3:-3] = np.arctan2(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0], (a*b).sum(1))/3
        k[:3], k[-3:] = k[3], k[-4]
        bends = np.flatnonzero(abs(k[:8]) >= .045)
        if not len(bends):
            return RoutePreview(xy, s, k, end, "recta", 0)
        start = bends[0]
        side = np.sign(k[start])
        stop = start+1
        while stop < len(k) and side*k[stop] >= .025:
            stop += 1
        dx, dy = xy[min(stop, len(s)-1)]-xy[start]
        bend = wrap(atan2(dy, dx)-heading)
        sector = ("derecha" if side > 0 else "izquierda") if abs(bend) > .08 else "recta"
        return RoutePreview(xy, s, k, end, sector, stop)


class RouteProvider:
    def __init__(self, drive, registration, race_line=False):
        self.drive = drive
        self.cycle = DirectedCycle(registration.cycle)
        self.racing_line = registration.racing_line if race_line else None
        self.proposal = None
        self.stamp = None

    @property
    def previous(self):
        return self.cycle.previous

    @previous.setter
    def previous(self, value):
        if value is None:
            self.cycle.previous = self.cycle.pending = None
            self.cycle.streak = 0
            self.proposal = None

    def preview(self, pos, course, horizon):
        motion = self.drive.motion
        self.stamp = self.drive.steps
        if motion.sensor is None and self.cycle.previous is None:
            self.previous = None
            self.cycle.reason = "sin marcador para adquirir tramo"
        else:
            self.proposal = self.cycle.preview(pos, course, horizon, motion.x[3]*self.drive.dt,
                                               self.racing_line)
        return self.proposal


class RegisteredRibbon(LapRibbon):
    """Fixed projected driveline footprint; not a claim about physical edges."""
    def add(self, hud, marker):
        # The directed cycle supplies topology. Runtime HUD pixels do not
        # redraw the footprint when rivals, the kart or text occlude it.
        return None


class Classic(VisualD3Agent):
    def __init__(self, catalog, shadow=False, metric_scale=False, adaptive_skid=0,
                 graph_start_tracks=(), static_ribbon=False, race_line=False):
        self.catalog, self.shadow = catalog, shadow
        self.metric_scale = metric_scale
        self.graph_start_tracks = frozenset(graph_start_tracks)
        self.static_ribbon = static_ribbon
        self.race_line = race_line
        super().__init__(dict(FAST_D3, prediction_sigma_px=3., adaptive_skid=adaptive_skid))

    def reset(self):
        super().reset()
        self.registration = self.pending = self.provider = None
        self.match_streak = 0
        self.start_marker = self.start_clock = None
        self.launch_tick = None
        self.launch_arc = None
        self.start_diagnostics = {}
        self.recognition_stamp = None

    def launch_known(self, rgb):
        """Bootstrap from the start grid using RGB and a confirmed metric map."""
        scale = self.registration.px_per_m
        if (not self.metric_scale or self.shadow or scale is None or self.tick % 3
                or self.registration.track not in self.graph_start_tracks):
            return
        hud = crop_hud(cv.cvtColor(rgb, cv.COLOR_RGB2BGR))
        cycle = DirectedCycle(self.registration.cycle)
        # STK grids sit around the finish line, not arbitrary sections of track.
        # Keep this search local so an adjacent overpass cannot seed the cursor.
        grid = cycle.sample(np.arange(-32.*scale, 14.*scale, .5))
        zone = np.zeros(hud.shape[:2], np.uint8)
        for x, y in np.rint(grid).astype(int):
            cv.circle(zone, (int(x), int(y)), 4, 1, -1)
        half = self.icons.size//2
        ranked = []
        voted = max(self.names, key=self.names.count) if self.names else None
        for name in self.icons.templates:
            cost = self.icons.score(hud, name, edges=True)
            mask = zone[half:half+cost.shape[0], half:half+cost.shape[1]]
            cost = np.where(mask, cost, np.inf)
            if not np.isfinite(cost).any():
                continue
            y, x = np.unravel_index(cost.argmin(), cost.shape)
            err = float(cost[y, x])
            ranked.append((err-(4 if name == voted else 0), err, name, (x+half, y+half)))
        ranked.sort()
        clock = read_timer_ms(rgb)
        old_clock, self.start_clock = self.start_clock, clock
        old_marker, self.start_marker = self.start_marker, None
        self.start_diagnostics = dict(t=self.tick/self.hz, clock_ms=clock,
                                      candidates=[(round(err, 1), name, xy)
                                                  for _, err, name, xy in ranked[:3]])
        if not ranked or ranked[0][1] > 32 or (len(ranked) > 1 and ranked[1][0]-ranked[0][0] < 5):
            return
        _, _, name, marker = ranked[0]
        self.start_marker = name, marker
        if (old_marker is None or old_marker[0] != name
                or np.linalg.norm(np.subtract(marker, old_marker[1])) > 1.5
                or clock is None or old_clock is None or not 50 <= clock-old_clock <= 150):
            return
        pos = np.asarray(marker)+BIN_CENTER
        arc = np.arange(-32.*scale, 14.*scale, .25)
        xy = cycle.sample(arc)
        i = int(np.argmin(np.linalg.norm(xy-pos, axis=1)))
        station = arc[i]
        a, b = cycle.sample(np.array([station-1.5, station+1.5]))
        motion = MotionFilter(pos, atan2(*(b-a)[::-1]), 0., max(2., 7.*scale))
        motion.update(marker)
        base = LapDrive(WorldDrive(motion, self.fusion.road, self.icons, name, self.hz),
                        self.hz, True)
        self.drive = VisualD3Drive(base, self.hz, self.config, self.fusion)
        self.pulse = None
        self.launch_tick = self.tick
        self.launch_arc = station % cycle.total

    def recognize(self):
        if (self.registration is None and self.tick % 6 == 1
                and self.recognition_stamp != self.tick):
            self.recognition_stamp = self.tick
            f = self.fusion
            match = self.catalog.match(f.road, f.nonroad, f.last_blocked)
            consistent = (match is not None and self.pending is not None
                          and match.track == self.pending.track
                          and np.max(np.linalg.norm(match.cycle-self.pending.cycle, axis=1)) <= 1.)
            self.pending = match
            self.match_streak = self.match_streak+1 if consistent else int(match is not None)
            if self.match_streak >= 3:
                self.registration = match

    def act(self, rgb, **kwargs):
        self.recognize()
        if (self.registration is not None and self.drive is None and self.pulse is None
                and kwargs.get("rolling_start") is None):
            self.launch_known(rgb)
        if self.registration is not None and self.drive is not None and self.provider is None:
            self.provider = RouteProvider(self.drive, self.registration, self.race_line)
            if not self.shadow:
                self.drive.graph = self.provider
                self.drive.crossing_exit = None
                if self.static_ribbon and self.registration.ribbon is not None:
                    self.drive.map = self.drive.corridor.ribbon = RegisteredRibbon(
                        self.registration.ribbon)
                scale = self.registration.px_per_m
                if self.metric_scale and scale is not None:
                    self.drive.initial_scale = self.drive.scale.value = scale
                if self.launch_tick == self.tick:
                    self.provider.previous = self.launch_arc
        action = super().act(rgb, **kwargs)
        # In shadow keep the original graph *type* and all baseline behavior,
        # including ObservedTrackGraph's straight-crossing heuristic.
        if self.shadow and self.provider is not None:
            d = self.drive
            if action["rescue"] or d.tracker_search.get("outcome") == "readquisicion global":
                self.provider.previous = None
            elif d.preview is not None:
                self.provider.preview(d.motion.x[:2], d.motion.x[2], d.preview.s[-1])
            else:
                self.provider.previous = None
        if self.provider is not None and self.provider.stamp != self.drive.steps:
            self.provider.previous = None
        return action


class Agent(Relevo):
    """Drop-in experimental Relevo: identical handoff, different graph."""
    def __init__(self, config):
        catalog = Catalog(config["catalog"])
        super().__init__(config)
        self.classic = Classic(catalog, shadow=config.get("shadow", False),
                               metric_scale=config.get("metric_scale", False),
                               adaptive_skid=config.get("adaptive_skid", 0),
                               graph_start_tracks=config.get("graph_start_tracks", ()),
                               static_ribbon=config.get("static_ribbon", False),
                               race_line=config.get("race_line", False))

    def act(self, rgb):
        drive = self.classic.drive
        adaptive = drive.adaptive if drive is not None else None
        if adaptive is not None:
            age = drive.drift_trial.age if drive.drift else 0.
            boost = adaptive.boost_left, adaptive.boost_extra
        action = super().act(rgb)
        if adaptive is not None and self.mode != "classic":
            # The inherited call saw a proposal, not the controls that won.
            if action["rescue"]:
                adaptive.boost_left = adaptive.boost_extra = 0.
            else:
                adaptive.boost_left, adaptive.boost_extra = boost
                adaptive.observe_applied(drive, age)
        provider = self.classic.provider
        if provider is not None and action["rescue"] and self.classic.shadow:
            provider.previous = None
        return action


class MapRelevo(Agent):
    """Relevo with a precalculated route/footprint, not a per-track policy switch."""
    def __init__(self, config):
        super().__init__({
            "metric_scale": True,
            "graph_start_tracks": ("hacienda",),
            **config,
            "static_ribbon": True,
            "shadow": False,
        })


class SprintRelevo(Agent):
    """Spend nitro only with a clear, positively tracked straight."""
    def act(self, rgb):
        action = super().act(rgb)
        drive = self.classic.drive
        if (self.mode != "classic" or self.classic.registration is None or drive is None
                or drive.preview is None or drive.selected is None or action["rescue"]
                or action["brake"] or action["drift"] or not action["acceleration"]
                or abs(action["steer"]) > .16 or drive.gauge is None or drive.gauge < 13.
                or drive.motion.sensor is None or drive.motion.sigma >= .85):
            return action
        route, scale = drive.preview, drive.scale.value
        if scale is None or route.end != "horizon" or route.s[-1] < scale*43:
            return action
        ahead = route.s <= 43*scale
        if (np.max(abs(route.curvature[ahead]))*scale > .018
                or drive.traffic_cap <= drive.gauge+7.):
            return action
        action["nitro"] = True
        self.classic.last["nitro"] = True
        self.student.prev = index_to_prev(native_to_index(action))
        return action


class CupAgent(Agent):
    """Provisional cup strategy: @2170 in Hacienda, graph hybrid elsewhere."""
    def __init__(self, config):
        # Scotland uses the graph with visual scale, exactly as in the win.
        super().__init__(dict(config, metric_scale=False, adaptive_skid=0,
                              graph_start_tracks=(), shadow=False))

    def reset(self):
        super().reset()
        self.hacienda = False

    def act(self, rgb):
        self.classic.recognize()
        reg = self.classic.registration
        if (reg is not None and reg.track == "hacienda"
                and self.classic.drive is None and self.classic.pulse is None
                and self.classic.tick <= self.classic.hz*2):
            self.hacienda = True
        if not self.hacienda:
            return super().act(rgb)
        # The winning standalone neural policy keeps its own control set here;
        # these are not the restricted fallback controls inside Relevo.
        self.classic.act(rgb, external_recovery=True)
        action = self.student.act(rgb)
        drive = self.classic.drive
        if drive is not None:
            drive.brake, drive.drift, drive.steer = action["brake"], action["drift"], action["steer"]
            if action["rescue"]:
                drive.after_rescue()
        self.classic.last = dict(action)
        self.student.prev = index_to_prev(native_to_index(action))
        self.mode, self.reason = "student", "estrategia Hacienda"
        return action
