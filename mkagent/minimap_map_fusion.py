"""Persistent map evidence. Occluded pixels never vote."""
import cv2 as cv
import numpy as np

from .minimap_map_observe import HUD_SHAPE, MapObserver


class MapFusion:
    def __init__(self, observer=None):
        self.observer = observer or MapObserver()
        self.score = np.zeros(HUD_SHAPE, np.float32)
        self.views = np.zeros_like(self.score)
        self.epochs = np.zeros(HUD_SHAPE, np.uint16)
        self.background = np.full(HUD_SHAPE, np.nan, np.float32)
        self.last_blocked = np.ones(HUD_SHAPE, bool)
        self.positive_streak = np.zeros(HUD_SHAPE, np.uint8)
        self.negative_streak = np.zeros(HUD_SHAPE, np.uint8)
        self.static_count = np.zeros(HUD_SHAPE, np.uint8)
        self.road = np.zeros(HUD_SHAPE, bool)
        self.candidates = np.zeros_like(self.road)
        self.nonroad = np.zeros_like(self.road)
        self.version = self.added = self.removed = self.frames = 0

    def observe(self, hud, ego=None):
        return self.update(self.observer.observe(hud, ego))

    def update(self, observation):
        self.frames += 1
        vis = ~observation.occluded
        new = vis & (np.isnan(self.background) |
                     (np.abs(self.background-observation.background) >= 10.))
        # Several near-identical frames can confirm a strong startup signal,
        # but one persistent weak background cannot get unbounded votes.
        fresh = new | (vis & self.last_blocked)
        self.static_count[fresh] = 0
        self.static_count[vis] = np.minimum(6, self.static_count[vis]+1)
        weight = np.where(fresh, 1., np.where(self.static_count <= 5, .32, 0.)) * vis
        self.epochs[new] += 1
        self.background[new] = observation.background[new]
        self.views += weight
        pos, neg = observation.positive, observation.negative
        strong = vis & (pos >= .58)
        contradiction = vis & (neg >= .85) & (pos < .18)
        self.positive_streak[vis & ~strong] = 0
        self.positive_streak[strong] = np.minimum(8, self.positive_streak[strong]+1)
        self.negative_streak[vis & ~contradiction] = 0
        self.negative_streak[contradiction] = np.minimum(8, self.negative_streak[contradiction]+1)
        self.score = np.clip(self.score + weight*(1.3*pos - .92*neg), -3.8, 3.8)
        enter = vis & ((self.score >= 1.38) | ((self.positive_streak >= 3) & (self.score >= 1.05)))
        erase = vis & ((self.score < -.65) | ((self.negative_streak >= 4) & (self.score < 1.)))
        self.candidates = (self.candidates | enter) & ~erase
        # Keep evidence for every separate piece. Only publish pieces large
        # enough to be a HUD ribbon segment, not isolated bright dots from
        # an identical startup view. No largest-component requirement.
        _, labels, stats, _ = cv.connectedComponentsWithStats(self.candidates.astype(np.uint8))
        area = stats[:, cv.CC_STAT_AREA]
        span = np.maximum(stats[:, cv.CC_STAT_WIDTH], stats[:, cv.CC_STAT_HEIGHT])
        keep = (area >= 46) | ((area >= 15) & (span >= 14))
        keep[0] = False
        next_road = keep[labels]
        self.nonroad = (self.nonroad | ((self.score <= -1.65) & vis)) & (self.score < -.3)
        self.added += int(np.count_nonzero(next_road & ~self.road))
        self.removed += int(np.count_nonzero(self.road & ~next_road))
        changed = not np.array_equal(next_road, self.road)
        self.road = next_road
        self.version += int(changed)
        self.last_blocked = observation.occluded.copy()
        return changed

    def palette(self):
        out = np.zeros((*HUD_SHAPE, 3), np.uint8)
        out[self.observer.roi] = (29, 36, 53)  # unseen
        out[(self.views > 0) & ~self.nonroad & self.observer.roi] = (111, 87, 36)
        out[self.nonroad] = (13, 17, 21)
        out[self.road] = (229, 235, 241)
        out[self.last_blocked & self.observer.roi & ~self.road] = (95, 52, 130)
        return out
