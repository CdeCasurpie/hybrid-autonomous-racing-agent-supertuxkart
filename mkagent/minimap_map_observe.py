"""Photometric evidence for the race HUD; no track identity or geometry."""
from dataclasses import dataclass

import cv2 as cv
import numpy as np


HUD_SHAPE = (148, 149)
HUD_RECT = np.s_[6:141, 7:142]


@dataclass
class MapObservation:
    # Probability-like signed evidence; masked pixels must not be voted on.
    positive: np.ndarray
    negative: np.ndarray
    occluded: np.ndarray
    background: np.ndarray


class MapObserver:
    def __init__(self, detector=None, traffic=False):
        self.templates = []
        if detector is not None:
            for bank in detector.templates.values():
                image, opaque, _ = bank[0]
                for size in ((11, 12, 14) if traffic else (14,)):
                    face = cv.resize(image, (size, size), interpolation=cv.INTER_AREA)
                    mask = cv.resize(opaque, (size, size), interpolation=cv.INTER_NEAREST)
                    if mask.sum() >= 12:
                        self.templates.append((face, mask))
        self.roi = np.zeros(HUD_SHAPE, dtype=bool)
        self.roi[HUD_RECT] = True

    def _occlusion(self, hud, ego, chroma):
        covered = np.zeros(HUD_SHAPE, np.uint8)
        if ego is not None:
            cv.circle(covered, tuple(np.rint(ego).astype(int)), 9, 1, -1)
        # Do not depend on the identity/draw order of rival karts. A distinct
        # match is enough to veto its whole footprint, even at an overlap.
        for image, mask in self.templates:
            size = image.shape[0]
            sq = cv.matchTemplate(hud, image, cv.TM_SQDIFF, mask=mask)
            good = (sq <= (23.**2)*3*int(mask.sum())).astype(np.uint8)
            good = good & (sq <= cv.erode(sq, np.ones((5, 5), np.uint8)))
            for y, x in np.argwhere(good):
                cv.rectangle(covered, (int(x)-1, int(y)-1),
                             (int(x)+size, int(y)+size), 1, -1)
        # Spare cue for partially occluded colorful icons. Large colored
        # scenery regions are not automatically declared HUD overlays.
        vivid = (chroma > 110).astype(np.uint8)
        n, labels, stats, _ = cv.connectedComponentsWithStats(vivid)
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if 5 <= area <= 100 and 3 <= w <= 17 and 3 <= h <= 17:
                if np.std(hud[y:y+h, x:x+w].mean(2)) > 30:
                    covered[max(0, y-1):y+h+1, max(0, x-1):x+w+1] |= (
                        cv.dilate((labels == i).astype(np.uint8), np.ones((3, 3), np.uint8))
                        [max(0, y-1):y+h+1, max(0, x-1):x+w+1])
        return covered != 0

    def observe(self, hud, ego=None):
        if hud.shape != (*HUD_SHAPE, 3) or hud.dtype != np.uint8:
            raise ValueError("Expected the uint8 BGR HUD crop from a 640×360 frame")
        rgb = hud.astype(np.float32)
        chroma = np.ptp(rgb, axis=2)
        occluded = self._occlusion(hud, ego, chroma)
        img = cv.GaussianBlur(rgb, (3, 3), .65)
        pad = 9
        h, w = HUD_SHAPE
        padded = cv.copyMakeBorder(img, pad, pad, pad, pad, cv.BORDER_REFLECT_101)
        # The HUD rectangle clips the overlay, not the camera. Its margins
        # still provide background samples for a curve at the very edge.
        bad = np.pad(occluded, pad, constant_values=True)
        positive = np.zeros(HUD_SHAPE, np.float32)
        contrast = np.zeros_like(positive)
        bg = img.mean(2)
        for r in (3, 5, 8):
            diag = round(r*.707)
            for dx, dy in ((r, 0), (0, r), (diag, diag), (diag, -diag)):
                lo = np.s_[pad-dy:pad-dy+h, pad-dx:pad-dx+w]
                hi = np.s_[pad+dy:pad+dy+h, pad+dx:pad+dx+w]
                a, b = padded[lo], padded[hi]
                average = .5*(a+b)
                delta = img-average
                available = np.maximum(255.-average, 18)
                alpha = delta.sum(2)/available.sum(2)
                fit = np.abs(delta-alpha[..., None]*available).mean(2)
                ridge = np.minimum((img-a).mean(2), (img-b).mean(2))
                valid = ~(bad[lo] | bad[hi])
                weight = (np.clip((ridge-6.)/24., 0., 1.)
                          * np.clip((.81-alpha)/.17, 0., 1.)
                          * np.clip((20.-fit)/13., 0., 1.))
                weight *= valid
                contrast = np.maximum(contrast, np.where(valid, ridge, 0.))
                bg = np.where(weight > positive, average.mean(2), bg)
                positive = np.maximum(positive, weight)

        # An opaque stripe or isolated highlights can fit one pair of
        # shoulders. The HUD fill also has a brightness floor over dark
        # backgrounds; preserve gradients below it as unknown edges.
        level = np.median(rgb, axis=2)
        positive *= np.clip((level-108.)/22., 0., 1.)
        # The red lap glyph is not background; confirm it only across
        # neighbouring ribbon evidence. Otherwise leave it ambiguous.
        b, g, r = rgb.transpose(2, 0, 1)
        reddish = ((r-g > 26.) & (r-b > 26.) & (r > 65.) & (g < .63*r) & self.roi)
        _, labels, sizes, _ = cv.connectedComponentsWithStats(reddish.astype(np.uint8))
        red_glyph = ((sizes[:, cv.CC_STAT_AREA] <= 48) & (sizes[:, cv.CC_STAT_AREA] >= 3)
                     & (np.minimum(sizes[:, cv.CC_STAT_WIDTH], sizes[:, cv.CC_STAT_HEIGHT]) <= 5)
                     & (np.maximum(sizes[:, cv.CC_STAT_WIDTH], sizes[:, cv.CC_STAT_HEIGHT]) <= 14))
        red_glyph[0] = False
        red = red_glyph[labels]
        support = cv.filter2D((positive > .43).astype(np.float32), -1, np.ones((7, 7), np.float32))
        positive = np.where(red & (support >= 10.) & ~occluded, np.maximum(positive, .72), positive)
        blocked = (red & (support < 10.) & (chroma > 95.)) | occluded | ~self.roi
        # Flat, well-exposed pixels provide weak negative evidence. A low
        # ridge alone is not reliable on bright/low-contrast backgrounds.
        texture = np.abs(cv.Laplacian(img.mean(2), cv.CV_32F))
        negative = np.clip((10.-contrast)/10., 0., 1.) * np.clip((235.-bg)/65., 0., 1.)
        negative *= np.clip((20.-texture)/20., 0., 1.)
        negative = np.maximum(negative, np.clip((115.-level)/17., 0., 1.))
        negative *= 1.-positive
        negative[red] = 0.
        positive[blocked] = 0.
        negative[blocked] = 0.
        return MapObservation(positive, negative, blocked, bg)
