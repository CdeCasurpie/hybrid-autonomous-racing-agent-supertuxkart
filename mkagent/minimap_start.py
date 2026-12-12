"""RGB-only startup diagnostics for the toolkit's default 640x360 HUD."""
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2 as cv
import numpy as np


# Include a small margin: the icon center can approach the map rectangle edge.
X0, Y0, X1, Y1 = 0, 212, 149, 360
SEARCH_FROM_SECONDS = 1


def crop_hud(bgr):
    return bgr[Y0:Y1, X0:X1]


def templates(directory, size=None):
    for path in sorted(directory.glob("*.png")):
        im = cv.imread(str(path), cv.IMREAD_UNCHANGED)
        if im.dtype == np.uint16:
            im = np.rint(im / 257).astype(np.uint8)
        if size:
            im = cv.resize(im, (size, size), interpolation=cv.INTER_AREA)
        mask = im[..., 3] >= 220 if im.shape[2] == 4 else np.ones(im.shape[:2], bool)
        yield path.stem, im[..., :3].copy(), mask.astype(np.uint8)


def scores(image, refs):
    for name, template, mask in refs:
        score = cv.matchTemplate(image, template, cv.TM_SQDIFF, mask=mask)
        yield name, score / max(1, mask.sum() * 3)


class MarkerTemplates:
    def __init__(self, size=14):
        assets = Path.home() / ".cache/PySuperTuxKart2/1.5/data"
        ring = cv.imread(str(assets / "gui/icons/icons-frame.png"), cv.IMREAD_UNCHANGED)
        self.size = size
        self.templates = {}
        self.edge_templates = {}
        path = Path(__file__).resolve().parents[1] / "research_v4/kart_gallery/iconos_minimapa"
        for icon_path in sorted(path.glob("*.png")):
            name = icon_path.stem
            properties = ET.parse(assets / "karts" / name / "kart.xml").getroot()
            color = np.array(properties.attrib["rgb"].split()[::-1], np.float32)
            icon = cv.imread(str(icon_path), cv.IMREAD_UNCHANGED)
            if icon.dtype == np.uint16:
                icon = np.rint(icon / 257).astype(np.uint8)
            if icon.shape[2] == 3:
                icon = cv.cvtColor(icon, cv.COLOR_BGR2BGRA)
            for width, height in ((size, size), (size-1, size), (size, size-1), (size-1, size-1)):
                edge = width != size or height != size
                dest = (self.edge_templates.setdefault(name, []) if edge
                        else self.templates.setdefault(name, []))
                frame = cv.resize(ring, (width, height), interpolation=cv.INTER_LINEAR)
                for sampling in (cv.INTER_LINEAR, cv.INTER_AREA):
                    img = cv.resize(icon, (width, height), interpolation=sampling)
                    # Compare only the opaque parts, independent of the scenery.
                    opaque = img[..., 3] >= 235
                    rim = (frame[..., 3] >= 220) & (img[..., 3] <= 15)
                    frame_color = (frame[..., :3] * color).astype(np.uint8)
                    template = np.where(opaque[..., None], img[..., :3], frame_color)
                    dest.append((template, opaque.astype(np.uint8), rim.astype(np.uint8)))

    @staticmethod
    def _rmse(frame, template, mask):
        err = cv.matchTemplate(frame, template, cv.TM_SQDIFF, mask=mask)
        return np.sqrt(np.maximum(err, 0) / (3 * np.count_nonzero(mask)))

    def _cost(self, frame, item):
        template, opaque, rim = item
        face = self._rmse(frame, template, opaque)
        edge = self._rmse(frame, template, rim) if np.any(rim) else face
        return .7 * face + .3 * edge

    def score(self, frame, name, edges=False):
        score = np.minimum.reduce([self._cost(frame, a) for a in self.templates[name]])
        if not edges:
            return score
        # At the left/bottom edge truncation of the two rectangle corners
        # can produce a 13 px dimension rather than 14 px in this HUD.
        for item in self.edge_templates[name]:
            h, w = item[0].shape[:2]
            y0 = max(0, 134-self.size//2) if h < self.size else 0
            x1 = min(score.shape[1], 16-self.size//2) if w < self.size else score.shape[1]
            region = frame[y0:, :x1+w-1]
            alternate = self._cost(region, item)[:score.shape[0]-y0, :x1]
            target = score[y0:, :x1]
            np.minimum(target, alternate, out=target)
        return score

    def locate(self, history):
        if len(history) < 5:
            return None, None
        # The first observations can still be hidden by the starting pack.
        cost = np.median(history[-5:], axis=0)
        y, x = np.unravel_index(cost.argmin(), cost.shape)
        v = float(cost[y, x])
        local = cost.copy()
        local[max(0, y-6):y+7, max(0, x-6):x+7] = np.inf
        if v > 55 or local.min() - v < 5:
            return None, v
        return (int(x)+self.size//2, int(y)+self.size//2), v


def track_evidence(frames):
    """Score light ridges with darker shoulders on opposite sides."""
    # Filter the full padded crop, with no discarded bottom/left edge.
    evidence = []
    for frame in frames:
        # Suppress thin background patterns (e.g. the Ampfing wire fence).
        smooth = cv.GaussianBlur(frame.astype(np.float32), (0, 0), 1.05)
        gray = cv.cvtColor(smooth, cv.COLOR_BGR2GRAY)
        h, w = gray.shape
        padded = cv.copyMakeBorder(gray, 5, 5, 5, 5, cv.BORDER_REPLICATE)
        ridge = np.zeros_like(gray)
        for dx, dy in ((5, 0), (4, 3), (3, 4), (0, 5), (-3, 4), (-4, 3)):
            a = padded[5+dy:5+dy+h, 5+dx:5+dx+w]
            b = padded[5-dy:5-dy+h, 5-dx:5-dx+w]
            ridge = np.maximum(ridge, gray - np.maximum(a, b))
        chroma = smooth.max(2) - smooth.min(2)
        score = ridge - .1 * chroma
        evidence.append(score)
    score = np.median(evidence, axis=0)
    # Nominal map rectangle; only permit margins in the marker search.
    score[:6] = score[141:] = 0
    score[:, :7] = score[:, 142:] = 0
    return score


def track_mask(frames, marker=None):
    """Recover the visible light ribbon; do not assert hidden road is observed."""
    if not frames:
        return None
    mask = (track_evidence(frames) >= 16).astype(np.uint8)
    if marker:
        cv.circle(mask, marker, 7, 0, -1)
    # Group nearby observations without drawing arbitrary long connections.
    # A marker or a bright background can split strong evidence into pieces.
    # Link nearby pieces for component selection only; keep the raw gaps.
    grouped = cv.morphologyEx(mask, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9)))
    count, labels, stats, _ = cv.connectedComponentsWithStats(grouped)
    if count == 1:
        return mask * 255
    best = 1 + np.argmax(stats[1:, cv.CC_STAT_AREA])
    return ((labels == best) & (mask > 0)).astype(np.uint8) * 255
