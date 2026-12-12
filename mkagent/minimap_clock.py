"""Read the default 640x360 race timer from RGB, without engine state."""
import numpy as np

# White ink of the professor build's digit font at the native HUD size,
# sampled from rendered frames. Each hexadecimal mask is one scanline.
_GLYPHS = {
    "0": ("0-7c-fe-1cf-1cf-1c7-1c7-1cf-1fe-fe-0", "0-3e-ff-e7-1e7-1e7-1e7-1e7-ff-7e-0"),
    "1": ("0-0-7e-7f-7f-7c-7c-3c-3c-3c-0", "0-0-3f-3f-3f-3e-3c-3c-3c-3c-0"),
    "2": ("0-0-3f-7f-7c-78-3c-1c-7e-7f-0", "0-0-3f-7f-78-78-38-3c-7e-7f-0"),
    "3": ("0-0-3f-3f-38-3c-3e-78-7c-7f-1e", "0-0-3f-7f-78-38-7e-78-78-7e-1c"),
    "4": ("0-fc-fc-ee-ee-e6-e7-1ff-1ff-f0-e0", "0-f8-fc-ec-ee-ee-e6-3ff-3ff-1e0-c0"),
    "5": ("0-0-7e-1e-e-3e-7c-78-7c-7f-1c", "0-0-3f-f-f-1f-3e-38-3c-3f-1e"),
    "6": ("0-f8-fe-1f-f-ff-1df-18f-1fe-fc-0",),
    "7": ("0-0-7f-7f-7f-78-7c-3c-3e-1e-1c",),
    "8": ("0-3c-ff-e7-e7-ff-1e7-1e7-1e7-fe-0", "0-38-1ee-1cf-1cf-fe-1cf-1cf-1cf-fe-0"),
    "9": ("0-3e-ff-f3-1f3-1ff-1f0-f0-ff-3e-0", "0-7c-ff-1e3-1e7-1fe-1e0-1e0-fe-7e-0"),
    ":": ("0-0-7-f-f-0-0-7-f-f-0",),
    ".": ("0-0-0-0-0-0-0-7-f-f-0",),
}


def _decode(value):
    rows = np.array([int(x, 16) for x in value.split("-")], np.uint16)
    width = int(rows.max()).bit_length()
    return (rows[:, None] >> np.arange(width) & 1).astype(bool)


GLYPHS = {key: [_decode(s) for s in variants] for key, variants in _GLYPHS.items()}
TIMER_ROI = (slice(11, 22), slice(540, 636))


def _cost(ink, glyph):
    width = max(ink.shape[1], glyph.shape[1])
    a, b = (np.pad(m, ((0, 0), (1, width+1-m.shape[1]))) for m in (ink, glyph))
    return min(np.count_nonzero(a != np.roll(b, dx, axis=1))
               for dx in (-1, 0, 1)) / max(1, np.count_nonzero(a | b))


def read_timer_ms(rgb):
    """Return integer milliseconds, or None for an absent/unrecognized HUD."""
    if rgb.shape != (360, 640, 3):
        raise ValueError("Timer OCR requires 640x360 RGB")
    pixels = rgb[TIMER_ROI]
    white = pixels.min(2) >= 220
    columns = np.flatnonzero(white.any(0))
    groups = np.split(columns, np.flatnonzero(np.diff(columns) > 1)+1)
    if len(groups) != 9 or any(not 2 <= len(g) <= 11 for g in groups):
        return None
    text = []
    for i, group in enumerate(groups):
        ink = white[:, group]
        keys = ":" if i == 2 else "." if i == 5 else "0123456789"
        possible = sorted((min(_cost(ink, m) for m in GLYPHS[k]), k) for k in keys)
        error, key = possible[0]
        if error > .32 or (len(possible) > 1 and possible[1][0] - error < .035):
            return None
        text.append(key)
    text = "".join(text)
    minute, second, ms = int(text[:2]), int(text[3:5]), int(text[6:])
    return (minute*60 + second)*1000 + ms if second < 60 else None
