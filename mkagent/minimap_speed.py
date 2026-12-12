"""Read the original toolkit's speed gauge from 640×360 RGB."""
import numpy as np


# RaceGUI::drawSpeedEnergyRank: the endpoints at 0, 5, ..., 40 m/s.
_RIM = np.array([[.201, 1.023], [.036, .831], [-.029, .589], [.018, .337],
                 [.169, .134], [.391, .014], [.642, 0.], [.878, .098], [1.046, .285]])
_CENTER = np.array([.546, .566])
_SPEEDS = np.arange(.5, 40., .5)
_ENDPOINTS = np.column_stack([np.interp(_SPEEDS, np.arange(0, 41, 5), _RIM[:, k])
                              for k in range(2)])
# Stay inside the lit rim, avoiding the central rank and external nitro arc.
_RAYS = np.rint([518, 249] + 102*(_CENTER+np.linspace(.62, .92, 7)[:, None, None]
                                  * (_ENDPOINTS[None]-_CENTER))).astype(int)
_CALIBRATED = np.r_[0., _SPEEDS+.25]


def read_speed_m_s(rgb):
    """Visual speed on a race HUD; None for inconsistent or saturated fill."""
    if rgb.shape != (360, 640, 3):
        raise ValueError("The speed gauge reader requires 640×360 RGB")
    r, g, b = rgb[_RAYS[..., 1], _RAYS[..., 0]].astype(np.int16).transpose(2, 0, 1)
    lit = ((r > 205) & (g > 30) & (b < 68) & (r-b > 153) & (r-g > -30)).mean(0)
    # A real gauge fills from the first sector to its tip. Isolated bright
    # pixels later in the arc are not a plausible speed measurement.
    cumulative = np.r_[0., np.cumsum(1-2*lit)]
    idx = int(cumulative.argmin())
    disagreement = (1-lit[:idx]).sum() + lit[idx:].sum()
    if idx >= len(_SPEEDS)-1 or disagreement > 5.5:
        return None
    return float(_CALIBRATED[idx])
