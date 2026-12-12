"""Privileged state -> fixed-size observation vector for the teacher, in the kart's own frame.

"Almost visible" design: only things a camera+HUD could plausibly reveal are encoded
(track ahead within ~100 m, opponents/items within ~60 m, own item/nitro/position).
Kart frame: forward = (front - location) flattened on XZ, right = (f_z, -f_x); Y is up.
"""
from __future__ import annotations

import numpy as np

K_TRACK = 12          # lookahead centerline nodes
K_OPP = 4             # nearest opponents
K_ITEM = 4            # nearest items ahead
OPP_RADIUS = 60.0
ITEM_RADIUS = 60.0
N_POWERUP = 11        # pystk2.Powerup.Type: NOTHING..ANVIL (values 0..10)
N_ITEM_TYPE = 6       # pystk2.Item.Type: BONUS_BOX..EASTER_EGG (values 0..5)
N_ATTACH = 10         # attachment type values seen up to 9 (9 == NOTHING); one-hot over 0..9

# Teacher / student action space (factorized discrete).
STEER_BINS = np.linspace(-1.0, 1.0, 9).astype(np.float32)
ACCEL_BINS = np.array([0.0, 0.5, 1.0], np.float32)
ACTION_NVEC = (9, 3, 2, 2, 2, 2, 2, 2)  # steer, accel, brake, nitro, drift, fire, rescue, look_back
BINARY_NAMES = ("brake", "nitro", "drift", "fire", "rescue", "look_back")

OBS_DIM = (
    K_TRACK * 4            # lat, fwd, dy, half-width
    + 4                    # lateral offset, heading sin/cos, curvature proxy
    + 12                   # speed, vel_lc(3), yaw rate, jumping, on_road, energy, skid, pos, lap frac, laps frac
    + N_POWERUP + 1        # powerup one-hot + count
    + N_ATTACH + 1         # attachment one-hot + time left
    + K_OPP * 6            # lat, fwd, rel v_fwd, rel v_lat, progress gap, mask
    + 2                    # race gap to kart ahead / behind (progress, m)
    + K_ITEM * (3 + N_ITEM_TYPE)
    + 8                    # previous action (steer, accel, 6 binaries)
)


class TrackInfo:
    def __init__(self, track: dict):
        self.nodes = np.asarray(track["path_nodes"], np.float32)        # (N, 2, 3) segment start/end
        self.width = np.asarray(track["path_width"], np.float32).reshape(-1)
        self.length = float(track["length"])
        off = np.asarray(track["successor_offsets"])
        val = np.asarray(track["successor_values"])
        n = len(self.nodes)
        self.next = np.array([val[off[i]] if off[i + 1] > off[i] else (i + 1) % n for i in range(n)], np.int64)
        # Precompute lookahead chains (first successor).
        chain = np.zeros((n, K_TRACK), np.int64)
        for i in range(n):
            j = i
            for k in range(K_TRACK):
                chain[i, k] = j
                j = self.next[j]
        self.chain = chain


def _frame(kart):
    loc = np.asarray(kart["location"], np.float32)
    f = np.asarray(kart["front"], np.float32) - loc
    f2 = np.array([f[0], f[2]], np.float32)
    nrm = float(np.hypot(*f2)) or 1.0
    f2 /= nrm
    r2 = np.array([f2[1], -f2[0]], np.float32)
    return loc, f2, r2


def _to_local(points, loc, f2, r2):
    d = np.asarray(points, np.float32) - loc
    dxz = d[..., [0, 2]]
    return dxz @ r2, dxz @ f2, d[..., 1]


def _onehot(i, n):
    v = np.zeros(n, np.float32)
    if 0 <= int(i) < n:
        v[int(i)] = 1.0
    return v


def kart_features(state: dict, track: TrackInfo, slot: int, prev_action: np.ndarray | None = None,
                  num_karts: int = 8, laps: int = 3) -> np.ndarray:
    karts = state["karts"]
    me = next(k for k in karts if k["id"] == slot)
    loc, f2, r2 = _frame(me)
    out = []

    # --- track ahead ---
    node = int(me["node"]) if me["node"] is not None and 0 <= int(me["node"]) < len(track.nodes) else 0
    idx = track.chain[node]
    pts = track.nodes[idx, 1]                                   # segment end points ahead
    lat, fwd, dy = _to_local(pts, loc, f2, r2)
    out += [np.stack([lat / 50.0, fwd / 50.0, dy / 10.0, track.width[idx] / 20.0], 1).reshape(-1)]

    a, b = track.nodes[node, 0], track.nodes[node, 1]
    seg = np.array([b[0] - a[0], b[2] - a[2]], np.float32)
    seg /= (np.hypot(*seg) or 1.0)
    seg_r = np.array([seg[1], -seg[0]], np.float32)
    rel = np.array([loc[0] - a[0], loc[2] - a[2]], np.float32)
    lateral = float(rel @ seg_r) / max(track.width[node] / 2.0, 1.0)
    sin_h = float(f2[0] * seg[1] - f2[1] * seg[0])
    cos_h = float(f2 @ seg)
    curv = float(np.arctan2(lat[min(4, K_TRACK - 1)], max(fwd[min(4, K_TRACK - 1)], 1.0)))
    out += [np.array([np.clip(lateral, -3, 3), sin_h, cos_h, curv], np.float32)]

    # --- own dynamics / status ---
    vlc = np.asarray(me["velocity_lc"] if me["velocity_lc"] is not None else [0, 0, me["speed"]], np.float32)
    angv = np.asarray(me["angular_velocity"], np.float32)
    out += [np.array([
        me["speed"] / 30.0, vlc[0] / 30.0, vlc[1] / 30.0, vlc[2] / 30.0, angv[1] / 3.0,
        float(me["jumping"]), float(me["is_on_road"]), min(float(me["energy"]), 20.0) / 10.0,
        float(me["skeed_factor"] or 1.0) - 1.0, (me["position"] - 1) / max(num_karts - 1, 1),
        (float(me["distance_down_track"]) / max(track.length, 1.0)) % 1.0,
        float(me["finished_laps"]) / max(laps, 1),
    ], np.float32)]
    out += [_onehot(me["powerup"]["type"], N_POWERUP), np.array([me["powerup"]["num"] / 3.0], np.float32)]
    out += [_onehot(me["attachment"]["type"], N_ATTACH),
            np.array([min(me["attachment"]["time_left"], 20.0) / 10.0], np.float32)]

    # --- opponents ---
    others = [k for k in karts if k["id"] != slot]
    opp = np.zeros((K_OPP, 6), np.float32)
    if others:
        oloc = np.stack([np.asarray(k["location"], np.float32) for k in others])
        olat, ofwd, _ = _to_local(oloc, loc, f2, r2)
        dist = np.hypot(olat, ofwd)
        order = [i for i in np.argsort(dist) if dist[i] < OPP_RADIUS][:K_OPP]
        my_v = np.asarray(me["velocity"], np.float32)[[0, 2]]
        for row, i in enumerate(order):
            ov = np.asarray(others[i]["velocity"], np.float32)[[0, 2]] - my_v
            gap = float(others[i]["overall_distance"]) - float(me["overall_distance"])
            opp[row] = [olat[i] / 30.0, ofwd[i] / 30.0, (ov @ f2) / 30.0, (ov @ r2) / 30.0,
                        np.clip(gap, -100, 100) / 50.0, 1.0]
        gaps = np.array([float(k["overall_distance"]) - float(me["overall_distance"]) for k in others])
        ahead = gaps[gaps > 0].min() if (gaps > 0).any() else 100.0
        behind = -gaps[gaps <= 0].max() if (gaps <= 0).any() else 100.0
    else:
        ahead = behind = 100.0
    out += [opp.reshape(-1), np.array([min(ahead, 100.0) / 50.0, min(behind, 100.0) / 50.0], np.float32)]

    # --- items ahead ---
    items = np.zeros((K_ITEM, 3 + N_ITEM_TYPE), np.float32)
    its = state.get("items") or []
    if its:
        iloc = np.stack([np.asarray(i["location"], np.float32) for i in its])
        ilat, ifwd, _ = _to_local(iloc, loc, f2, r2)
        dist = np.hypot(ilat, ifwd)
        cand = [i for i in np.argsort(dist) if dist[i] < ITEM_RADIUS and ifwd[i] > -2.0][:K_ITEM]
        for row, i in enumerate(cand):
            items[row, :3] = [ilat[i] / 30.0, ifwd[i] / 30.0, 1.0]
            items[row, 3:] = _onehot(its[i]["type"], N_ITEM_TYPE)
    out += [items.reshape(-1)]

    out += [np.zeros(8, np.float32) if prev_action is None else np.asarray(prev_action, np.float32)]
    v = np.concatenate(out).astype(np.float32)
    assert v.shape[0] == OBS_DIM, (v.shape, OBS_DIM)
    return np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)


# --- action conversions -----------------------------------------------------------------------

def native_to_index(a) -> np.ndarray:
    """pystk2.Action (or dict) -> factorized discrete indices (len 8)."""
    g = (lambda k: a[k]) if isinstance(a, dict) else (lambda k: getattr(a, k, 0))
    steer = int(np.argmin(np.abs(STEER_BINS - float(g("steer")))))
    accel = int(np.argmin(np.abs(ACCEL_BINS - float(g("acceleration")))))
    return np.array([steer, accel] + [int(bool(g(n))) for n in BINARY_NAMES], np.int64)


def index_to_action(idx) -> dict:
    idx = [int(x) for x in idx]
    d = {"steer": float(STEER_BINS[idx[0]]), "acceleration": float(ACCEL_BINS[idx[1]])}
    for n, v in zip(BINARY_NAMES, idx[2:]):
        d[n] = bool(v)
    return d


def index_to_prev(idx) -> np.ndarray:
    """Compact previous-action feature (steer, accel, 6 binaries)."""
    idx = np.asarray(idx)
    return np.concatenate([[STEER_BINS[idx[0]], ACCEL_BINS[idx[1]]], idx[2:].astype(np.float32)]).astype(np.float32)
