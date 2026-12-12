"""Offline condition audit, uncertainty calibration and causal appearance memory."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from . import track_geometry as tg
from .closed_loop import RGBProvider
from .geo_collect import labels
from .oracle2 import Path_


def residual(y, target):
    e = y - target
    e[:, 1] = (e[:, 1] + np.pi) % (2 * np.pi) - np.pi
    return e


def infer(net, frames, ids):
    features, means, scales = [], [], []
    with torch.inference_mode():
        for ix in np.array_split(ids, max(1, (len(ids) + 127) // 128)):
            x = torch.from_numpy(frames[ix[:, None] - np.arange(net.n)]).to(net.dev)
            f = net.net.backbone(net.net.preprocess(x))
            pred = net.head((f - net.fm) / net.fs)
            features.append(f.cpu().numpy())
            means.append((pred[:, :8] * net.sd + net.mu).cpu().numpy())
            scales.append(((pred[:, 8:].clamp(-6, 4) / 2).exp() * net.sd).cpu().numpy())
    return tuple(map(np.concatenate, (features, means, scales)))


def groups(z, ids, g, route, wp):
    out = {}
    for name, val, limits in (
        ("heading_deg", np.abs(np.degrees(z["herr"][ids])), [15, 45, 90]),
        ("lateral_m", np.abs(z["lat"][ids]), [1, 3, 6]),
    ):
        edges = [-np.inf, *limits, np.inf]
        for lo, hi in zip(edges[:-1], edges[1:]):
            out[f"{name}_{lo:g}_{hi:g}"] = (lo <= val) & (val < hi)
    u, v = wp[:, 1] - wp[:, 0], wp[:, 2] - wp[:, 1]
    kap = 2 * abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) / np.maximum(
        np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) * np.linalg.norm(u + v, axis=1), 1e-6)
    for lo, hi in zip([0, .02, .06], [.02, .06, np.inf]):
        out[f"curvature_{lo}_{hi}"] = (lo <= kap) & (kap < hi)
    node = z["node"][ids]
    near_branches = set(g.branches())
    for _ in range(3):
        near_branches |= {n for b in near_branches for n in (g.pred[b] + g.succ[b])}
    out["branch_near"] = np.isin(node, list(near_branches))
    out["branch_far"] = ~out["branch_near"]
    out["not_main_route"] = (node >= 0) & ~np.isin(node, route)
    out["on_road"] = z["on_road"][ids]
    out["off_road"] = ~out["on_road"]
    t = z["t"]
    last = np.maximum.accumulate(np.where(z["rescue"], t, -np.inf))
    out["recent_rescue_press"] = t[ids] - last[ids] <= 3
    out["no_recent_rescue_press"] = ~out["recent_rescue_press"]
    return out


def panel(rgb, true, pred, output):
    # No camera calibration: RGB and kart-local metres in separate panels.
    img = np.full((288, 768, 3), 245, np.uint8)
    img[:, :512] = cv2.resize(rgb[:, :, ::-1], (512, 288))
    scale = 105 / max(20, np.abs(np.vstack([true, pred])).max())
    origin = np.array([640, 147])
    cv2.line(img, (640, 26), (640, 273), (180, 180, 180), 1)
    cv2.line(img, (517, 147), (763, 147), (180, 180, 180), 1)
    for name, points, col, row in (("true", true, (30, 150, 30), 20), ("RGB", pred, (190, 70, 30), 40)):
        p = np.round(origin + np.vstack([[0, 0], points]) * [scale, -scale]).astype(np.int32)
        cv2.polylines(img, [p], False, col, 2, cv2.LINE_AA)
        for i, pt in enumerate(p[1:]):
            cv2.circle(img, pt, 4, col, -1)
            cv2.putText(img, str((5, 10, 20)[i]), pt, cv2.FONT_HERSHEY_SIMPLEX, .4, col, 1)
        cv2.putText(img, name, (521, row), cv2.FONT_HERSHEY_SIMPLEX, .45, col, 1)
    cv2.putText(img, "x right / z up (m)", (523, 280), cv2.FONT_HERSHEY_SIMPLEX, .45, (40, 40, 40), 1)
    cv2.imwrite(str(output), img)


def memory(desc, t):
    # Causal bank at 2 Hz. A 25 s exclusion is elapsed RGB time, not track/lap state.
    desc = desc / np.maximum(np.linalg.norm(desc, axis=1, keepdims=True), 1e-6)
    seq = np.concatenate([desc, np.roll(desc, 15, axis=0), np.roll(desc, 30, axis=0)], 1)
    bank = np.arange(30, len(t), 15)
    scores = seq @ seq[bank].T / 3
    scores[t[:, None] - t[bank][None] < 25] = -np.inf
    winner = scores.argmax(1)
    best = scores[np.arange(len(t)), winner]
    return bank[winner], (best > .75)


def stats(e, mask):
    return dict(n=int(mask.sum()), mae=float(e[mask].mean()) if mask.any() else None)


def main(a):
    net = RGBProvider(a.student, a.probe)
    a.out.mkdir(exist_ok=True, parents=True)
    report, calibration, confirmation = {}, [], []
    for p in sorted(a.data.glob("*.npz")):
        z = np.load(p)
        seed = int(z["seed"])
        if seed not in (a.calibrate, a.confirm):
            continue
        track = str(z["track"])
        rgb, ticks = z["frame"], z["tick"]
        ids = np.flatnonzero(np.r_[False, False, ticks[2:] - ticks[:-2] == 4])
        f, y, sig = infer(net, rgb, ids)
        wp, vis = z["wp"][ids], z["wp_vis"][ids]
        target = np.c_[z["lat"][ids], z["herr"][ids], wp.reshape(-1, 6)]
        e = residual(y, target)
        if seed == a.calibrate:
            calibration.append(abs(e) / sig)
            continue
        confirmation.append((track, e, sig))
        pred = y[:, 2:].reshape(-1, 3, 2)
        err = np.linalg.norm(pred - wp, axis=2)
        g = tg.load(track)
        r = Path_(g, "main", 1.)
        cond = groups(z, ids, g, g.route(), wp)
        d = report[p.stem] = {}
        d["race_finished"] = bool(z["finished"])
        d["conditions"] = {str(h): {n: stats(err[:, j], v) for n, v in (
            cond | {"front_cone": vis[:, j], "outside_cone": ~vis[:, j], "behind_kart": wp[:, j, 1] < 0}
        ).items()} for j, h in enumerate([5, 10, 20])}
        worst = np.argsort(err[:, 2])[-3:]
        d["extremes"] = []
        main_nodes = set(r.seq)
        for i in [int(np.argsort(err[:, 2])[len(ids) // 4]), *map(int, worst)]:
            k = {key: z[key][ids[i]] for key in ("location", "front", "node")}
            again = labels(r, k)[2]
            base = r.project(k["location"], int(k["node"]))
            route_xz = r.p[(base + np.rint(np.array([5, 10, 20]) / r.ds).astype(int)) % len(r.p)][:, [0, 2]]
            forward = (k["front"] - k["location"])[[0, 2]]
            forward = forward / max(np.linalg.norm(forward), 1e-9)
            right = forward[::-1] * [1, -1]
            reconstructed = k["location"][[0, 2]] + wp[i, :, :1] * right + wp[i, :, 1:] * forward
            d["extremes"].append(dict(sample=int(ids[i]), node=int(k["node"]), wp=wp[i].tolist(),
                                      pred=pred[i].tolist(), recomputed_mae=float(abs(again - wp[i]).mean()),
                                      inverse_xz_max_error_m=float(np.max(abs(reconstructed - route_xz))),
                                      main_route_node=int(k["node"]) in main_nodes))
            panel(rgb[ids[i]], wp[i], pred[i], a.out / f"{track}_{seed}_{ids[i]}.png")
        alt = np.stack([cv2.resize(x, (16, 9), interpolation=cv2.INTER_AREA).ravel() for x in rgb[ids]]).astype("f4")
        alt -= alt.mean(1, keepdims=True)
        d["memory"] = {}
        s, t, lap = (z[key][ids] for key in ("s", "t", "lap"))
        for name, desc in (("resnet", f), ("downsampled_rgb", alt)):
            match, accept = memory(desc, t)
            old = accept & (lap[match] < lap)  # evaluation only
            ds = abs(s[match] - s)
            mixed = np.where(accept[:, None, None], .5 * (pred + pred[match]), pred)
            em = np.linalg.norm(mixed - wp, axis=2)
            d["memory"][name] = dict(accepted=int(accept.sum()), previous_lap=int(old.sum()),
                                     location_error_old_lap=stats(np.minimum(ds, float(r.s[-1] + r.ds) - ds), old),
                                     outside_wp20_before=stats(err[:, 2], ~vis[:, 2]),
                                     outside_wp20_after=stats(em[:, 2], ~vis[:, 2]))
        if "items_json" in z:
            items = [json.loads(x) for x in z["items_json"]]
            types = sorted({int(i["type"]) for row in items for i in row})
            d["item_frames"] = {k: sum(any(i["type"] == k for i in row) for row in items) for k in types}
            d["banana_ahead_frames"] = sum(any(i["type"] == 1 and 0 < i["local_xyz"][2] <= 15 and
                                           abs(i["local_xyz"][0]) < 2 for i in row) for row in items)
            shapes, hooks = {}, []
            for layer in ("layer2", "layer3", "layer4"):
                def size_hook(_mod, _in, out, name=layer):
                    shapes[name] = list(out.shape[1:])
                hooks.append(getattr(net.net.backbone, layer).register_forward_hook(size_hook))
            try:
                infer(net, rgb, ids[:1])
            finally:
                for h in hooks:
                    h.remove()
            d["obstacle_spatial_feature_shapes"] = shapes
    if not calibration or not confirmation or a.calibrate == a.confirm:
        raise ValueError("Need separate calibration and confirmation races")
    cal = np.concatenate(calibration)
    scale = np.quantile(cal, .6827, axis=0)
    report["calibration"] = dict(calibration_seed=a.calibrate, confirmation_seed=a.confirm, scale=scale.tolist())
    report["calibration"]["per_track"] = {
        track: calibration_metrics(e, sig, scale) for track, e, sig in confirmation
    }
    e = np.concatenate([row[1] for row in confirmation])
    sig = np.concatenate([row[2] for row in confirmation])
    report["calibration"].update(calibration_metrics(e, sig, scale))
    (a.out / "results.json").write_text(json.dumps(report, indent=2))


def calibration_metrics(e, sig, scale):
    wp_error = np.linalg.norm(e[:, 2:].reshape(-1, 3, 2), axis=2)
    sd = np.linalg.norm(sig[:, 2:].reshape(-1, 3, 2), axis=2)
    risk = {}
    for j, h in enumerate((5, 10, 20)):
        bad = wp_error[:, j] > 5
        n, m = int(bad.sum()), int((~bad).sum())
        negative = np.sort(sd[~bad, j])
        left = np.searchsorted(negative, sd[bad, j], side="left")
        right = np.searchsorted(negative, sd[bad, j], side="right")
        high = sd[:, j] >= np.quantile(sd[:, j], .9)
        risk[h] = dict(danger_n=n, total=n + m, danger_rate=float(bad.mean()),
                       high_uncertainty_danger_rate=float(bad[high].mean()),
                       auroc=float((left + right).sum() / (2 * n * m)) if n and m else None)
    return dict(before=(abs(e) <= sig).mean(0).tolist(), after=(abs(e) <= sig * scale).mean(0).tolist(),
                danger_gt_5m=risk)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("student", "probe", "data", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--calibrate", type=int, default=9501)
    p.add_argument("--confirm", type=int, default=9502)
    main(p.parse_args())
