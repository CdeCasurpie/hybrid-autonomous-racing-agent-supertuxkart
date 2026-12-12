"""Classical minimap marker pilot: alpha-masked matching + causal motion prior."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def track(frames, icon):
    templates = []
    for size in (9, 11, 13, 15, 17):
        rgba = cv2.resize(icon, (size,size), interpolation=cv2.INTER_AREA)
        templates.append((rgba[:,:,:3].copy(), (rgba[:,:,3]>180).astype("uint8"), size))
    previous = None
    outputs = []
    for rgb in frames:
        image = np.ascontiguousarray(rgb[:,:,::-1])
        best = (-np.inf, -np.inf, None)
        for tpl, mask, size in templates:
            raw = cv2.matchTemplate(image, tpl, cv2.TM_SQDIFF_NORMED, mask=mask)
            score = 1 - np.nan_to_num(raw, nan=1., posinf=1., neginf=1.)
            if previous is None:
                rank = score
            else:
                yy,xx = np.ogrid[:raw.shape[0],:raw.shape[1]]
                dist = np.hypot(xx+size/2-previous[0], yy+size/2-previous[1])
                rank = score - .005 * np.minimum(dist,30)
            y,x = np.unravel_index(np.argmax(rank),rank.shape)
            if rank[y,x] > best[0]:
                best = (rank[y,x],score[y,x],np.array([x+size/2,y+size/2]))
        confidence = float(best[1])
        previous = best[2] if confidence >= .76 else None
        outputs.append((best[2],confidence))
    return np.asarray([p for p,_ in outputs]), np.asarray([c for _,c in outputs])


def main(a):
    by_track = {}
    icon = cv2.imread(str(a.icon), cv2.IMREAD_UNCHANGED)
    if icon is None or icon.ndim != 3 or icon.shape[-1] != 4:
        raise ValueError("Expected original RGBA kart icon")
    a.out.mkdir(parents=True, exist_ok=True)
    for path in sorted(a.data.glob("*.npz")):
        with np.load(path) as z:
            frames, phase, name, seed = z["hud"], z["phase"], str(z["track"]), int(z["seed"])
        xy, score = track(frames,icon)
        by_track.setdefault(name,{})[seed] = (xy,score,phase)
        cells = []
        for i in np.linspace(0,len(frames)-1,18).astype(int):
            img = frames[i][:,:,::-1].copy()
            x,y = xy[i].astype(int)
            cv2.drawMarker(img,(x,y),(255,255,255),cv2.MARKER_CROSS,9,1)
            cv2.putText(img,f"{score[i]:.2f}",(4,16),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1)
            cells.append(img)
        cv2.imwrite(str(a.out/f"{name}_{seed}_tracks.png"), np.vstack([np.hstack(cells[i:i+6]) for i in range(0,18,6)]))
    result = {}
    for name,trials in by_track.items():
        xy,score,phase = trials[a.train]
        ref, labels = xy[score>=.76], phase[score>=.76]
        xy,score,truth = trials[a.test]
        ok = score>=.76
        row = dict(n=len(truth), accepted=int(ok.sum()), calibrated_points=len(ref))
        if len(ref) and ok.any():
            # Diagnostic with a map calibrated on a different race, not a deployable localizer.
            nn = ((xy[ok,None]-ref[None])**2).sum(-1).argmin(-1)
            err = abs((labels[nn]-truth[ok]+.5)%1-.5)*256
            row.update(sector_mae=float(err.mean()),within_5_accepted=float((err<=5).mean()),
                       within_5_all=float((err<=5).sum()/len(truth)))
        result[name] = row
    (a.out/"results.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for x in ("icon","data","out"):
        p.add_argument("--"+x,type=Path,required=True)
    p.add_argument("--train",type=int,default=9601)
    p.add_argument("--test",type=int,default=9602)
    main(p.parse_args())
