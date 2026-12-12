"""Passive loop closure from noisy HUD pixel tracks, never from true lap or phase."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .marker import track


def bridge_short_gaps(xy, accepted, max_gap=2):
    """Causal two-frame projection after three consecutive reliable samples."""
    out, valid = xy.copy(), accepted.copy()
    for i in range(3,len(xy)):
        if accepted[i]:
            continue
        for gap in range(1,min(max_gap,i-2)+1):
            j=i-gap
            if not accepted[j-2:j+1].all() or accepted[j+1:i+1].any():
                continue
            d1,d2=xy[j]-xy[j-1],xy[j-1]-xy[j-2]
            if np.linalg.norm(d1-d2)<=1.5 and np.linalg.norm(d1)<=7:
                out[i]=xy[j]+gap*(d1+d2)/2
                valid[i]=True
            break
    return out,valid


def recall(xy, accepted, ticks):
    """Use pixel proximity + image-plane direction; abstain on missing detections."""
    events, bank = [], []
    for i in range(3,len(xy)):
        if not accepted[i] or not accepted[i-3]:
            continue
        delta = xy[i] - xy[i-3]
        movement = np.linalg.norm(delta)
        if not 1.5 <= movement <= 14:
            continue
        unit = delta / movement
        if bank:
            ids = np.asarray(bank)
            prior_delta = xy[ids]-xy[ids-3]
            similarity = prior_delta @ unit / np.linalg.norm(prior_delta,axis=1)
            distances = np.linalg.norm(xy[ids]-xy[i],axis=1)
            ok = (ticks[i]-ticks[ids]>=20*60)&(similarity>.85)&(distances<=3)
            if ok.any():
                shortlist = ids[ok]
                nearest = shortlist[np.argmin(distances[ok]+(1-similarity[ok])*2)]
                events.append((i,int(nearest)))
        if i%2==0:
            bank.append(i)
    return events


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("data","icon"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--raw",type=Path,help="optional native traces for scoring previous laps only")
    p.add_argument("--bridge",action="store_true",help="bridge up to 200 ms of marker loss")
    a=p.parse_args()
    icon=cv2.imread(str(a.icon),cv2.IMREAD_UNCHANGED)
    out=[]
    for f in sorted(a.data.glob("*9602*.npz")):
        with np.load(f) as z:
            frames,phase,tick=z["hud"],z["phase"],z["tick"]
            name=str(z["track"])
        xy,s=track(frames,icon)
        accepted=s>=.76
        if a.bridge:
            xy,accepted=bridge_short_gaps(xy,accepted)
        pairs=recall(xy,accepted,tick)
        if pairs:
            i,j=np.asarray(pairs).T
            error=np.abs((phase[i]-phase[j]+.5)%1-.5)*256
        else:
            error=np.empty(0)
        row = dict(track=name,n_frames=len(xy),recalls=len(error),coverage=len(error)/len(xy),
                   within_5=float((error<=5).mean()) if len(error) else None,
                   sector_mae=float(error.mean()) if len(error) else None)
        if a.raw and pairs:
            race = a.raw/f.stem
            slot = json.loads((race/"manifest.json").read_text())["slot"]
            laps = {}
            retained = set(map(int,tick))
            for path in sorted(race.glob("state_*.jsonl")):
                with path.open() as fp:
                    for line in fp:
                        record = json.loads(line)
                        t = record["tick"]
                        if t in retained:
                            laps[t] = next(k["finished_laps"] for k in record["state"]["karts"] if k["id"]==slot)
            past = np.array([laps[tick[u]]>laps[tick[v]] for u,v in pairs])
            row["previous_lap_recalls"] = int(past.sum())
            row["previous_lap_within_5"] = float((error[past]<=5).mean()) if past.any() else None
        out.append(row)
    print(json.dumps(out,indent=2))
