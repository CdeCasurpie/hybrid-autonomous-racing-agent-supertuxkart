"""Extract full-resolution HUD/labels or train a visual sector pilot.

Phase is normalized native track distance, not a model input. The evaluation
split is by race seed; no track ID is passed to the model.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BOX = (0, 249, 149, 360)


def export(root, out):
    x0,y0,x1,y1 = BOX
    out.mkdir(parents=True, exist_ok=True)
    for race in sorted(root.iterdir()):
        m = race / "manifest.json"
        if not m.is_file():
            continue
        meta = json.loads(m.read_text())
        dest = out / (race.name + ".npz")
        if dest.exists():
            continue
        rgb,tick,course,overall,laps = [],[],[],[],[]
        for chunk in sorted(race.glob("chunk_*.npz")):
            with np.load(chunk) as z:
                t = z["rgb_tick"]
                im = z["rgb"][:,y0:y1,x0:x1].copy()
            suffix = chunk.stem.split("_")[-1]
            rows = {r["tick"]:r["state"] for r in map(json.loads,(race/f"state_{suffix}.jsonl").open())}
            for i,j in enumerate(t):
                world = rows[int(j)]
                if world["phase"] not in ("GO_PHASE","MUSIC_PHASE","RACE_PHASE") or j % 6:
                    continue
                k = next(x for x in world["karts"] if x["id"]==meta["slot"])
                rgb.append(im[i]); tick.append(j); course.append(k["distance_down_track"])
                overall.append(k["overall_distance"]); laps.append(k["finished_laps"])
        if not tick:
            continue
        lengths = [(overall[i]-course[i])/laps[i] for i in range(len(tick)) if laps[i] > 0]
        if not lengths:
            continue
        length = float(np.median(lengths))
        if not np.isfinite(length) or length < 100:
            raise ValueError(f"No reliable lap length: {race}")
        phase = np.asarray(course)/length % 1
        np.savez_compressed(dest,hud=np.asarray(rgb),phase=phase,tick=tick,seed=meta["seed"],
                            track=meta["track"], length=length)
        print(race.name,len(tick),length,flush=True)


def train(data,out,val_seed,steps):
    from .model import StudentV4
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(71)
    model = StudentV4()
    head = nn.Sequential(model.hud,nn.Linear(128,2)).to(device)
    opt = torch.optim.AdamW(head.parameters(),lr=1e-4)
    train_rows,val = [],[]
    for p in sorted(data.glob("*.npz")):
        with np.load(p) as z:
            row = (str(z["track"]),z["hud"],z["phase"])
            (val if int(z["seed"])==val_seed else train_rows).append(row)
    if not train_rows or not val:
        raise ValueError("Need complete separate train and validation races")
    rng = np.random.default_rng(71)
    def forward(x):
        return head(torch.as_tensor(x,device=device).permute(0,3,1,2).float()/255)
    for i in range(steps):
        _,x,p = train_rows[rng.integers(len(train_rows))]
        ix = rng.integers(len(x),size=64)
        t = 2*np.pi*p[ix]
        y = torch.as_tensor(np.stack([np.sin(t),np.cos(t)],-1),device=device,dtype=torch.float32)
        loss = F.mse_loss(forward(x[ix]),y)
        opt.zero_grad(); loss.backward(); opt.step()
    out.mkdir(parents=True,exist_ok=True)
    report = {}
    head.eval()
    with torch.no_grad():
        for track,x,p in val:
            o = torch.cat([forward(y) for y in np.array_split(x,1+len(x)//64)]).cpu().numpy()
            delta = (np.arctan2(o[:,0],o[:,1])/(2*np.pi)-p+.5)%1-.5
            report[track] = dict(n=len(x),sector_mae=float(abs(delta).mean()*256),
                                within_5=float(np.mean(abs(delta)<=5/256)))
    (out/"results.json").write_text(json.dumps(report,indent=2))
    torch.save(dict(model=head.state_dict(),box=BOX,val_seed=val_seed),out/"hud_pilot.pt")
    print(json.dumps(report),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=["export","train"])
    p.add_argument("--data",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--val-seed",type=int,default=9602)
    p.add_argument("--steps",type=int,default=800)
    a = p.parse_args()
    if a.mode=="export":
        export(a.data,a.out)
    else:
        train(a.data,a.out,a.val_seed,a.steps)
