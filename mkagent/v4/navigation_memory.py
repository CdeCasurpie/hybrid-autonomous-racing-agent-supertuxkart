"""Anticipate bends from a visually recognized segment of an earlier lap."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .marker import track
from .marker_memory import bridge_short_gaps, recall


def angle(u,v):
    return np.arctan2(u[0]*v[1]-u[1]*v[0],u@v)


def predict(xy, visible, ticks, horizon=10):
    """Causal, RGB-only. Earlier observations aren't indexed by native state."""
    matches = recall(xy,visible,ticks)
    for i,j in matches:
        if j+horizon>=i or not visible[j+horizon] or ticks[j+horizon]-ticks[j]!=horizon*6:
            continue
        prev = xy[j]-xy[j-3]
        following = xy[j+horizon]-xy[j]
        if np.linalg.norm(following)<2:
            continue
        now = xy[i]-xy[i-3]
        # Return a bend angle in the marker's instantaneous frame, not an action.
        yield i,j,float(angle(prev,following)),float(np.clip(angle(xy[i-2]-xy[i-3],now)*3,-np.pi,np.pi))


def run(a):
    icon = cv2.imread(str(a.icon),cv2.IMREAD_UNCHANGED)
    report=[]
    visual = fit_visual(a,icon) if a.visual else None
    for path in sorted(a.data.glob("*9602*.npz")):
        with np.load(path) as z:
            rgb,ticks,name = z["hud"],z["tick"],str(z["track"])
        xy,conf=track(rgb,icon)
        original=conf>=.76
        bridged,ok=bridge_short_gaps(xy,original)
        preds=list(predict(bridged,ok,ticks))
        rows=[]
        for i,j,pm,pc in preds:
            # The future marker is used only for scoring.
            if i+10>=len(xy) or not original[i] or not original[i+10] or ticks[i+10]-ticks[i]!=60:
                continue
            u,v=xy[i]-bridged[i-3],xy[i+10]-xy[i]
            if min(np.linalg.norm(u),np.linalg.norm(v))<1.5:
                continue
            rows.append((i,pm,pc,float(angle(u,v))))
        m=np.asarray(rows).reshape(-1,4)
        errors=abs((m[:,1:3]-m[:,3:]+np.pi)%(2*np.pi)-np.pi)
        report.append(dict(track=name, frames=len(xy),read_predictions=len(preds),scored=len(rows),
                           coverage=len(preds)/len(xy),
                           memory_mae_deg=float(np.degrees(errors[:,0].mean())) if len(rows) else None,
                           extrapolation_mae_deg=float(np.degrees(errors[:,1].mean())) if len(rows) else None,
                           straight_mae_deg=float(np.degrees(abs(m[:,3]).mean())) if len(rows) else None))
        if visual and len(rows):
            pv=visual(rgb,m[:,0].astype(int))
            err=abs((pv-m[:,3]+np.pi)%(2*np.pi)-np.pi)
            emo=errors[:,0]
            report[-1].update(visual_mae_deg=float(np.degrees(err.mean())),
                              paired_memory_win_rate=float((emo<err).mean()))
    print(json.dumps(report,indent=2),flush=True)


def fit_visual(a, icon):
    """Small HUD-only predictor; sees the last 0.3 s, not previous laps."""
    import torch
    from torch import nn
    torch.manual_seed(72)
    device="cuda" if torch.cuda.is_available() else "cpu"
    net=nn.Sequential(nn.Conv2d(9,24,5,stride=2,padding=2),nn.SiLU(),
                      nn.Conv2d(24,40,3,stride=2,padding=1),nn.SiLU(),
                      nn.Conv2d(40,64,3,stride=2,padding=1),nn.SiLU(),
                      nn.AdaptiveAvgPool2d((3,4)),nn.Flatten(),nn.Linear(768,2)).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=1e-3)
    def inputs(rgb, ids):
        x=np.stack([np.concatenate([cv2.resize(rgb[i-k],(96,72)) for k in (0,1,3)],axis=-1) for i in ids])
        return torch.as_tensor(x,device=device).permute(0,3,1,2).float()/255.
    data=[]
    for path in sorted(a.data.glob("*9601*.npz")):
        with np.load(path) as z:
            rgb,t=z["hud"],z["tick"]
        xy,conf=track(rgb,icon)
        b=[]
        for i in range(3,len(rgb)-10):
            if np.min(conf[[i-3,i,i+10]])<.76 or t[i+10]-t[i-3]!=78:
                continue
            u,v=xy[i]-xy[i-3],xy[i+10]-xy[i]
            if min(np.linalg.norm(u),np.linalg.norm(v))<1.5:
                continue
            b.append((i,angle(u,v)))
        if b:
            labels=np.asarray(b)
            y=labels[:,1]
            data.append((inputs(rgb,labels[:,0].astype(int)),torch.as_tensor(np.c_[np.sin(y),np.cos(y)],
                                                                          device=device,dtype=torch.float32)))
    if not data:
        raise ValueError("No valid HUD training arcs")
    x,y=[torch.cat(c) for c in zip(*data)]
    for _ in range(a.steps):
        idx=torch.randint(len(x),(32,),device=device)
        loss=(net(x[idx])-y[idx]).square().mean()
        opt.zero_grad();loss.backward();opt.step()
    net.eval()
    if a.save:
        torch.save(dict(model=net.state_dict(),train_seed=9601,frames=len(x)),a.save)
    @torch.inference_mode()
    def predict_rgb(rgb,ids):
        p=net(inputs(rgb,ids)).cpu().numpy()
        return np.arctan2(p[:,0],p[:,1])
    return predict_rgb


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("data","icon"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--visual",action="store_true")
    p.add_argument("--steps",type=int,default=350)
    p.add_argument("--save",type=Path)
    run(p.parse_args())
