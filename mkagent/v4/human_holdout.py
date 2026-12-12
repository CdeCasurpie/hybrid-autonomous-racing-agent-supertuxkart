"""Teacher-forced, race-held-out control metrics; not a substitute for closed loop."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .model import StudentV4


@torch.inference_mode()
def score(model, path, device):
    with np.load(path) as z:
        buf = {k:torch.as_tensor(z[k], device=device).float() for k in
               ("x","spatial","base","prev","act","phase")}
        ticks = z["tick"]
        track, seed = str(z["track"]), int(z["seed"])
    cuts = np.r_[0,np.flatnonzero(np.diff(ticks)!=2)+1,len(ticks)]
    ys, probs, predicted_phase, actual_phase = [],[],[],[]
    evaluated_sizes = []
    for i,j in zip(cuts[:-1], cuts[1:]):
        state = model.initial(1,device)
        if j-i>32:
            evaluated_sizes.append(j-i-32)
        for k in range(i,j):
            logits, heads, state = model.step(tuple(buf[q][k:k+1] for q in ("x","spatial","base")),
                                              buf["prev"][k:k+1],None,state)
            if k-i>=32:
                ys.append(buf["act"][k,4])
                probs.append(logits[4].softmax(-1)[0,1])
                predicted_phase.append(heads["maneuver"][0].argmax())
                actual_phase.append(buf["phase"][k])
    y,p,ph,gold = [torch.stack(v).cpu().numpy() for v in (ys,probs,predicted_phase,actual_phase)]
    phases = {}
    for k in range(4):
        mask = gold==k
        phases[k] = dict(n=int(mask.sum()), accuracy=float((ph[mask]==k).mean()) if mask.any() else None,
                         predicted_drift_prob=float(p[mask].mean()) if mask.any() else None)
    actual, policy = y.astype(bool), p >= .5
    true_runs, pred_runs, events = [], [], {"onset": [0,0,0], "release": [0,0,0]}
    pos = 0
    for size in evaluated_sizes:
        a, b = actual[pos:pos+size], policy[pos:pos+size]
        pos += size
        for v, dst in ((a,true_runs),(b,pred_runs)):
            edges = np.flatnonzero(np.diff(np.r_[False,v,False]))
            dst.extend((edges[1::2]-edges[::2]).tolist())
        for label, sign in (("onset",1),("release",-1)):
            x = np.flatnonzero(np.diff(a.astype(int))==sign)
            z = np.flatnonzero(np.diff(b.astype(int))==sign)
            nearest = list(z)
            matched = 0
            for t in x:
                candidates = [(abs(s-t),i) for i,s in enumerate(nearest) if abs(s-t)<=3]
                if candidates:
                    _,i = min(candidates)
                    nearest.pop(i)
                    matched += 1
            events[label] = [v+w for v,w in zip(events[label],(matched,len(x),len(z)))]
    edges = {k:dict(matches=m,true=n,predicted=q,f1=2*m/(n+q) if n+q else None)
             for k,(m,n,q) in events.items()}
    return dict(track=track,seed=seed,n=len(y), actual_drift=float(y.mean()), predicted_drift=float(p.mean()),
                brier=float(((p-y)**2).mean()), phases=phases, edges_within_100ms=edges,
                median_hold_true_s=float(np.median(true_runs)/30) if true_runs else None,
                median_hold_argmax_s=float(np.median(pred_runs)/30) if pred_runs else None)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--checkpoints",type=Path,nargs="+",required=True)
    p.add_argument("--seeds",type=int,nargs="+",required=True)
    a=p.parse_args()
    dev="cuda" if torch.cuda.is_available() else "cpu"
    selected=[]
    for f in sorted(a.cache.glob("*.npz")):
        with np.load(f) as z:
            if int(z["seed"]) in a.seeds:
                selected.append(f)
    if len(selected)!=len(set(a.seeds)):
        raise ValueError(f"Expected one complete race per held-out seed, got {len(selected)}")
    results={}
    for checkpoint in a.checkpoints:
        model=StudentV4().to(dev).eval()
        model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True)["model"])
        results[str(checkpoint)]=[score(model,f,dev) for f in selected]
    print(json.dumps(results,indent=2))
