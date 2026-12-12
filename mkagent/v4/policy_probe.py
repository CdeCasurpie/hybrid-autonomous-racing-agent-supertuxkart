"""Compare action distributions on an identical recorded RGB/history corpus."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..features import ACTION_NVEC
from .model import StudentV4

HEADS = ("steer","accel","brake","nitro","drift","fire","rescue","look_back")


@torch.inference_mode()
def audit(model, paths, dev):
    sums=torch.zeros(3,8,device=dev)
    count=0
    for p in paths:
        with np.load(p) as z:
            t=z["tick"]
            windows=np.arange(0,len(t)-95,96)
            windows=windows[t[windows+95]-t[windows]==190]
            ids=windows[:,None]+np.arange(96)
            if not len(ids): continue
            x,s,b,prev=(torch.as_tensor(z[k][ids],device=dev,dtype=torch.float32)
                        for k in ("x","spatial","base","prev"))
        state=model.initial(len(ids),dev)
        for i in range(96):
            l,_,state=model.step((x[:,i],s[:,i],b[:,i]),prev[:,i],None,state)
            if i<32: continue
            for j,(head,base) in enumerate(zip(l,b[:,i].split(tuple(ACTION_NVEC),-1))):
                lp,q=head.log_softmax(-1),base.log_softmax(-1)
                prob=lp.exp()
                delta=head-base
                sums[0,j]+=(-prob*lp).sum()
                sums[1,j]+=(prob*(lp-q)).sum()
                sums[2,j]+=(delta-delta.mean(-1,keepdim=True)).square().mean(-1).sum()
            count+=len(ids)
    if not count: raise ValueError("No fixed observation windows")
    en,kl,rms=(sums/count).cpu().numpy()
    return dict(n=count,heads={k:dict(entropy_nats=float(en[i]),kl_to_2170_nats=float(kl[i]),
                                    residual_centered_rms=float(np.sqrt(rms[i]))) for i,k in enumerate(HEADS)})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--checkpoints",type=Path,nargs="+",required=True)
    p.add_argument("--seed",type=int,default=7201)
    a=p.parse_args()
    dev="cuda" if torch.cuda.is_available() else "cpu"
    paths=[p for p in sorted(a.cache.glob(f"geo_v1_*s{a.seed}_*.npz"))]
    model=StudentV4().to(dev).eval()
    results={}
    for path in a.checkpoints:
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"])
        results[path.stem]=audit(model,paths,dev)
    print(json.dumps(results,indent=2))
