"""Coordinated curve specialist; the base policy is untouched outside its gate."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .drift_specialist import DriftSpecialist

HOLDOUT = {5000,1706428686,980912481}
HEADS = (0,1,2,4)


class ManeuverSpecialist(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(520,128)
        self.gru = nn.GRU(128,96,batch_first=True)
        self.control = nn.Linear(96,16)
        self.curve = nn.Linear(96,1)

    def forward(self,x,p,state=None):
        h,state=self.gru(F.silu(self.inp(torch.cat((x,p),-1))),state)
        return self.control(h).split((9,3,2,2),-1),self.curve(h).squeeze(-1),state


def data(root):
    for p in sorted(root.glob("*.npz")):
        with np.load(p) as z:
            yield int(z["seed"]),{k:z[k] for k in ("x","prev","act","tick")}


@torch.inference_mode()
def diagnose(a, dev):
    m=DriftSpecialist().to(dev).eval()
    m.load_state_dict(torch.load(a.drift,map_location="cpu",weights_only=True)["model"])
    out={}
    for seed,r in data(a.human):
        if seed not in HOLDOUT:
            continue
        x,p,y=[torch.as_tensor(r[k],device=dev).float() for k in ("x","prev","act")]
        d=y[:,4].bool()
        cuts=np.r_[0,np.flatnonzero(np.diff(r["tick"])!=2)+1,len(x)]
        for mode in ("recorded","feedback"):
            probabilities=[]; actual=[]; edges=[]
            for i,j in zip(cuts[:-1],cuts[1:]):
                h=None; last=False
                for t in range(i,j):
                    action=p[t].clone()
                    if mode=="feedback":
                        action[4]=last
                    q,h=m(x[t:t+1,None],action[None,None],h)
                    q=float(q.sigmoid().item()); last=q>=.5
                    if t>i:
                        probabilities.append(q); actual.append(last); edges.append((bool(d[t-1]),bool(d[t])))
            row={"threshold_on":sum(actual),"n":len(actual)}
            for name,edge in (("onset",(False,True)),("hold",(True,True)),("release",(True,False))):
                q=np.array([v for v,e in zip(probabilities,edges) if e==edge])
                if len(q):
                    row[name]=dict(n=len(q),median_drift_prob=float(np.median(q)),max_drift_prob=float(q.max()))
            out[f"{seed}:{mode}"]=row
    print(json.dumps(out,indent=2),flush=True)


def train(a,dev):
    torch.manual_seed(89)
    rng=np.random.default_rng(89)
    model=ManeuverSpecialist().to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
    cohorts=[]
    for root in (a.human,a.expert):
        rows=[]
        for seed,r in data(root):
            if seed in HOLDOUT: continue
            starts=np.flatnonzero(r["tick"][95:]-r["tick"][:-95]==190)
            if len(starts): rows.append((r,starts))
        cohorts.append(rows)
    for step in range(1,a.steps+1):
        seq=[]
        for pool in cohorts:
            for _ in range(8):
                r,starts=pool[rng.integers(len(pool))]
                j=rng.choice(starts)
                seq.append(tuple(r[k][j:j+96] for k in ("x","prev","act")))
        x,p,y=[torch.as_tensor(np.stack(v),device=dev) for v in zip(*seq)]
        x,p,y=x.float(),p.float(),y.long()
        # Mask prior drift on some steps: avoid a latch dependent on the expert button.
        p=p.clone()
        p[...,4]*=torch.rand_like(p[...,4])>.35
        with torch.no_grad():
            _,_,h=model(x[:,:32],p[:,:32])
        l,g,_=model(x[:,32:],p[:,32:],h)
        # Training gate proxy: sustained directional demand, not a ground-truth curve.
        steer=(y[...,0]-4).abs().float()
        curved=F.avg_pool1d(steer[:,None],9,stride=1,padding=4)[:,0,32:]>=1.5
        w=.2+.8*curved.float()
        obj=sum((F.cross_entropy(o.transpose(1,2),y[:,32:,k],reduction="none")*w).mean()
                for o,k in zip(l,HEADS))/len(HEADS)
        obj+=.3*F.binary_cross_entropy_with_logits(g,curved.float())
        opt.zero_grad();obj.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
        opt.step()
        if step%100==0: print(step,obj.item(),flush=True)
    tmp=a.out.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(),steps=a.steps,heads=HEADS),tmp)
    tmp.replace(a.out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("diagnose","train"))
    for k in ("human","expert","out","drift"):
        p.add_argument("--"+k,type=Path)
    p.add_argument("--steps",type=int,default=300)
    a=p.parse_args()
    (diagnose if a.mode=="diagnose" else train)(a,"cuda" if torch.cuda.is_available() else "cpu")
