"""Train only a temporal drift head; execute with the frozen champion."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class DriftSpecialist(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(520,96), nn.LayerNorm(96), nn.SiLU())
        self.gru = nn.GRU(96,64,batch_first=True)
        self.head = nn.Linear(64,1)

    def forward(self,x,prev,h=None):
        y,h = self.gru(self.encoder(torch.cat((x,prev),-1)),h)
        return self.head(y).squeeze(-1),h


def train(a):
    torch.manual_seed(73)
    rng = np.random.default_rng(73)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = DriftSpecialist().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    groups = [[],[]]
    for cohort,d in enumerate((a.human,a.expert)):
        for p in sorted(d.glob("*.npz")):
            with np.load(p) as z:
                if int(z["seed"]) in a.holdout:
                    continue
                t = z["tick"]
                starts = np.flatnonzero(t[95:]-t[:-95]==190)
                if len(starts):
                    groups[cohort].append((z["x"],z["prev"],z["act"][:,4],starts))
    if not all(groups):
        raise ValueError("Need both human and d3 race cohorts")
    for i in range(1,a.steps+1):
        rows = []
        for g in groups:
            for _ in range(8):
                x,p,y,starts = g[rng.integers(len(g))]
                j = rng.choice(starts)
                rows.append((x[j:j+96],p[j:j+96],y[j:j+96]))
        x,p,y = [torch.as_tensor(np.stack(v),device=dev).float() for v in zip(*rows)]
        with torch.no_grad():
            _,h = model(x[:,:32],p[:,:32])
        logit,_ = model(x[:,32:],p[:,32:],h)
        target = y[:,32:]
        loss = F.binary_cross_entropy_with_logits(logit,target)
        # Match changes as well as occupancy. Do not make flicker a goal.
        delta = logit.sigmoid().diff(dim=1)
        loss += .5*F.l1_loss(delta,target.diff(dim=1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if i%100==0:
            print(i,float(loss),flush=True)
    tmp = a.out.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(), holdout=a.holdout, steps=a.steps),tmp)
    tmp.replace(a.out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("human","expert","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--holdout",type=int,nargs="+",default=[5000,1706428686,980912481])
    p.add_argument("--steps",type=int,default=300)
    train(p.parse_args())
