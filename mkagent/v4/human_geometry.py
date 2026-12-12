"""Label navigation in human demos; no controls are exported as targets."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from ..v3.geo_collect import labels
from ..v3.oracle2 import Path_
from ..v3 import track_geometry as tg


def export(root,out):
    out.mkdir(parents=True,exist_ok=True)
    for ready in sorted(root.glob("*/READY.json")):
        p=ready.parent
        m=json.loads((p/"meta.json").read_text())
        s=m["settings"]
        route=Path_(tg.load(s["track"]),"main",1.)
        ys=[]
        with h5py.File(p/"data.h5","r") as f:
            ids=f["rgb/frame_id"][:]
            offsets=f["privileged/state_offsets"][:]
            blob=f["privileged/state_bytes"][:].tobytes()
        for t in ids:
            state=json.loads(blob[offsets[t]:offsets[t+1]])
            k=next(x for x in state["karts"] if x["id"]==s["player_slot"])
            lat,head,wp,*_=labels(route,k)
            y=np.r_[lat,head,wp.ravel()]/[5,1,5,5,10,10,20,20]
            if k["node"] not in route.node_s or not k["is_on_road"]:
                y[:]=np.nan
            ys.append(y)
        np.savez_compressed(out/f'{s["seed"]}.npz',tick=ids,geometry=np.asarray(ys,dtype=np.float32))


def merge(cache, labels_dir, out):
    out.mkdir(parents=True,exist_ok=True)
    for p in sorted(cache.glob("*.npz")):
        with np.load(p) as f:
            d=dict(f)
        with np.load(labels_dir/f'{int(d["seed"])}.npz') as g:
            idx=np.searchsorted(g["tick"],d["tick"])
            if not np.array_equal(g["tick"][idx],d["tick"]):
                raise ValueError(f"Label alignment failed: {p}")
            d["geometry"]=g["geometry"][idx]
        np.savez(out/p.name,**d)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("export","merge"))
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--labels",type=Path)
    a=p.parse_args()
    if a.mode=="export":
        export(a.data,a.out)
    else:
        merge(a.data,a.labels,a.out)
