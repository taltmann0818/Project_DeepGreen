"""Refit the final TFT residual block and quantile projections on cached encoder states."""
import json
from pathlib import Path
import time
import numpy as np
import torch

from .wide_data import OUT, PARAM, core_symbols, digest, log
from .wide_control import checked, trial, location, entries
from .tft_train import update, validate
from .tft_model import pinball, TFT

SCALE=0.020806814738474084
SEED=17
FIELDS=("day","ticker","issuer","y","residual","beta","close","scale")


def panel(hidden=True):
    events=entries()
    if not any(e["phase"]=="features" and e.get("status")=="complete" for e in events):
        raise ValueError("Incomplete panel")
    source=json.loads((OUT/"inputs.json").read_bytes())
    for path,sha in source["hashes"].items():
        checked(Path(path),sha)
    cache={e["shard"]:e for e in events if "shard" in e}
    assert len(cache)==(source["mapped_candidates"]+95)//96
    pieces=[]
    for i,row in sorted(cache.items()):
        if not row["sha256"]:
            continue
        p=OUT/"cache"/f"{i:03d}.npz"
        checked(p,row["sha256"])
        with np.load(p) as a:
            pieces.append({k:a[k] for k in FIELDS})
    d={key:np.concatenate([z[key] for z in pieces]) for key in FIELDS}
    del pieces
    ix=np.lexsort((d["issuer"],d["day"]))
    d={k:v[ix] for k,v in d.items()}
    assert not ((d["day"][1:]==d["day"][:-1])&(d["issuer"][1:]==d["issuer"][:-1])).any()
    assert np.array_equal(np.isfinite(d["residual"]),np.isfinite(d["y"]).all(1))
    d["core"]=np.isin(d["ticker"],core_symbols())
    role={}
    for key,b in source["blocks"].items():
        mask=(d["day"]>=b["first"])&(d["day"]<=b["last"])
        assert (d["day"][mask]+3 < b["stop"]).all()
        role[key]=mask
    assert (np.stack(list(role.values())).sum(0)==1).all()
    role["fit"] |= role.pop("early")
    d["test_order"]=np.argsort(np.argsort(ix[role["test"]]))
    if hidden:
        # One contiguous cross-section per optimizer step, no all-panel torch copy.
        h=np.empty((len(ix),3,64),dtype=np.float32)
        inverse=np.argsort(ix)
        start=0
        for i,row in sorted(cache.items()):
            if not row["sha256"]:
                continue
            with np.load(OUT/"cache"/f"{i:03d}.npz") as a:
                part=a["h"]
            h[inverse[start:start+len(part)]]=part
            start+=len(part)
        assert start==len(ix)
        d["h"]=torch.from_numpy(h)
    return d,role


def coverage(d,masks):
    rows={}
    import pandas as pd
    for name,mask in masks.items():
        valid=mask&np.isfinite(d["residual"])
        counts=pd.DataFrame(dict(ticker=d["ticker"][mask],usable=valid[mask])).groupby("ticker").usable.agg(["size","sum"])
        counts.to_csv(OUT/(name+"-coverage.csv"))
        rows[name]=dict(origins=int(mask.sum()),matched=int(valid.sum()),tickers=len(counts),
                        matched_tickers=int((counts["sum"]>0).sum()),issuers=len(set(d["issuer"][valid])),
                        days=len(set(d["day"][valid])),core=int((d["core"]&valid).sum()),
                        core_tickers=int(counts.loc[counts["sum"]>0].index.isin(core_symbols()).sum()))
    print(rows,flush=True)
    (OUT/"coverage.json").write_text(json.dumps(rows,indent=2))


def network(path=PARAM):
    model=TFT(False).eval()
    model.load_state_dict(torch.load(path,weights_only=True))
    return model.requires_grad_(False)


def split_days(d,mask):
    j=np.flatnonzero(mask&np.isfinite(d["residual"]))
    days=np.split(j,1+np.flatnonzero(np.diff(d["day"][j])))
    if not len(j) or min(map(len,days))<10:
        raise ValueError("Inadequate training group")
    return days


def epoch_log(folder,row):
    with (folder/"epochs.jsonl").open("a") as out:
        print(json.dumps(row,allow_nan=False),file=out)
    print(folder.name,row["epoch"],"validation bp",round(1e4*row["pinball"],4),
          "seconds",round(row["elapsed"],1),flush=True)


def fit(d,masks,arm):
    with trial(arm,__file__,[PARAM]) as (folder,info):
        torch.manual_seed(SEED)
        model=network()
        for layer in (model.final,model.median,model.widths):
            layer.requires_grad_(True)
        opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0003)
        train=masks["fit"].copy()
        if arm=="Core":
            train &= d["core"]
        dates=split_days(d,train)
        val=np.flatnonzero(masks["val"]&np.isfinite(d["residual"]))
        y=torch.as_tensor(d["y"],dtype=torch.float32)
        assert d["day"][dates[-1][-1]]+3<d["day"][val[0]]
        best=float("inf")
        info.update(rows=sum(map(len,dates)),train_days=len(dates),validation_rows=len(val),
                    scale=SCALE,trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
        for epoch in range(1,31):
            started=time.monotonic()
            model.train()
            losses=[]
            for k in np.random.default_rng(SEED+epoch*1000).permutation(len(dates)):
                j=dates[k]
                q=model.decode(d["h"][j])
                loss=pinball(q,y[j]/SCALE).mean()
                update(model,opt,loss)
                losses.append(loss.item()*SCALE)
            model.eval()
            with torch.no_grad():
                q=torch.cat([model.decode(d["h"][val[i:i+4096]]) for i in range(0,len(val),4096)])*SCALE
                metrics=validate(q,y[val])
            if metrics["pinball"]<best:
                best=metrics["pinball"]
                info["epoch"]=epoch
                torch.save(model.state_dict(),folder/"best.pt")
            row=dict(epoch=epoch,train_pinball=float(np.mean(losses)),elapsed=time.monotonic()-started,
                     updates=len(dates),**metrics)
            info["curves"].append(row)
            epoch_log(folder,row)
            if epoch-info["epoch"]>=5:
                break


def main():
    from .wide_rust import wait_for_cache
    wait_for_cache()
    torch.set_num_threads(1)
    d,roles=panel()
    coverage(d,roles)
    for arm in ("Core","Wide"):
        fit(d,roles,arm)


if __name__=="__main__":
    main()
