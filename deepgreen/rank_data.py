"""Verified development-only date batches for the unfrozen Tempus ranker."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import json

import numpy as np
import pandas as pd

from . import wide_data as data
from .build import digest
from .wide_fit import panel, split_days
from .wide_control import checked
from .tft_data import tensors, ROOT

OUT = Path("reports/tempus-rank-e2e")
CACHE = OUT/"cache"
OLD = data.OUT
START = OLD/"Rank/best.pt"
DESIGN = Path("Research/tempus_rank_e2e.md")
PARENT = "7abf8532c31da99b21ca6c39f52bf1b1d0371e8961c3fd25b0b782ec0f46f76b"
SEEDS = (17,29,43)
ARMS = ("V3","T217","Rank",*(f"E{s}" for s in SEEDS))


def ledger(**event):
    with (OUT/"ledger.jsonl").open("a") as f:
        print(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(), fold=data.FOLD,
            locked_access=False, paid_launch_cents=0, **event),allow_nan=False), file=f)


def parent(path):
    checked(OLD/"evaluation.json",PARENT)
    checked(path,json.loads((OLD/"evaluation.json").read_bytes())[str(path)])
    return path


def make_batch(task):
    day, symbols, close, scale, y, r = task
    assert any(lo+127<=day and day+3<hi for lo,hi in data.RANGES)
    bars = np.load(CACHE/"bars.npy",mmap_mode="r")
    raw = bars[symbols,day-127:day+1]
    np.testing.assert_array_equal(raw[:,-1,3],close)
    assert np.isfinite(raw).all() and (raw[:,:,4]>0).all()
    dow = np.load(CACHE/"dow.npy")[day-29:day+4]
    x,s = tensors(raw,np.tile(dow,(len(close),1)))
    np.testing.assert_array_equal(s,scale)
    assert np.isfinite(x).all()
    path = CACHE/f"{day}.npz"
    np.savez(path,x=x,y=y.astype("f"),r=r.astype("f"))
    return day,digest(path)


def prepare():
    CACHE.mkdir(parents=True,exist_ok=True)
    parent(START)
    parent(OLD/"inputs.json")
    _,blocks,checks=data.verify()
    assert blocks==json.loads((OLD/"inputs.json").read_bytes())["blocks"]
    ledger(phase="preflight",design=digest(DESIGN),parent=PARENT,worker=digest(Path(__file__)),
           seed_list=SEEDS,trial_count=0,remaining=8,source=checks)
    d,m=panel(False)
    tasks=[]
    names,codes=np.unique(d["ticker"],return_inverse=True)
    info=dict(design=digest(DESIGN),parent=PARENT,initial=digest(START),batches={})
    for key,mask in [("train",m["fit"]|m["policy"]),("val",m["val"])]:
        days=split_days(d,mask)
        j=np.concatenate(days)
        info[key]=dict(days=[int(d["day"][i[0]]) for i in days],rows=len(j),
            tickers=len(set(codes[j])),issuers=len(set(d["issuer"][j])))
        print(key,len(days),len(j),info[key]["tickers"],flush=True)
        for i in days:
            tasks.append((int(d["day"][i[0]]),codes[i],d["close"][i],d["scale"][i],d["y"][i],d["residual"][i]))
    assert (info["train"]["rows"],info["val"]["rows"])==(3566357,416518)
    del d,m
    dates=pd.read_csv(ROOT/"snapshot/sessions.csv",nrows=2012)
    np.save(CACHE/"dow.npy",pd.to_datetime(dates.session).dt.day_of_week.to_numpy())
    bars=np.lib.format.open_memmap(CACHE/"bars.npy",mode="w+",shape=(len(names),2012,5),dtype=np.float64)
    bars[:]=np.nan
    for lo,hi in data.RANGES:
        for a in np.array_split(names,8):
            df=data.read_bars(a.tolist(),lo,hi)
            cols=["open","high","low","close","volume"]
            bars[np.searchsorted(names,df.symbol.values),df.session_index.values]=df[cols].to_numpy()
        print("bars",lo,hi,flush=True)
    bars.flush()
    del bars
    with ProcessPoolExecutor(max_workers=3) as pool:
        for n,(t,h) in enumerate(pool.map(make_batch,tasks)):
            info["batches"][t]=h
            if n%100==0:
                print("batches",n+1,t,flush=True)
    path=OUT/"inputs.json"
    path.write_text(json.dumps(info,indent=2))
    ledger(phase="features",status="complete",inputs=digest(path))


if __name__=="__main__":
    prepare()
