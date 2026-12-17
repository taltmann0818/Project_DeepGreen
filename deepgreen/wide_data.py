"""All-symbol development panel. Read two intervals, never bridge the sealed year."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from .build import digest
from .splits import load, schedules, series
from .tft_data import CORE_OUT, ROOT, MODEL, CONFIG, tensors, core_symbols, NAMES
from .tft_model import TFT
from .tft_core import BINARY

OUT = Path("reports/tempus-wide-rl")
DESIGN = Path("Research/tempus_wide_rl.md")
BASE = CORE_OUT/"T2-17/tft_3"
ARMS = ("V3","V3close","T217","Core","Wide","Extra","Rank","GRPO","RLOO","REPS")
RANGES = ((0,1006),(1269,2012))
FOLD = "rl_dev_3"
PARAM = BASE/"best.pt"


def log(**kw):
    with (OUT/"ledger.jsonl").open("a") as f:
        print(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(), fold=FOLD,
                              launch_cost_cents=0, locked_access=False, **kw), allow_nan=False),file=f)


def verify():
    panel, plan = load(ROOT, reconstructed=True)
    days = pd.read_csv(ROOT/"snapshot/sessions.csv").session.tolist()
    if plan != schedules(days) or plan["locked"]["first"] != 2628:
        raise ValueError("Unexpected schedule")
    files = json.loads((CORE_OUT/"data.json").read_bytes())["files"]
    files.update(json.loads((CORE_OUT.parent/"offline-checks-053df3cc.json").read_bytes())["hashes"])
    files[str(PARAM)] = "17c5f235f4b78f2f10e398b9e6ed247b561634805d9910329d64e697a87631c4"
    files[str(BASE/"candidate.onnx")] = "a88415c0ad9ac91dd01a17c43dd13be118df87876292c231f05ee7dd23ab6e77"
    files[str(DESIGN)] = "a52c7917d11b1675bb4d7f003ab6e1e42c837dc5d8044520df3003fba5b8f927"
    checks = {}
    for p in [ROOT/"snapshot/ohlcv.parquet",ROOT/"snapshot/sessions.csv",ROOT/"panel/reference.json",
              ROOT/"panel/splits.json",Path("deepgreen/tft_data.py"),Path("deepgreen/core.txt"),MODEL,CONFIG,
              PARAM,BASE/"candidate.onnx",BINARY,BINARY.parent/"libonnxruntime.dylib",DESIGN]:
        checks[str(p)] = digest(p)
        if checks[str(p)] != files[str(p)]:
            raise ValueError(f"Unpinned file {p}")
    if json.loads(CONFIG.read_bytes())["x_reals"]["value"] != NAMES:
        raise ValueError("Feature order")
    if json.loads((BASE/"metrics.json").read_text())["scale"] != 0.020806814738474084:
        raise ValueError("Reference target scale")
    blocks = {k:plan["folds"][a]["blocks"][b] for k,a,b in [
        ("fit","rl_dev_2","train"),("policy","rl_dev_2","validation"),
        ("val",FOLD,"validation"),("test",FOLD,"test")]}
    blocks["early"] = dict(first=0,last=1000,stop=1006)
    if [(b["first"],b["last"],b["stop"]) for b in blocks.values()] != [
        (1269,1628,1634),(1644,1754,1760),(1770,1880,1886),(1896,2006,2012),(0,1000,1006)]:
        raise ValueError("Development intervals changed")
    return panel, blocks, checks


def init():
    global panel, closes, dow, spy, model, blocks, parquet
    torch.set_num_threads(1)
    from .point_in_time import Panel
    panel = Panel(json.loads((ROOT/"panel/reference.json").read_bytes()),reconstructed=True)
    blocks = json.loads((OUT/"inputs.json").read_bytes())["blocks"]
    sessions = pd.read_csv(ROOT/"snapshot/sessions.csv",nrows=2012)
    closes = sessions.close_at.to_numpy()
    dow = pd.to_datetime(sessions.session).dt.day_of_week.to_numpy()
    parquet = pq.ParquetFile(ROOT/"snapshot/ohlcv.parquet")
    spy = np.full(2012,np.nan)
    for lo,hi in RANGES:
        a=pq.read_table(ROOT/"snapshot/ohlcv.parquet",columns=["close","session_index","volume"],
                        filters=[("symbol","=","SPY"),("session_index",">=",lo),("session_index","<",hi)]).to_pandas()
        assert np.array_equal(a.session_index,np.arange(lo,hi)) and (a.volume>0).all()
        spy[lo:hi] = np.log(a.close)
    model = TFT(False).eval()
    model.load_state_dict(torch.load(PARAM,weights_only=True))


def read_bars(names, lo, hi):
    if not any(start<=lo<hi<=end for start,end in RANGES):
        raise ValueError("Sealed interval")
    return pq.read_table(ROOT/"snapshot/ohlcv.parquet",
        filters=[("symbol","in",names),("session_index",">=",lo),("session_index","<",hi)],
        columns=["symbol","session_index","open","high","low","close","volume","received_at"],
        use_threads=False).to_pandas()


@torch.no_grad()
def encode(x):
    return torch.cat([model.encode(t)[0] for t in torch.from_numpy(x).split(512)]).numpy()


def shard(task):
    number,names = task
    start=time.monotonic()
    dst=OUT/"cache"/f"{number:03d}.npz"
    if dst.exists():
        return number,0,0,digest(dst)
    sections=[]
    for lo,hi in RANGES:
        df=read_bars(names,lo,hi)
        rows=[]
        for sym,bars in df.groupby("symbol"):
            for z in series(bars,panel,sym,closes,128,3,lo,hi-6,"validation",int(closes[hi-1])+61,{},()):
                day = int(closes.searchsorted(z.at-60))
                block=next((k for k,b in blocks.items() if b["first"]<=day<=b["last"]),None)
                if block is None:
                    continue
                if z.label_known and z.label_known!=closes[day+3]+60:
                    raise ValueError("Delayed or mismatched label")
                rows.append((day,z))
        if not rows:
            continue
        day=np.array([t for t,_ in rows],np.int32)
        y=np.array([a.log_returns if a.label_known else [np.nan]*3 for _,a in rows])
        xlist=[]
        for i in range(0,len(rows),1024):
            bars=np.stack([a.bars for _,a in rows[i:i+1024]])
            t=day[i:i+1024]
            x,scale=tensors(bars,dow[t[:,None]+np.arange(-29,4)])
            h=encode(x)
            market=np.diff(spy)[t[:,None]+np.arange(-60,0)]
            market-=market.mean(1,keepdims=True)
            beta=(np.diff(np.log(bars[:,-61:,3]),axis=1)*market).sum(1)/(market**2).sum(1)
            xlist.append((h,beta,scale,bars[:,-1,3],x[t>=1896]))
        h,beta,scale,last,test_x=map(np.concatenate,zip(*xlist))
        if not np.isfinite(h).all() or not np.isfinite(beta).all():
            raise ValueError("Invalid context")
        sections.append(dict(day=day,issuer=np.array([a.issuer for _,a in rows]),
            ticker=np.array([a.ticker for _,a in rows]),y=y,h=h,beta=beta,
            residual=y[:,2]-beta*(spy[day+3]-spy[day]),scale=scale,close=last,test_x=test_x))
    if not sections:
        return number,0,0,None
    tmp=dst.with_suffix(".partial")
    with tmp.open("wb") as out:
        np.savez(out,**{k:np.concatenate([s[k] for s in sections]) for k in sections[0]})
    tmp.rename(dst)
    return number,sum(len(s["day"]) for s in sections),round(time.monotonic()-start,2),digest(dst)


def build():
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"cache").mkdir(exist_ok=True)
    panel,blocks,checks=verify()
    cov=pd.read_csv(ROOT/"snapshot/coverage.csv",keep_default_na=False)
    names=sorted(set(cov.loc[cov.rows>0,"symbol"])&set(panel.maps)-{"SPY"})
    checks.update({str(p):digest(p) for p in [Path(__file__).relative_to(Path.cwd()),Path("deepgreen/tft_model.py"),
                   Path("deepgreen/splits.py"),Path("deepgreen/point_in_time.py"),BASE/"metrics.json"]})
    summary=dict(blocks=blocks,hashes=checks,requested=len(cov),with_bars=int((cov.rows>0).sum()),
                 mapped_candidates=len(names),ranges=RANGES)
    src=OUT/"inputs.json"
    if src.exists() and json.loads(src.read_bytes())!=json.loads(json.dumps(summary)):
        raise ValueError("Input manifest changed")
    src.write_text(json.dumps(summary,indent=2))
    print("verified",len(names),"mapped candidates",flush=True)
    tasks=list(enumerate([names[i:i+96] for i in range(0,len(names),96)]))
    log(phase="features",status="started",hashes=checks,trial_count=0,remaining=12)
    with ProcessPoolExecutor(4,initializer=init) as pool:
        for result in pool.map(shard,tasks):
            print(*result[:3],flush=True)
            log(phase="features",shard=result[0],rows=result[1],seconds=result[2],sha256=result[3])
    log(phase="features",status="complete",trial_count=0,remaining=12)


if __name__=="__main__":
    try:
        build()
    except BaseException as ex:
        log(phase="features",status="failed",failure=repr(ex),trial_count=0,remaining=12)
        raise
