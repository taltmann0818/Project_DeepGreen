"""Read-only 2026 exploratory release. Never modify the source split or panel."""
from datetime import datetime,timezone
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .build import calendar,digest
from .rank_data import OUT as PRIOR
from .wide_data import ROOT,BASE,BINARY,MODEL,CONFIG
from .wide_control import checked
from .splits import load,series
from .tft_data import tensors,NAMES
from .point_in_time import midnight

OUT=Path("reports/tempus-h3-2026")
DESIGN=Path("Research/tempus_h3_2026.md")
ARMS=("V3","T217","E17","E29","E43")
GRAPHS=dict(V3=MODEL,T217=BASE/"candidate.onnx",**{a:PRIOR/a/"candidate.onnx" for a in ARMS[2:]})
FIRST,LO=2514,2387
RUNTIME=BINARY.parent/"libonnxruntime.dylib"
RUNNER=OUT/"target/release/h3_infer"


def log(**kw):
    record=dict(utc=datetime.now(timezone.utc).isoformat(),fold="2026-continuous",
                holdout_released=True,training=False,launch_cents=0,design=digest(DESIGN),**kw)
    with (OUT/"ledger.jsonl").open("a") as f:
        print(json.dumps(record,allow_nan=False),file=f)


def read(p):
    return json.loads(p.read_bytes())


def events():
    return [json.loads(s) for s in (OUT/"ledger.jsonl").read_text().splitlines()]


def verify():
    checked(PRIOR/"evaluation.json","b5a1473b37f2a21072e73d03954578326343f7c3e20531af40c5d80a10965d9a")
    old=read(PRIOR/"evaluation.json")
    for arm,p in GRAPHS.items():
        summary=PRIOR/arm/"evaluation.json"
        checked(summary,old[str(summary)])
        checked(p,read(summary)["onnx"])
    pinned=read(Path("reports/tempus-wide-rl/inputs.json"))["hashes"]
    files=[ROOT/"snapshot/ohlcv.parquet",ROOT/"snapshot/sessions.csv",ROOT/"panel/reference.json",
           ROOT/"panel/splits.json",BINARY,RUNTIME,CONFIG,Path("deepgreen/tft_data.py"),
           Path("deepgreen/splits.py"),Path("deepgreen/point_in_time.py")]
    for p in files:
        checked(p,pinned[str(p)])
    assert read(CONFIG)["embedding_labels"]["value"]["sic_sector"]["Unknown"]==11
    assert read(CONFIG)["x_reals"]["value"]==NAMES
    files.extend([*GRAPHS.values(),DESIGN,RUNNER,Path(__file__),Path("Research/h3_infer/src/main.rs")])
    return {str(p):digest(p) for p in files}


def sessions():
    days=pd.read_csv(ROOT/"snapshot/sessions.csv",usecols=["session","close_at"])
    assert len(days)==2754 and days.session.iloc[FIRST]=="2026-01-02"
    if (OUT/"tail.json").exists():
        tail=read(OUT/"tail.json")
        checked(OUT/"dec16.parquet",tail["sha256"])
        days.loc[len(days)]=["2026-12-16",int(calendar(dict(start="2026-12-16",end="2026-12-16")).close_at.iloc[0])]
    return days


def beta(raw,market):
    x=np.diff(np.log(raw),axis=1)
    m=np.diff(np.log(market))
    m=m-m.mean()
    return np.sum(x*m,axis=1)/(m@m)


def build():
    files=verify()
    panel,plan=load(ROOT,reconstructed=True)
    assert plan["locked"]["first"]==2628
    days=sessions()
    stop=len(days)
    last=stop-4
    if stop==2755:
        # Annual mappings are truncated at the end of the source snapshot.
        for rows in panel.maps.values():
            for row in rows:
                if row["effective_to"]==midnight("2026-12-15",1):
                    row["effective_to"]=midnight("2026-12-16",1)
        for p in (OUT/"tail.json",OUT/"dec16.parquet",Path("deepgreen/h3_tail.py")):
            files[str(p)]=digest(p)
    closes=days.close_at.to_numpy()
    dow=pd.to_datetime(days.session).dt.day_of_week.to_numpy()
    log(phase="preflight",files=files,first=FIRST,last=last,stop=stop,
        authority="Explicit 2026 user release, pooled evaluation only",remaining=7,trial_count=0)
    cols=["symbol","session_index","open","high","low","close","volume","received_at"]
    df=pq.read_table(ROOT/"snapshot/ohlcv.parquet",columns=cols,filters=[
        ("session_index",">=",LO),("session_index","<",2754),("symbol","in",sorted(set(panel.maps)|{"SPY"}))]).to_pandas()
    if stop==2755:
        df=pd.concat([df,pd.read_parquet(OUT/"dec16.parquet",columns=cols)],ignore_index=True)
    assert df.session_index.min()==LO and df.session_index.max()==stop-1
    assert not df.duplicated(["symbol","session_index"]).any()
    names=np.array(sorted(set(df.symbol)))
    bars=np.full((len(names),stop-LO,5),np.nan)
    bars[np.searchsorted(names,df.symbol.values),df.session_index.values-LO]=df[cols[2:7]].to_numpy()
    spy=bars[np.searchsorted(names,"SPY")]
    assert np.isfinite(spy).all() and (spy[:,4]>0).all()
    by_day={t:[] for t in range(FIRST,last+1)}
    for ticker,frame in df.groupby("symbol"):
        if ticker=="SPY":
            continue
        ix=np.searchsorted(names,ticker)
        for row in series(frame,panel,ticker,closes,128,3,FIRST,last,"test",int(closes[-1])+61,{},()):
            t=int(np.searchsorted(closes,row.at-60))
            assert FIRST<=t<=last and (not row.label_known or row.label_known==closes[t+3]+60)
            ident=panel.lookup(ticker,row.at)
            ok=[]
            for u in range(t+1,t+4):
                m=panel.lookup(ticker,int(closes[u])+60)
                ok.append(bool(m and (m["issuer_id"],m["security_id"])==(row.issuer,ident["security_id"])))
            by_day[t].append((ix,row.issuer,row.log_returns if row.label_known else [np.nan]*3,ok))
    del df
    cache=OUT/"cache"
    cache.mkdir(exist_ok=False)
    manifest={}
    for t,rows in by_day.items():
        j,issuer,y,identity=map(np.array,zip(*rows))
        assert len(j)==len(set(issuer))==len(set(j)) and len(j)>100
        k=t-LO
        raw=bars[j,k-127:k+1]
        assert np.isfinite(raw).all() and (raw[:,:,4]>0).all()
        x,scale=tensors(raw,np.tile(dow[t-29:t+4],(len(j),1)))
        assert np.isfinite(x).all()
        b=np.stack([beta(bars[j,k+u-60:k+u+1,3],spy[k+u-60:k+u+1,3]) for u in range(3)],axis=1)
        assert np.isfinite(b[:,0]).all()
        valid=np.logical_and.accumulate(identity,axis=1)
        future=bars[j,k+1:k+4]
        marks=future[:,:,[0,3]].copy()
        marks[~valid|(future[:,:,4]<=0)]=np.nan
        mr=spy[k+1:k+4][:,[0,3]]
        residual=y[:,2]-b[:,0]*np.log(mr[-1,1]/spy[k,3])
        if t in (FIRST,2628,last):
            # Re-read the same data physically cut off at the decision.
            sample=names[j[:256]]
            pre=pq.read_table(ROOT/"snapshot/ohlcv.parquet",columns=cols[:7],
                filters=[("session_index",">=",t-127),("session_index","<=",t),("symbol","in",sample.tolist())]).to_pandas()
            px,ps=tensors(pre.sort_values(cols[:2])[cols[2:7]].to_numpy().reshape(-1,128,5),
                          np.tile(dow[t-29:t+4],(len(sample),1)))
            np.testing.assert_array_equal(x[:256],px)
            np.testing.assert_array_equal(scale[:256],ps)
            np.savez(OUT/f"prefix-{t}.npz",x=px,scale=ps)
        path=cache/f"{t}.npz"
        np.savez(path,day=np.full(len(j),t),ticker=names[j],issuer=issuer,x=x,scale=scale,
                 y=y,beta=b[:,0],betas=b,residual=residual,marks=marks,spy=mr)
        manifest[str(t)]=digest(path)
        if (t-FIRST)%25==0:
            print(t,len(j),flush=True)
    inputs=OUT/"inputs.json"
    inputs.write_text(json.dumps(dict(files=files,cache=manifest,first=FIRST,last=last,stop=stop),indent=2))
    log(phase="features",status="verified",inputs=digest(inputs))


if __name__=="__main__":
    build()
