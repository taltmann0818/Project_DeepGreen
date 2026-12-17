"""Frozen, exploratory KiT comparison. Local inputs never go to the tracker."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import secrets
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .kit_export import GRAPH, PT, KEYS, upstream, session
from .dataset import OHLCV
from .splits import load, series
from .build import digest
from .track import REVISION

ROOT = Path("data/sip-20261215")
OUT = Path("reports/kit-h3")
DESIGN = Path("Research/kit_h3.md")
BINARY = Path("artifacts/rust")/REVISION/"DeepGreen"
CONTROL = OUT/"controls/target/release/kit_controls"
STOCK = OUT/"stock"
ARMS = dict(KiT=GRAPH, Chronos=Path("Models/chronos-bolt-small.safetensors"),
            Kronos=Path("Models/Kronos-small.safetensors"))
DATES = range(2514,2534)
LEDGER = OUT/"ledger.jsonl"


def read(path):
    return json.loads(path.read_bytes())


def events():
    return [json.loads(s) for s in LEDGER.read_text().splitlines()] if LEDGER.exists() else []


def log(**fields):
    with LEDGER.open("a") as fp:
        print(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(), seed=29, fold="jan26",
              design=digest(DESIGN), cost_cents=0, **fields),allow_nan=False),file=fp)


def inputs():
    panel, plan = load(ROOT,reconstructed=True)
    assert DATES.stop+3 <= plan["locked"]["first"]
    days = pd.read_csv(ROOT/"snapshot/sessions.csv",nrows=DATES.stop+3)
    symbols = sorted(Path("deepgreen/core.txt").read_text().split())[:32]
    frame = pq.read_table(ROOT/"snapshot/ohlcv.parquet", filters=[("symbol","in",symbols+["SPY"]),
        ("session_index",">=",2498-127),("session_index","<",len(days))]).to_pandas()
    frame["datetime"] = pd.to_datetime(frame.session.astype(str)+" 16:00").astype("datetime64[ns]")
    bars = {s:d.set_index("session_index",drop=False).sort_index() for s,d in frame.groupby("symbol")}
    closes = days.close_at.values
    cases = {t:[] for t in [2498,*DATES]}
    for s in symbols:
        if s not in bars:
            continue
        for r in series(bars[s],panel,s,closes,128,3,2498,DATES[-1],"validation",int(closes[-1])+61,{},()):
            t = int(np.searchsorted(closes,r.at-60))
            if t in cases and len(cases[t])<12:
                cases[t].append(r)
    for t,rows in cases.items():
        assert len(set(r.issuer for r in rows))==12, (t,len(rows))
    return days,bars,cases


def scales(rows):
    from kit_v1.data.features import compute_features
    from kit_v1.data.normalize import fit_mad_scale
    chunks = [compute_features(*r.bars.T,half_life_bars=5.) for r in rows]
    return {"us|1d|"+k:fit_mad_scale(np.concatenate([f[k] for f in chunks])) for k in chunks[0]}


def seed(t,s):
    return 29+int(hashlib.sha256(f"{t}/{s}".encode()).hexdigest()[:8],16)


def kit(runtime,ctx,t,s,stats,calendar):
    from kit_v1.infer.window import prepare_inference_window
    from kit_v1.infer.postprocess import denormalize_paths, paths_to_ohlcv
    w = prepare_inference_window(ctx,"us","1d",64,3,stats,trading_days=calendar)
    np.testing.assert_array_equal(w["future_timestamps"].values.astype("datetime64[D]"),calendar[t+1:t+4])
    noise = np.random.default_rng(seed(t,s)).standard_normal((2,3,5),dtype=np.float32)
    z = np.concatenate([noise,-noise])
    cond = {k:w["cond"][k].numpy().repeat(4,0) for k in KEYS}
    x = w["x_ctx"].numpy().repeat(4,0)
    for i in range(4):
        v = runtime.run(None,dict(z=np.concatenate([x,z],1),t=np.full(4,1-i/4,'f'),**cond))[0]
        z -= v/4
    px = paths_to_ohlcv(denormalize_paths(z,"us","1d",stats),w["prev_close"],w["prev_ema"],5.)
    return np.quantile(px["close"],[.5,.05,.95,.25,.75],axis=0).T


def control(proc,ctx,t,s):
    data = ctx[OHLCV+["amount","close_at"]].rename(columns={"close_at":"at"})
    assert np.isfinite(data.to_numpy()).all()
    print(json.dumps([seed(t,s),data.to_dict("records")],allow_nan=False),file=proc.stdin,flush=True)
    return np.array(json.loads(proc.stdout.readline()))


def start(arm):
    assert __debug__
    upstream()
    days,bars,cases = inputs()
    calendar = days.session.to_numpy(dtype="datetime64[D]")
    stats = scales(cases[2498])
    metadata = read(GRAPH.with_suffix(".json"))
    assert metadata["source"]==digest(PT) and metadata["sha256"]==digest(GRAPH)
    assert digest(BINARY)=="5a055a375d7676a7c221ddb0acd854e1f0230e3498956c7d5b11ddcb758676d3"
    subprocess.run(["shasum","-a","256","-c","Models/baseline.sha256"],check=True)
    files = [DESIGN,Path(__file__),Path("deepgreen/kit_export.py"),BINARY,CONTROL,STOCK,ARMS[arm],
             ROOT/"panel/reference.json",ROOT/"panel/splits.json",ROOT/"snapshot/ohlcv.parquet",
             ROOT/"snapshot/sessions.csv",Path("Models/baseline.sha256"),Path("deepgreen/core.txt"),
             Path("Research/tempus_h3_stock.rs"),Path("deepgreen/splits.py"),Path("deepgreen/point_in_time.py")]
    hashes = {str(p):digest(p) for p in files}
    trial = 1+sum(e["status"]=="started" for e in events())
    assert trial<=6 and not any(e.get("arm")==arm and e["status"]=="predicted" for e in events())
    rid = secrets.token_hex(4)
    folder = OUT/arm
    folder.mkdir(exist_ok=True)
    fields = dict(arm=arm,run_id=rid,trial=trial,remaining=6-trial,hashes=hashes)
    log(**fields,status="started")
    begin = time.monotonic()
    proc = None
    try:
        if arm=="KiT":
            runtime = session()
        else:
            proc = subprocess.Popen([CONTROL,arm],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env={})
        data = []
        for t in DATES:
            for r in cases[t]:
                s = r.ticker
                def predict(frame):
                    ctx = frame.loc[t-127:t]
                    np.testing.assert_array_equal(ctx[OHLCV].values,r.bars)
                    return control(proc,ctx,t,s) if proc else kit(runtime,ctx,t,s,stats,calendar)
                result = predict(bars[s])
                assert np.isfinite(result).all() and (result>0).all()
                if t in (DATES[0],DATES[-1]):
                    np.testing.assert_array_equal(result,predict(bars[s].loc[:t].copy()))
                data.append(dict(t=t,s=s,issuer=r.issuer,at=r.at,forecast=result.tolist()))
            print(arm,t,round(time.monotonic()-begin,1),flush=True)
        if proc:
            proc.stdin.close()
            assert proc.wait()==0
        path = folder/"predictions.json"
        with path.open("x") as fp:
            json.dump(dict(data=data,stats=stats),fp,allow_nan=False)
        log(**fields,status="predicted",predictions=digest(path),prefix_cases=24,seconds=time.monotonic()-begin)
    except BaseException as exc:
        if proc and proc.poll() is None:
            proc.terminate()
        log(**fields,status="failed",failure=type(exc).__name__)
        raise


if __name__=="__main__":
    for name in sys.argv[1:]:
        start(name)
