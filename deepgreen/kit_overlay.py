"""Post-study chart only. Match NextGen rows by exact causal tensors, never outcomes."""
import json
import secrets
from pathlib import Path

import numpy as np
import pandas as pd

from .kit_study import OUT, DATES, BINARY, inputs, read, digest, log, events
from .ng_data import raw_tensors, OUT as NG
from .tft_data import MODEL, CONFIG, tensors
from .tft_verify import rust_date

ORDERED = NG/"ordered-v1"
OVERLAY = OUT/"overlay.json"
LABEL = "Production v3, NextGen (T7T8+T11) and KiT"
DESCRIPTION = ("Additional chart requested after scoring. It compares median closes on the same 240 cases. "
    "Tempus v3 uses the production graph in offline Rust batches of 12. NextGen uses the corrected seed 29 "
    "forecasts from the original full cross-sections. Only the plotted series change. The original tests stand.")


def match(z,static,sigma,cache):
    ix = []
    for row in z:
        indices = np.flatnonzero((cache["z"]==row).all((1,2)))
        if len(indices)!=1:
            raise ValueError("Cannot uniquely match a NextGen input")
        ix.append(int(indices[0]))
    assert len(set(ix))==len(z)
    np.testing.assert_array_equal(static,cache["static_raw"][ix])
    np.testing.assert_array_equal(sigma,cache["sigma20"][ix])
    return ix


def prepare():
    assert __debug__ and not OVERLAY.exists()
    days,bars,cases = inputs()
    path = OUT/"KiT/predictions.json"
    assert digest(path)==read(OUT/"KiT/replay.json")["predictions"]
    kit = {(r["t"],r["s"]):r for r in read(path)["data"]}
    assert digest(MODEL)=="288a4a15d7bdafbca75f724331db0a82ca4ba6d8111996d9add0902e16ca56c0"
    ev = ORDERED/"evaluation.json"
    assert digest(ev)=="f2b35592ea5aa5e6c20e794131447719f8944e90e7c9975746e50f40b8a145fd"
    hashes = read(ev)
    info = ORDERED/"inputs.json"
    assert digest(info)==hashes[str(info)]
    source = read(info)["aux2026"]
    graph = ORDERED/"NextGen/candidate.onnx"
    assert digest(graph)=="a6e7066470eafded954906b0b6e16ac98be6dfab6e9631b7ddf1afcae510626f"
    provenance = {str(p):digest(p) for p in [path,BINARY,MODEL,CONFIG,ev,info,graph,Path(__file__)]}
    dow = pd.to_datetime(days.session).dt.dayofweek.to_numpy()
    paths = []
    for t in DATES:
        rows = cases[t]
        tickers = np.array([r.ticker for r in rows])
        bars128 = np.stack([r.bars for r in rows])
        wd = np.tile(dow[t-29:t+4],(len(rows),1))
        z,x,scale,static,sigma,_ = raw_tensors(bars128,wd)
        aux = NG/"aux2026"/f"{t}.npz"
        preds = ORDERED/"NextGen"/f"{t}.npy"
        for p,h in [(aux,source[str(t)]),(preds,hashes[str(preds)])]:
            assert digest(p)==h
            provenance[str(p)]=h
        with np.load(aux) as f:
            ix = match(z,static,sigma,{k:f[k] for k in f.files})
        ng = bars128[:,-1,3,None,None]*np.exp(np.load(preds)[ix].astype(float))
        xx,ss = tensors(bars128,wd)
        np.testing.assert_allclose(x,xx,atol=1e-6)
        np.testing.assert_array_equal(scale,ss)
        d = dict(at=days.close_at.to_numpy()+60,day=np.full(len(rows),t),ticker=tickers,x=xx,scale=ss)
        v3 = rust_date(d,np.arange(len(rows)),BINARY)
        assert np.isfinite([ng,v3]).all() and (v3>0).all()
        for j,r in enumerate(rows):
            k = kit[t,r.ticker]
            assert k["issuer"]==r.issuer and k["at"]==r.at
            paths.append(dict(t=t,s=r.ticker,idx=ix[j],close=float(r.bars[-1,3]),
                v3=v3[j][:,[3,0,6]].tolist(),nextgen=ng[j][:,[3,1,5]].tolist(),kit=k["forecast"],
                actual=r.log_returns.tolist()))
    assert len(paths)==240
    pooled = {k:np.mean([np.log(np.array(r[k])[:,0]/r["close"]) for r in paths],axis=0)*1e4
              for k in ("kit","v3","nextgen")}
    pooled["actual"] = np.mean([r["actual"] for r in paths],axis=0)*1e4
    for k,key in [("kit","pred"),("actual","actual")]:
        np.testing.assert_allclose(pooled[k],read(OUT/"KiT/replay.json")["summary"][key])
    report = dict(paths=paths,pooled={k:v.tolist() for k,v in pooled.items()},hashes=provenance,
                  id=secrets.token_hex(4))
    with OVERLAY.open("x") as f:
        json.dump(report,f,allow_nan=False)
    log(arm="chart",status="overlay",trial=3,remaining=3,run_id=report["id"],sha256=digest(OVERLAY),
        matched=240,source_run="e512c01f",post_hoc=True)
    print(report["pooled"],paths[0])


def load_overlay():
    assert digest(OVERLAY)==next(e["sha256"] for e in events() if e["status"]=="overlay")
    return read(OVERLAY)


if __name__=="__main__":
    prepare()
