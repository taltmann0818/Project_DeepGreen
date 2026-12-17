"""Pinned v3 inference on complete day slices and the frozen T2-17 reference."""
from concurrent.futures import ThreadPoolExecutor
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import onnxruntime as ort

from .wide_data import OUT, ROOT, BINARY, MODEL, BASE, log
from .wide_control import trial, checked, entries, read_test
from .tft_verify import rust_date


def wait_for_cache():
    for _ in range(360):
        data=[e for e in entries() if e["phase"]=="features"]
        if data[-1].get("status")=="complete":
            return
        if data[-1].get("status")=="failed":
            raise ValueError("Feature build failed")
        time.sleep(5)
    raise TimeoutError("Panel build")


def inputs():
    records=sorted([e for e in entries() if e.get("shard") is not None and e["sha256"]],
                   key=lambda e:e["shard"])
    parts=[]
    for r in records:
        path=OUT/"cache"/f'{r["shard"]:03d}.npz'
        checked(path,r["sha256"])
        parts.append(read_test(path))
    result={k:np.concatenate([d[k] for d in parts]) for k in parts[0]}
    result["at"]=pd.read_csv(ROOT/"snapshot/sessions.csv",nrows=2012).close_at.values+60
    assert result["day"].min()==1896 and result["day"].max()==2006
    return result


def run():
    wait_for_cache()
    source=json.loads((OUT/"inputs.json").read_bytes())
    for p in (BINARY,MODEL,BINARY.parent/"libonnxruntime.dylib",BASE/"candidate.onnx"):
        checked(p,source["hashes"][str(p)])
    log(phase="parity_diagnostic",failure="Discarded Python v3 inference. Max log difference 0.00793925 on identical 54 rows vs Rust. Use pinned Rust exclusively.")
    d=inputs()
    with trial("V3",__file__,[MODEL,BINARY,Path("deepgreen/tft_verify.py")]) as (folder,info):
        def score(day):
            path=folder/f"{day}.npy"
            j=np.flatnonzero(d["day"]==day)
            assert len(j)==len(set(d["ticker"][j]))
            rows=[]
            for start in range(0,len(j),256):
                batch=j[start:start+256]
                p=rust_date(d,batch,BINARY)
                if day==1896 and not start:
                    prefix={k:d[k][batch] for k in ("x","day","scale","ticker")}
                    prefix["at"]=d["at"][:day+1]
                    np.testing.assert_array_equal(p,rust_date(prefix,np.arange(len(batch)),BINARY))
                rows.append(p)
            result=np.concatenate(rows)
            if not np.isfinite(result).all() or not (result>0).all():
                raise ValueError("Invalid Rust prices")
            np.save(path,result)
            print("Rust",day,len(j),flush=True)
            return j,result
        prices=np.empty((len(d["day"]),3,7))
        with ThreadPoolExecutor(3) as workers:
            for j,p in workers.map(score,np.unique(d["day"])):
                prices[j]=p
        np.save(folder/"prices.npy",prices)
        info.update(rows=len(prices),prefix_error=0.)
    with trial("V3close",__file__,[MODEL,folder/"prices.npy"]) as (_,info):
        info.update(rows=len(prices),prefix_error=0.)
    with trial("T217",__file__,[BASE/"candidate.onnx",BASE/"best.pt"]) as (folder,info):
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=1
        session=ort.InferenceSession(str(BASE/"candidate.onnx"),opt,providers=["CPUExecutionProvider"])
        q=np.concatenate([session.run(None,{"x":d["x"][j:j+512]})[0] for j in range(0,len(prices),512)])
        assert q.shape==prices.shape and np.isfinite(q).all()
        np.save(folder/"q.npy",q)
        info.update(rows=len(q),epoch=13)


if __name__=="__main__":
    run()
