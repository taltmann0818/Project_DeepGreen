"""Paired development comparison with no checkpoint search on the test period."""
from pathlib import Path
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

from .rank_data import OUT, OLD, ARMS, DESIGN, parent, checked, ledger, digest, data
from .rank_train import attempt, hashes
from .rank_replay import replay, market_data, RUST, SOURCE, STATS
from .wide_export import test_panel, reversals
from .wide_rust import inputs
from .wide_fit import network, SCALE
from .wide_eval import daily, blocks
from .wide_control import entries as wide_entries


def events():
    return [json.loads(s) for s in (OUT/"ledger.jsonl").read_text().splitlines()]


def completed():
    return {e["arm"]:e for e in events() if e.get("phase")=="trial" and e["status"]=="finished"}


def frozen(arm,d):
    if arm=="V3":
        q=np.log(np.load(parent(OLD/"V3-retry1/prices.npy")))-d["scale"][:,0,None,None]
        ck=onnx=data.MODEL
    else:
        path=OLD/"exports"/arm
        result=json.loads(parent(path/"verification.json").read_bytes())
        assert result["passed"]
        ck=data.PARAM if arm=="T217" else parent(OLD/"Rank/best.pt")
        onnx=data.BASE/"candidate.onnx" if arm=="T217" else path/"candidate.onnx"
        checked(onnx,result["onnx_sha256"])
        q=np.load(parent(path/"q.npy"))
    return q,dict(checkpoint=digest(ck),onnx=digest(onnx))


class Forecast(torch.nn.Module):
    def __init__(self,checkpoint):
        super().__init__()
        self.net=network(checkpoint)

    def forward(self,x):
        return self.net(x)*SCALE


@torch.no_grad()
def forecast(folder,checkpoint,d,x):
    import onnx
    import onnxruntime as ort
    pt=folder/"final.pt"
    checked(pt,checkpoint)
    meta=json.loads((folder/"metrics.json").read_bytes())
    model=Forecast(pt).eval()
    assert hashes(model.net)==meta["final"] and all(v!=meta["initial"][k] for k,v in meta["final"].items())
    path=folder/"candidate.onnx"
    torch.onnx.export(model,torch.from_numpy(x[:1]),str(path),opset_version=17,dynamo=False,
                      input_names=["x"],output_names=["log_return"],
                      dynamic_axes={"x":{0:"n"},"log_return":{0:"n"}})
    onnx.checker.check_model(str(path),full_check=True)
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=1
    session=ort.InferenceSession(str(path),opt,providers=["CPUExecutionProvider"])
    q=np.concatenate([session.run(None,{"x":x[i:i+512]})[0] for i in range(0,len(x),512)])
    select=d["verify"]
    pred=torch.cat([model(b) for b in torch.from_numpy(x[select]).split(512)]).numpy()
    err=float(abs(pred-q[select]).max())
    flips=reversals(pred[:,2,3],q[select,2,3],d["day"][select])
    first=d["day"]==1896
    prefix=OLD/"prefix.npz"
    checked(prefix,next(e["hashes"][str(prefix)] for e in wide_entries() if e["phase"]=="prefix"))
    with np.load(prefix) as p:
        np.testing.assert_array_equal(p["ticker"],d["ticker"][first])
        np.testing.assert_array_equal(p["x"],x[first])
        prefix_error=float(abs(q[first]-session.run(None,{"x":p["x"]})[0]).max())
    assert max(err,prefix_error)<=1e-5 and flips==0
    return q,dict(checkpoint=checkpoint,onnx=digest(path),max_error=err,flips=flips,
                  prefix_error=prefix_error,parity_rows=int(select.sum()))


def evaluate(controls):
    torch.set_num_threads(1)
    d=test_panel(not controls)
    ix=np.lexsort((d["issuer"],d["day"]))
    if not controls:
        raw=inputs()
        for key in ("day","ticker","scale","close"):
            np.testing.assert_array_equal(raw[key],d[key])
        x=raw["x"]
        np.testing.assert_array_equal(d["x"],x[d["verify"]])
        del raw
    checked(RUST,next(e["extension"] for e in events() if e["phase"]=="replay_preflight"))
    market=market_data(d)
    for arm in (ARMS[:3] if controls else ARMS[3:]):
        if any(e.get("phase")=="comparison" and e["arm"]==arm and e["status"]=="verified" for e in events()):
            continue
        if controls:
            folder,rec=attempt(arm)
        else:
            rec=completed()[arm]
            folder=OUT/rec["folder"]
        start=time.monotonic()
        try:
            q,meta=frozen(arm,d) if controls else forecast(folder,rec["checkpoint"],d,x)
            assert q.shape==(427179,3,7) and np.isfinite(q).all()
            np.save(folder/"q.npy",q)
            meta.update(crossed=int((np.diff(q,axis=-1)<0).any((1,2)).sum()),predictions=digest(folder/"q.npy"))
            days=pd.DataFrame(daily(d,q,ix))
            assert len(days)==111 and days.matched.sum()==426142 and days.missing.sum()==1037
            days.to_csv(folder/"daily.csv",index=False)
            book=replay(folder,d,q,ix,market)
            meta.update(replay=digest(folder/"replay.json"),daily=digest(folder/"daily.csv"),
                        equity=digest(folder/"equity.csv"),seconds=time.monotonic()-start)
            (folder/"evaluation.json").write_text(json.dumps(meta,indent=2))
            if controls:
                ledger(**rec,status="finished",checkpoint=meta["checkpoint"],seconds=meta["seconds"])
            ledger(phase="comparison",arm=arm,status="verified",run_id=rec["run_id"],**meta)
            print(arm,days.ic.mean(),days.net_bp.mean(),[book[k] for k in STATS],flush=True)
        except Exception as exc:
            if controls:
                ledger(**rec,status="failed",failure=repr(exc))
            ledger(phase="comparison",arm=arm,status="failed",failure=repr(exc))
            raise


def summarize():
    files=[DESIGN,OUT/"inputs.json",RUST,SOURCE,OUT/"app_alpha.rs",data.BINARY,
           *[Path(f"deepgreen/rank_{k}.py") for k in ("data","train","eval","replay")]]
    results={}
    scores={}
    cols="ic raw_ic direction spread_bp turnover net_bp pinball coverage80 coverage96".split()
    for arm in ARMS:
        folder=OUT/completed()[arm]["folder"]
        meta=json.loads((folder/"evaluation.json").read_bytes())
        for key,name in (("daily","daily.csv"),("equity","equity.csv"),("replay","replay.json"),("predictions","q.npy")):
            checked(folder/name,meta[key])
        book=json.loads((folder/"replay.json").read_bytes())
        assert sum(z["decisions"] for z in book["native"])==427179
        for i,r in enumerate(book["native"]):
            checked(folder/f"native-{i}.json",r["output"])
        for p in folder.iterdir():
            if p.is_file():
                files.append(p)
        days=pd.read_csv(folder/"daily.csv",index_col="day")
        np.testing.assert_array_equal(days.index,np.arange(1896,2007))
        results[arm]=days[cols]
        scores[arm]={**results[arm].mean().to_dict(),**{k:book[k] for k in STATS+["active","cash","gross_pct"]},
                     "crossed":meta["crossed"]}
    results["Mean"]=sum(results[a] for a in ARMS[3:])/3
    scores["Mean"]=results["Mean"].mean().to_dict()
    w=blocks(111)
    changes={}
    for a in (*ARMS[3:],"Mean"):
        for b in ARMS[:3]:
            diff=results[a]-results[b]
            row=diff.mean().to_dict()
            for key in ("ic","net_bp"):
                row[key+"_lo"],row[key+"_hi"]=np.quantile(w@diff[key].values,[.0125,.9875])
            row["pinball_pct"]=100*row["pinball"]/scores[b]["pinball"]
            changes[a+"-"+b]=row
    for name,table in [("scores",scores),("contrasts",changes)]:
        p=OUT/(name+".csv")
        frame=pd.DataFrame(table).T
        frame.to_csv(p)
        print(frame.round(5).to_string())
        files.append(p)
    dst=OUT/"evaluation.json"
    dst.write_text(json.dumps({str(p):digest(p) for p in files},indent=2))
    ledger(phase="evaluation",status="verified",sha256=digest(dst))


if __name__=="__main__":
    if sys.argv[1]=="summary":
        summarize()
    elif sys.argv[1] in ("controls","models"):
        evaluate(sys.argv[1]=="controls")
    else:
        raise ValueError("Expected controls, models or summary")
