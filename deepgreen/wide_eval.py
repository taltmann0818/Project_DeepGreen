"""Paired evaluation of the frozen, supervised and policy arms. No model selection."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from .wide_data import ARMS, BASE, MODEL, OUT, ROOT, core_symbols, digest, log
from .wide_control import entries, location, checked
from .wide_export import test_panel, reversals
from .tft_model import LEVELS
from .tft_evaluate import KEYS, correlation

FAMILY=[("Wide","Core")]+[(a,b) for a in ARMS[7:] for b in ("Wide","Extra")]
PAIRS=list(dict.fromkeys(FAMILY+[(a,"V3") for a in ARMS[1:]]+[(a,"T217") for a in ARMS[3:]]
                         +[(a,"V3close") for a in ARMS[2:]]+[(a,"Rank") for a in ARMS[7:]]
                         +[("Rank","Extra"),("Rank","Wide"),("Extra","Wide")]))


def rank(x):
    order=np.argsort(x,kind="stable")
    sorted_x=x[order]
    cuts=np.r_[0,np.flatnonzero(sorted_x[1:]!=sorted_x[:-1])+1,len(x)]
    values=np.empty(len(x),float)
    values[order]=np.repeat(cuts[:-1]+cuts[1:]-len(x),np.diff(cuts))
    return values/(len(x)-1)


def daily(d,forecasts,ix):
    prior={}
    for j in np.split(ix,np.flatnonzero(np.diff(d["day"][ix]))+1):
        q=forecasts[j].astype(float)
        m=q[:,2,3]
        beta=d["beta"][j]
        b=beta-beta.mean()
        vol=((q[:,2,6]-q[:,2,0])/4.107497821263645).clip(1e-4)
        score=(m-m.mean()-b*((m-m.mean())@b)/max(b@b,1e-9))/vol
        ok=np.isfinite(d["residual"][j])
        y,r=d["y"][j][ok],d["residual"][j][ok]
        score,m,q=score[ok],m[ok],q[ok]
        if len(score)<10 or not np.isfinite(score).all():
            raise ValueError("Insufficient matched issuers")
        k=len(r)//5
        order=score.argsort(kind="stable")
        w=np.zeros(len(r))
        w[order[:k]],w[order[-k:]]=-1/k,1/k
        book={s:v for s,v in zip(d["issuer"][j][ok],w) if v}
        turn=.5*sum(abs(book.get(s,0)-prior.get(s,0)) for s in sorted(book.keys()|prior.keys()))
        prior=book
        spread=1e4*(w@r)
        diff=y[:,:,None]-q
        pb=np.maximum(diff*LEVELS.numpy(),diff*(LEVELS.numpy()-1)).mean()
        yield dict(day=d["day"][j[0]],matched=len(r),missing=len(j)-len(r),
                   ic=correlation(rank(score),rank(r)),raw_ic=correlation(rank(m),rank(r)),
                   direction=(m*y[:,2]>0)[y[:,2]!=0].mean(),spread_bp=spread,turnover=turn,
                   net_bp=spread-5*turn,pinball=pb,
                   coverage80=((q[:,:,1]<=y)&(y<=q[:,:,5])).mean(),
                   coverage96=((q[:,:,0]<=y)&(y<=q[:,:,6])).mean())


def blocks(n,seed=17):
    rng=np.random.default_rng(seed)
    starts=rng.integers(0,n-4,size=(10000,(n+4)//5,1))
    ix=(starts+np.arange(5)).reshape(10000,-1)[:,:n]
    w=np.zeros((10000,n))
    np.add.at(w,(np.arange(len(w))[:,None],ix),1)
    return w/n


def contrasts(days):
    means=days.groupby("arm")[KEYS].mean()
    bydate=days.set_index(["arm","day"])[KEYS]
    w=blocks(111)
    rows=[]
    for a,b in PAIRS:
        delta=bydate.loc[a]-bydate.loc[b]
        assert len(delta)==111 and np.isfinite(delta.to_numpy()).all()
        boot=w@delta.values
        avg=delta.mean()
        lo,hi=np.quantile(boot,[.025,.975],axis=0)
        row=dict(pair=a+"-"+b,**avg.to_dict())
        for key,l,h in zip(KEYS,lo,hi):
            row[key+"_lo"],row[key+"_hi"]=l,h
        row["p_ic"]=(1+np.sum(boot[:,0]-avg.ic>=avg.ic))/(len(w)+1)
        row["pinball_pct"]=100*avg.pinball/means.loc[b,"pinball"]
        row["coverage_error_pp"]=100*max(abs(means.loc[a,k]-target)-abs(means.loc[b,k]-target)
                                          for k,target in [("coverage80",.8),("coverage96",.96)])
        rows.append(row)
    frame=pd.DataFrame(rows).set_index("pair")
    p=frame.iloc[:len(FAMILY)].p_ic.sort_values()
    frame["holm_ic"]=(p*np.arange(len(p),0,-1)).cummax().clip(upper=1)
    return frame


def checkpoints(arm):
    folder=location(arm)
    info=json.loads((folder/"metrics.json").read_bytes())
    curves=info["curves"]
    if curves:
        safe=[x for x in curves if not x.get("stop")]
        expect=min(safe,key=lambda e:e["pinball"])["epoch"] if safe else 0
        assert expect==info["epoch"]
        if arm in ("Core","Wide"):
            assert len(curves)==min(expect+5,30)
        else:
            assert len(curves)==5 or curves[-1].get("stop")
    return info


def run():
    d=test_panel()
    ix=np.lexsort((d["issuer"],d["day"]))
    scopes={"all":ix,"core":ix[np.isin(d["ticker"][ix],core_symbols())]}
    prices=np.load(location("V3")/"prices.npy")
    for day in np.unique(d["day"]):
        np.testing.assert_array_equal(prices[d["day"]==day],np.load(location_path(day)))
    results=[]
    metrics=[]
    curve=[]
    files=[OUT/"inputs.json",OUT/"prefix.json",OUT/"coverage.json",Path(__file__),
           OUT/"validation-audit.json",Path("deepgreen/wide_validate.py"),
           *[Path("deepgreen")/f"wide_{name}.py" for name in ("control","fit","policy","data","audit","export","rust")]]
    for arm in ARMS:
        meta=checkpoints(arm)
        row=dict(arm=arm,seconds=meta["seconds"],rows=meta["rows"],epoch=meta["epoch"],epochs_run=len(meta["curves"]))
        files.append(location(arm)/"metrics.json")
        curve.extend(dict(arm=arm,**x) for x in meta["curves"])
        if arm.startswith("V3"):
            ref=d["scale"][:,0] if arm=="V3" else np.log(d["close"])
            q=np.log(prices)-ref[:,None,None]
            ck=MODEL
        else:
            exp=OUT/"exports"/arm
            verify=json.loads((exp/"verification.json").read_bytes())
            onnx=BASE/"candidate.onnx" if arm=="T217" else exp/"candidate.onnx"
            checked(onnx,verify["onnx_sha256"])
            checked(exp/"q.npy",verify["forecasts_sha256"])
            q=np.load(exp/"q.npy")
            ck=BASE/"best.pt" if arm=="T217" else location(arm)/"best.pt"
            verify["parity_rows"]=verify.pop("rows")
            row.update(verify)
            files.extend([exp/"verification.json",onnx,exp/"q.npy"])
            if arm=="T217":
                export=np.load(location(arm)/"q.npy")
                row["all_error"]=float(np.max(abs(export-q)))
                row["all_flips"]=reversals(q[:,2,3],export[:,2,3],d["day"])
                assert row["all_error"]<=1e-5 and not row["all_flips"]
        assert q.shape==prices.shape and np.isfinite(q).all()
        files.append(ck)
        row.update(checkpoint_sha256=digest(ck),crossed=int((np.diff(q,axis=-1)<0).any((1,2)).sum()))
        metrics.append(row)
        for scope,j in scopes.items():
            results.extend(dict(scope=scope,arm=arm,**values) for values in daily(d,q,j))
    frame=pd.DataFrame(results)
    dates=pd.read_csv(ROOT/"snapshot/sessions.csv",nrows=2012)
    frame["date"]=dates.session.values[frame.day]
    counts=frame.groupby(["scope","day"])[["matched","missing"]].nunique()
    assert counts.eq(1).all().all() and len(counts)==222
    for scope in scopes:
        days=frame[frame.scope==scope]
        tab=days.groupby("arm")[KEYS].mean().loc[list(ARMS)]
        tab.to_csv(OUT/(scope+".csv"))
        contrasts(days).to_csv(OUT/(scope+"-contrasts.csv"))
        print(scope,tab.to_string(),flush=True)
    frame.to_csv(OUT/"daily.csv",index=False)
    pd.DataFrame(metrics).to_csv(OUT/"runs.csv",index=False)
    pd.DataFrame(curve).to_csv(OUT/"curves.csv",index=False)
    files.extend(OUT/(s+".csv") for s in ("all","all-contrasts","core","core-contrasts","runs","daily","curves"))
    files.append(location("V3")/"prices.npy")
    hashes={str(p):digest(p) for p in files}
    path=OUT/"evaluation.json"
    path.write_text(json.dumps(hashes,indent=2))
    log(phase="evaluation",trial_count=sum(e.get("status")=="started" and e["phase"]=="trial" for e in entries()),
        sha256=digest(path),status="verified")


def location_path(day):
    return next(OUT/e["run_id"]/f"{day}.npy" for e in entries()
                if e.get("arm")=="V3" and e.get("status")=="finished")


if __name__=="__main__":
    run()
