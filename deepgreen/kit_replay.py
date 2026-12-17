"""Paired frozen-model error and independent Rust accounting checks."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from .kit_study import ARMS, OUT, STOCK, BINARY, DATES, inputs, read, digest, events, log
from .h3_replay import cohort, reconcile, read_stock
from .rank_replay import native
from .wide_eval import blocks, rank


def interval(values):
    a = np.asarray(values)
    assert np.isfinite(a).all()
    return [float(a.mean()),*map(float,np.quantile(blocks(len(a),29)@a,[.025,.975]))]


def forecast_metrics(pred,y):
    assert pred.shape==y.shape and pred.shape[1]==3
    ok = np.isfinite(y).all(1)
    x,z = pred[ok,-1],y[ok,-1]
    k = len(z)//5
    assert k and np.ptp(z)>0 and np.ptp(x)>0
    j = x.argsort(kind="stable")
    return dict(n=len(z),ic=float(np.corrcoef(rank(x),rank(z))[0,1]),
                spread=1e4*(z[j[-k:]].mean()-z[j[:k]].mean()),
                mae=1e4*np.abs(x-z).mean(),direction=100*np.mean(np.sign(x)==np.sign(z)))


def betas(price,spy):
    a = np.diff(np.log(price),axis=1)
    b = np.diff(np.log(spy))
    b -= b.mean()
    return a@b/(b@b)


def replay(arm,days,bars,cases):
    folder = OUT/arm
    record = next(e for e in events() if e["arm"]==arm and e["status"]=="predicted")
    path = folder/"predictions.json"
    assert digest(path)==record["predictions"]
    for p,h in record["hashes"].items():
        assert digest(Path(p))==h,p
    raw = read(path)["data"]
    by_key = {(r["t"],r["s"]):r for r in raw}
    assert len(raw)==len(by_key)==len(DATES)*12
    opens = pd.to_datetime(days.session+" 09:30").dt.tz_localize("America/New_York").to_numpy(
        dtype="datetime64[s]").astype("int64")
    closes = days.close_at.values
    calendar = [dict(date=days.session[u],open_utc=int(opens[u]),close_utc=int(closes[u]),
                     early_close=bool(closes[u]-opens[u]<23400)) for u in range(DATES[0],len(days))]
    decisions,parts,ref,daily,preds,labels = [],[],[],[],[],[]
    stream = folder/"stock.txt"
    with stream.open("w") as out:
        for t in DATES:
            rows = cases[t]
            tickers = [r.ticker for r in rows]
            at = int(closes[t])+60
            q = []
            for r in rows:
                x = by_key[t,r.ticker]
                assert x["issuer"]==r.issuer and x["at"]==r.at==at
                q.append(x["forecast"])
            price = np.array([r.bars[-1,3] for r in rows])
            pred = np.log(np.array(q)[:,:,0]/price[:,None])
            score = pred[:,-1]
            assert np.isfinite(pred).all()
            for r,v in zip(rows,rank(score)):
                decisions.append(dict(ticker=r.ticker,issuer_id=r.issuer,at=at,verified=False,
                                      signals=[None]*5+[float(v)],models=dict(candidate=float(v))))
            y = np.array([r.log_returns if r.log_returns is not None else [np.nan]*3 for r in rows])
            daily.append(forecast_metrics(pred,y))
            preds.extend(pred)
            labels.extend(y)
            marks = np.array([bars[s].loc[t+1:t+3,["open","close"]].values for s in tickers])
            spy = bars["SPY"].loc[t+1:t+3,["open","close"]].values
            assert np.isfinite(marks).all() and all((bars[s].loc[t-60:t+3,"volume"]>0).all()
                                                     for s in tickers+["SPY"])
            np.testing.assert_allclose(np.log(marks[:,:,1]/price[:,None])[np.isfinite(y)],y[np.isfinite(y)])
            b = np.stack([betas(np.array([bars[s].loc[u-60:u,"close"].values for s in tickers]),
                                 bars["SPY"].loc[u-60:u,"close"].values) for u in range(t,t+3)],axis=1)
            counts,legs = cohort(score,b,marks,spy)
            ref.append([t,*counts])
            parts.append(legs)
            header = [t,at,at,len(rows)]
            for u in range(3):
                header.extend([opens[t+u+1],closes[t+u+1],*spy[u]])
            print(*header,file=out)
            np.savetxt(out,np.column_stack((score,np.concatenate([b[:,:,None],marks],2).reshape(len(rows),9))),
                       fmt="%.17g")
    n = native(folder,0,dict(name="kit-h3-"+arm,decisions=decisions,calendar=calendar))
    with stream.open("rb") as f:
        result = subprocess.check_output([STOCK],stdin=f,env={})
    (folder/"stock.out").write_bytes(result)
    counts,frame,stats = read_stock(result)
    np.testing.assert_array_equal(counts.values,ref)
    reconcile(frame,stats,parts)
    spy = bars["SPY"].loc[DATES[0]+1:]
    bench = np.r_[spy.open.iloc[0],spy.close.values]
    np.testing.assert_allclose(frame.spy,np.diff(bench)/bench[:-1])
    frame["session"] = days.session.iloc[DATES[0]+1:].values
    frame.to_csv(folder/"equity.csv",index=False)
    daily = pd.DataFrame(daily,index=days.session.iloc[list(DATES)])
    daily.to_csv(folder/"daily.csv")
    summary = dict(zip(["sharpe","alpha","drawdown","net","realized_beta"],stats))
    summary.update(gross=100*(frame.gross_nav.iloc[-1]-1),stress=100*(frame.stress_nav.iloc[-1]-1),
        spy=100*(bench[-1]/bench[0]-1),fees=1e4*frame.fees.mean(),borrow=1e4*frame.borrow.mean(),
        exposure=100*frame.exposure.mean(),beta=frame.beta.abs().max(),entries=int(counts.longs.sum()+counts.shorts.sum()),
        missing=int(counts.missing.sum()),top3=100*frame.net.nlargest(3).clip(lower=0).sum()/frame.net.clip(lower=0).sum(),
        tickers=len(set(r["s"] for r in raw)),matched=int(daily.n.sum()),direction=daily.direction.mean(),
        **{k:interval(daily[k]) for k in ("mae","ic","spread")})
    matched = np.isfinite(labels).all(1)
    for key,values in [("pred",preds),("actual",labels)]:
        summary[key]=(np.array(values)[matched].mean(0)*1e4).tolist()
    report = dict(native=n,chronology=True,summary=summary,checkpoint=digest(ARMS[arm]),binary=digest(BINARY),
        extension=digest(STOCK),worker=digest(Path(__file__)),predictions=record["predictions"],
        files={p:digest(folder/p) for p in ("stock.txt","stock.out","equity.csv","daily.csv","native-0.json")})
    (folder/"replay.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(arm,summary,flush=True)


def evaluate():
    days,bars,cases = inputs()
    for arm in sys.argv[1:] or ARMS:
        if any(e["arm"]==arm and e["status"]=="finished" for e in events()):
            continue
        rec = next(e for e in events() if e["arm"]==arm and e["status"]=="predicted")
        meta = {k:rec[k] for k in ("arm","run_id","trial","remaining")}
        try:
            replay(arm,days,bars,cases)
            log(**meta,status="finished",replay=digest(OUT/arm/"replay.json"),failure=None)
        except BaseException as exc:
            log(**meta,status="replay_failed",failure=type(exc).__name__)
            raise
    if not all((OUT/a/"replay.json").exists() for a in ARMS):
        return
    frames = {a:pd.read_csv(OUT/a/"daily.csv",index_col=0) for a in ARMS}
    eq = {a:pd.read_csv(OUT/a/"equity.csv",index_col="session") for a in ARMS}
    pairs = {}
    for a in ("Chronos","Kronos"):
        diff = frames["KiT"]-frames[a]
        pairs[a] = dict(gain=interval(-diff.mae),ic=interval(diff.ic),spread=interval(diff.spread),
                        net=interval(1e4*(eq["KiT"].net-eq[a].net)))
    (OUT/"pairs.json").write_text(json.dumps(pairs,indent=2))
    print(pairs)


if __name__=="__main__":
    evaluate()
