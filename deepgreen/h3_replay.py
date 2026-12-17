"""Three-session Rust stock ledger plus native options replay and independent reconciliation."""
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import pandas as pd

from .h3_data import ARMS, OUT, PRIOR, BINARY, FIRST, sessions, events, read, digest, checked, log
from .rank_replay import scores, native, statistics
from .wide_eval import rank, daily

STOCK=OUT/"stock"
SOURCE=Path("Research/tempus_h3_stock.rs")
COLS="sleeves gross fees borrow net spy nav gross_nav stress_nav stale_nav beta exposure hedge turnover stale".split()
COUNTS="day k longs shorts missing expired".split()


def build():
    import os
    src=next(BINARY.parent.glob("src-*/src/research/alpha.rs"))
    checked(src,"57a573700c540f363c29ccdb69463b4478ef55bfc17133e10a79c804c1d6d369")
    body=src.read_text()
    functions=[]
    for name in ("rank_map_signed","compute_market_beta"):
        j=body.index("pub fn "+name+"(")
        functions.append(body[j:body.index("\n}",j)+2])
    inc=OUT/"app_alpha.rs"
    inc.write_text("\n".join(functions))
    assert inc.read_bytes()==(PRIOR/"app_alpha.rs").read_bytes()
    subprocess.run(["rustc","--edition=2021","-O",SOURCE,"-o",STOCK],check=True,
                    env=dict(os.environ,APP_ALPHA_FUNCTIONS=str(inc.resolve())))
    log(phase="stock",binary=digest(STOCK),source=digest(SOURCE),alpha=digest(inc))


def cohort(s,b,marks,spy):
    # Independent NumPy implementation for all legs, dates, fees and hedge trades.
    k=len(s)//5
    order=rank(s).argsort(kind="stable")
    j=np.r_[order[-k:],order[:k]]
    sides=np.repeat([1.,-1.],k)
    valid=np.isfinite(marks[j,0,0])
    counts=[k,int(valid[:k].sum()),int(valid[k:].sum())]
    j=j[valid]
    x=marks[j].copy()
    missing=~np.isfinite(x[:,:,0])
    counts.extend([int(missing.sum()),int(missing[:,2].sum())])
    beta=b[j].copy()
    for t in (1,2):
        x[missing[:,t],t]=x[missing[:,t],t-1,1,None]
        bad=~np.isfinite(beta[:,t])
        beta[bad,t]=beta[bad,t-1]
    px=x[:,:,0]
    close=x[:,:,1]
    signed=sides[valid]
    norm=len(j)+abs(signed@beta[:,0])
    shares=signed/(px[:,0]*norm)
    opened=px*shares[:,None]
    marked=close*shares[:,None]
    exposure=(opened*beta).sum(0)
    hedge=-exposure/spy[:,0]
    assert np.allclose(exposure+hedge*spy[:,0],0,atol=1e-10)
    # Stock change plus marked hedge value less new hedge purchases.
    change=np.diff(np.column_stack((opened[:,0],marked)),axis=1).sum(0)
    rehedge=np.diff(hedge,prepend=0)*spy[:,0]
    change+=np.diff(hedge*spy[:,1],prepend=0)-rehedge
    turnover=abs(rehedge)
    turnover[0]+=abs(opened[:,0]).sum()
    turnover[2]+=abs(marked[:,2]).sum()+abs(hedge[2]*spy[2,1])
    borrow=((-opened).clip(0).sum(0)+exposure.clip(0))*.03/252
    stale=np.array([0.,0.,abs(marked[missing[:,2],2]).sum()])
    return counts,np.column_stack([change,turnover*.0005,borrow,stale,abs(opened).sum(0)+abs(exposure),-exposure])


def read_stock(data):
    lines=[row.split() for row in data.decode().splitlines()]
    counts=pd.DataFrame([line[1:] for line in lines if line[0]=="C"],columns=COUNTS).astype(int)
    frame=pd.DataFrame([line[1:] for line in lines if line[0]=="D"],columns=COLS).astype(float)
    assert lines[-1][0]=="S" and len(frame)==len(counts)+2
    stats=list(map(float,lines[-1][1:]))
    return counts,frame,stats


def reconcile(frame,stats,parts):
    start=np.r_[1.,frame.nav.values[:-1]]
    totals=np.zeros((len(frame),6))
    for i,z in enumerate(parts):
        totals[i:i+3]+=z*(start[i]/3)
    expected=totals/start[:,None]
    np.testing.assert_allclose(frame[["gross","fees","borrow","stale","exposure","hedge"]],expected,atol=1e-11)
    np.testing.assert_allclose(frame.net,frame.gross-frame.fees-frame.borrow,atol=1e-12)
    np.testing.assert_array_equal(frame.sleeves,np.r_[1,2,np.repeat(3,len(parts)-2),2,1])
    for name,returns in [("nav",frame.net),("gross_nav",frame.gross),("stress_nav",frame.net-frame.fees),
                         ("stale_nav",frame.net-frame.stale)]:
        np.testing.assert_allclose(frame[name],(1+returns).cumprod(),atol=1e-10)
    np.testing.assert_allclose(stats[:4],statistics(frame.net,frame.spy),atol=1e-9)
    np.testing.assert_allclose(stats[-1],np.polyfit(frame.spy,frame.net,1)[0],atol=1e-9)
    assert np.isfinite(frame.values).all() and frame.beta.abs().max()<1e-8


def run(arm,partial=None):
    start=time.monotonic()
    inputs=read(OUT/"inputs.json")
    days=sessions()
    dates=range(FIRST,inputs["last"]+1 if partial is None else FIRST+partial)
    folder=OUT/arm
    if partial is None:
        rec=next(e for e in events() if e["phase"]=="inference" and e["arm"]==arm)
        checked(folder/"predictions.json",rec["predictions"])
        pred=read(folder/"predictions.json")
    else:
        folder=OUT/"diagnostic"
        folder.mkdir(exist_ok=True)
    opens=(pd.to_datetime(days.session+" 09:30").dt.tz_localize("America/New_York")
           .dt.tz_convert("UTC").to_numpy(dtype="datetime64[s]").astype("int64"))
    closes=days.close_at.values
    calendar=[dict(date=days.session[u],open_utc=int(opens[u]),close_utc=int(closes[u]),
                   early_close=bool(closes[u]-opens[u]<23400)) for u in range(FIRST,len(days))]
    parts,ref,native_log,decisions,forecasts=[],[],[],[],[]
    tickers=set()
    crossed=0
    old={}
    stream=folder/"stock.txt"
    benchmark=[]
    with stream.open("w") as out:
        for t in dates:
            p=OUT/"cache"/f"{t}.npz"
            checked(p,inputs["cache"][str(t)])
            with np.load(p) as f:
                d={k:f[k] for k in f.files if k!="x"}
            target=OUT/arm/f"{t}.npy"
            if partial is None:
                checked(target,pred[str(t)])
            ix=d["issuer"].argsort(kind="stable")
            q=np.load(target)
            crossed+=int((np.diff(q,axis=2)<0).any((1,2)).sum())
            # Keep stock selection independent of the remaining label availability.
            s=scores(d,q,ix)
            count,leg=cohort(s,d["betas"][ix],d["marks"][ix],d["spy"])
            ref.append([t,*count])
            parts.append(leg)
            tickers.update(d["ticker"])
            n=len(ix)
            assert len(set(d["ticker"]))==len(set(d["issuer"]))==n and np.isfinite(s).all()
            at=int(closes[t])+60
            header=[t,at,at,n]
            for u in range(3):
                header.extend([opens[t+u+1],closes[t+u+1],*d["spy"][u]])
            print(*header,file=out)
            if t==FIRST:
                benchmark.append(d["spy"][0,0])
            benchmark.append(d["spy"][0,1])
            values=np.column_stack((s,np.concatenate((d["betas"][ix,:,None],d["marks"][ix]),axis=2).reshape(n,-1)))
            np.savetxt(out,values,fmt="%.17g")
            for j,v in zip(ix,rank(s)):
                decisions.append(dict(at=at,ticker=str(d["ticker"][j]),issuer_id=str(d["issuer"][j]),
                                    verified=False,signals=[None]*5+[float(v)],models=dict(candidate=float(v))))
            if (t-FIRST+1)%16==0 or t==dates[-1]:
                dataset=dict(name="h3-2026-"+arm,decisions=decisions,calendar=calendar)
                native_log.append(native(folder,len(native_log),dataset))
                decisions=[]
                print(arm,"native",t,len(native_log),flush=True)
            row=next(daily(d,q,ix))
            # Matched issuer spread is a separate forecast statistic. Trading turnover comes from Rust.
            row.pop("turnover")
            row.pop("net_bp")
            forecasts.append(row)
        benchmark.extend(d["spy"][1:,1])
    with stream.open("rb") as f:
        result=subprocess.check_output([STOCK],stdin=f,env={})
    (folder/"stock.out").write_bytes(result)
    counts,frame,stats=read_stock(result)
    np.testing.assert_array_equal(counts.values,ref)
    np.testing.assert_allclose(frame.spy,np.diff(benchmark)/benchmark[:-1],atol=1e-12)
    reconcile(frame,stats,parts)
    if partial:
        print("reconciled",partial)
        return
    days_out=pd.DataFrame(forecasts)
    frame["session"]=days.session.iloc[FIRST+1:].values
    assert frame.session.iloc[0]=="2026-01-05" and frame.session.iloc[-1]=="2026-12-16"
    frame.to_csv(folder/"equity.csv",index=False)
    days_out.to_csv(folder/"daily.csv",index=False)
    counts.to_csv(folder/"counts.csv",index=False)
    assert int((days_out.matched+days_out.missing).sum())==sum(r["decisions"] for r in native_log)
    report=dict(native=native_log,stock_input=digest(stream),stock_output=digest(folder/"stock.out"),
                source=digest(SOURCE),binary=digest(BINARY),extension=digest(STOCK),chronology=True,
                predictions=rec["predictions"],checkpoint=rec["checkpoint"],worker=digest(Path(__file__)))
    (folder/"replay.json").write_text(json.dumps(report,indent=2))
    summary=dict(zip(["sharpe","alpha_pct","drawdown_pct","return_pct","realized_beta"],stats))
    summary.update(gross_pct=100*(frame.gross_nav.iloc[-1]-1),stress_pct=100*(frame.stress_nav.iloc[-1]-1),
         stale_pct=100*(frame.stale_nav.iloc[-1]-1),fees_bp=1e4*frame.fees.mean(),borrow_bp=1e4*frame.borrow.mean(),
         gross_exposure=frame.exposure.mean(),max_beta=frame.beta.abs().max(),hedge_abs=frame.hedge.abs().mean(),
         long_slots=int(counts.longs.sum()),short_slots=int(counts.shorts.sum()),
         omitted=int((2*counts.k-counts.longs-counts.shorts).sum()),missing_marks=int(counts.missing.sum()),
         unresolved=int(counts.expired.sum()),forecasts=int((days_out.matched+days_out.missing).sum()),
         matched=int(days_out.matched.sum()),tickers=len(tickers),crossed=crossed,
         **days_out[["ic","raw_ic","spread_bp","pinball","coverage80","coverage96","direction"]].mean().to_dict())
    (folder/"summary.json").write_text(json.dumps(summary,allow_nan=False,indent=2))
    print(arm,summary,flush=True)
    log(phase="trial",status="finished",replay=digest(folder/"replay.json"),summary=digest(folder/"summary.json"),
        seconds=time.monotonic()-start,**{k:rec[k] for k in ("arm","seed","run_id","trial_count","remaining","checkpoint")})


if __name__=="__main__":
    if sys.argv[1]=="build":
        build()
    else:
        for arm in sys.argv[1:]:
            assert arm in ARMS
            if any(e.get("arm")==arm and e.get("status")=="finished" for e in events()):
                continue
            try:
                run(arm)
            except Exception as exc:
                log(phase="replay",status="failed",arm=arm,failure=repr(exc))
                raise
