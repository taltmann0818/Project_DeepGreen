"""Native options chronology and separate Rust intraday bar replay for Tempus."""
from pathlib import Path
import json
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .rank_data import OUT, OLD, checked, digest, parent, data
from .wide_eval import rank
from .point_in_time import Panel

SOURCE=Path("Research/tempus_rank_stock.rs")
RUST=OUT/"stock"
STATS=["sharpe","alpha_pct","drawdown_pct","return_pct","stress_pct"]


def compile_stock():
    src=next(data.BINARY.parent.glob("src-*/src/research/alpha.rs"))
    checked(src,"57a573700c540f363c29ccdb69463b4478ef55bfc17133e10a79c804c1d6d369")
    text=src.read_text()
    inc=OUT/"app_alpha.rs"
    functions=[]
    for name in ("rank_map_signed","compute_market_beta"):
        start=text.index("pub fn "+name+"(")
        functions.append(text[start:text.index("\n}",start)+2])
    inc.write_text("\n".join(functions))
    import os
    subprocess.run(["rustc","--edition=2021","-O",SOURCE,"-o",RUST],check=True,
                   env=dict(os.environ,APP_ALPHA_FUNCTIONS=str(inc.resolve())))


def statistics(r,market):
    r,market=np.asarray(r),np.asarray(market)
    if len(r)<5 or r.shape!=market.shape or not np.isfinite([r,market]).all():
        raise ValueError("Missing daily observations")
    nav=np.r_[1,np.cumprod(1+r)]
    return [np.sqrt(252)*r.mean()/r.std(ddof=1) if r.std(ddof=1)>1e-14 else None,
            25200*np.polyfit(market,r,1)[1] if np.ptp(market)>1e-14 else None,
            100*(1-nav/np.maximum.accumulate(nav)).max(),100*(nav[-1]-1)]


def market_data(d):
    from .tft_data import ROOT
    sessions=pd.read_csv(ROOT/"snapshot/sessions.csv",nrows=2012)
    closes=sessions.close_at.values
    opens=(pd.to_datetime(sessions.session+" 09:30").dt.tz_localize("America/New_York")
           .dt.tz_convert("UTC").to_numpy(dtype="datetime64[s]").astype("int64"))
    panel=Panel(json.loads((ROOT/"panel/reference.json").read_bytes()),reconstructed=True)
    df=data.read_bars([*np.unique(d["ticker"]),"SPY"],1897,2008)
    assert ((df.open>0)&(df.close>0)).all()
    marks=(df.close/df.open-1).where(df.volume>0)
    marks.index=pd.MultiIndex.from_frame(df[["symbol","session_index"]])
    assert marks.index.is_unique
    spy=marks.loc["SPY"].sort_index()
    assert len(spy)==111 and spy.notna().all()
    returns=marks.reindex(pd.MultiIndex.from_arrays([d["ticker"],d["day"]+1])).to_numpy(copy=True)
    breaks=0
    for i,(ticker,t,issuer) in enumerate(zip(d["ticker"],d["day"],d["issuer"])):
        a=panel.lookup(ticker,int(closes[t])+60)
        b=panel.lookup(ticker,int(opens[t+1]))
        c=panel.lookup(ticker,int(closes[t+1])+60)
        assert a and a["issuer_id"]==issuer
        if not b or (b["issuer_id"],b["security_id"])!=(issuer,a["security_id"]):
            returns[i]=np.nan
            breaks+=1
        elif np.isfinite(returns[i]) and (not c or (c["issuer_id"],c["security_id"])!=(issuer,a["security_id"])):
            raise ValueError("Identity lost after entry")
    print("excluded at open",breaks,"unavailable",np.isnan(returns).sum(),flush=True)
    return sessions,opens,closes,returns,spy


def scores(d,q,j):
    median=q[j,2,3].astype(float)
    median-=median.mean()
    b=d["beta"][j]-d["beta"][j].mean()
    sigma=((q[j,2,6].astype(float)-q[j,2,0])/4.107497821263645).clip(1e-4)
    return (median-b*(median@b)/max(b@b,1e-9))/sigma


def native(folder,n,dataset):
    path=folder/f"native-{n}.json"
    with TemporaryDirectory() as tmp:
        src=Path(tmp)/"observations.json"
        src.write_text(json.dumps(dataset,separators=(",",":"),allow_nan=False))
        assert src.stat().st_size<=64000000
        args=[data.BINARY,"--no-env"]
        chk=json.loads(subprocess.check_output([*args,"--backtest-verify",src],env={}))
        assert chk["passed"] and chk["checked_decisions"]>0
        output=Path(tmp)/"report.json"
        subprocess.run([*args,"--backtest",src,output,"--controls","0","--hold-sessions","3"],
                       check=True,env={},stdout=subprocess.DEVNULL)
        report=json.loads(output.read_bytes())
        assert report["chronology"]["passed"] and not report["quarantined_events"]
        assert report["resolved_decisions"]==len(dataset["decisions"])
        for kind in ("capped","uncapped"):
            book=report[kind+"_ledger"]
            assert book["trade_count"]==0
            assert book["funnel"]["rejections_by_reason"].get("Review evidence")==len(dataset["decisions"])
        path.write_bytes(output.read_bytes())
        return dict(input=digest(src),output=digest(path),prefix=chk["prefix_hash"],
                    decisions=report["resolved_decisions"],checked=chk["checked_decisions"])


def replay(folder,d,q,ix,market):
    sessions,opens,closes,returns,spy=market
    stream=[]
    ref=[]
    records=[]
    decisions=[]
    days=np.split(ix,1+np.flatnonzero(np.diff(d["day"][ix])))
    assert len(days)==111
    for i,j in enumerate(days):
        t=int(d["day"][j[0]])
        at=int(closes[t])+60
        assert t==1896+i and len(np.unique(d["issuer"][j]))==len(j)==len(set(d["ticker"][j]))
        s=scores(d,q,j)
        stream.append(f"{t} {at} {at} {opens[t+1]} {closes[t+1]} {spy[t+1]} {len(j)}")
        stream.extend(f"{score} {r if np.isfinite(r) else 'cash'}" for score,r in zip(s,returns[j]))
        k=len(j)//5
        picks=returns[j[np.argsort(-s,kind="stable")[:k]]]
        ref.append((k,np.isfinite(picks).sum(),np.nansum(picks)/k))
        for idx,v in zip(j,rank(s)):
            decisions.append(dict(at=at,ticker=str(d["ticker"][idx]),issuer_id=str(d["issuer"][idx]),
                         verified=False,signals=[None]*5+[float(v)],models=dict(candidate=float(v))))
        # Segment only the zero-position native ledger to respect the app's 64 MB limit.
        if (i+1)%16==0 or i==len(days)-1:
            ds=dict(name="tempus-rank-"+folder.name,decisions=decisions,calendar=[
                dict(date=sessions.session[u],open_utc=int(opens[u]),close_utc=int(closes[u]),
                     early_close=bool(closes[u]-opens[u]<23400)) for u in range(1896,2012)])
            records.append(native(folder,len(records),ds))
            print(folder.name,"native",len(records),len(decisions),flush=True)
            decisions=[]
    inp=folder/"stock.txt"
    inp.write_text("\n".join(stream)+"\n")
    result=subprocess.check_output([RUST],input=inp.read_bytes(),env={})
    (folder/"stock.out").write_bytes(result)
    lines=result.decode().splitlines()
    frame=pd.DataFrame([list(map(float,r.split())) for r in lines[:-1]],
                       columns="day picks active gross fee net spy nav stress".split())
    np.testing.assert_array_equal(frame.day,np.arange(1896,2007))
    np.testing.assert_allclose(frame[["picks","active","gross"]],ref,atol=1e-12)
    np.testing.assert_allclose(frame.spy,spy,atol=1e-12)
    np.testing.assert_allclose(frame.fee,.001*frame.active/frame.picks)
    np.testing.assert_allclose(frame.net,frame.gross-frame.fee,atol=1e-12)
    np.testing.assert_allclose(frame.nav,(1+frame.net).cumprod(),atol=1e-12)
    np.testing.assert_allclose(frame.stress,(1+frame.net-frame.fee).cumprod(),atol=1e-12)
    values=list(map(float,lines[-1].split()))
    np.testing.assert_allclose(values[:4],statistics(frame.net,frame.spy),atol=1e-10)
    np.testing.assert_allclose(values[4],100*(frame.stress.iloc[-1]-1),atol=1e-10)
    frame["session"]=sessions.session.iloc[1897:2008].values
    frame.to_csv(folder/"equity.csv",index=False)
    report=dict(native=records,stock_input=digest(inp),stock_output=digest(folder/"stock.out"),
        binary=digest(data.BINARY),extension=digest(RUST),source=digest(SOURCE),chronology=True,
        active=int(frame.active.sum()),cash=int((frame.picks-frame.active).sum()),
        gross_pct=100*((1+frame.gross).prod()-1),**dict(zip(STATS,values)))
    (folder/"replay.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    return report
