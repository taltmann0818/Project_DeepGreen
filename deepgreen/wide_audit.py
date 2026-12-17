"""Rebuild the 2023 first decision from truncated bars and reconcile coverage."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import wide_data as data
from .wide_control import entries,checked
from .wide_data import OUT,ROOT,digest,log


def audit():
    data.init()
    names=set()
    matched=set()
    eligible={}
    identities=set()
    first=1896
    for r in entries():
        if r.get("sha256") and "shard" in r:
            path=OUT/"cache"/f'{r["shard"]:03d}.npz'
            checked(path,r["sha256"])
            with np.load(path) as a:
                names.update(np.unique(a["ticker"]))
                matched.update(np.unique(a["ticker"][np.isfinite(a["residual"])]))
                keep=a["day"]>=first
                ticker=a["ticker"][keep]
                day=a["day"][keep]
                ids=a["issuer"][keep]
                for s,t,issuer in zip(ticker,day,ids):
                    assert (issuer,t) not in identities
                    identities.add((issuer,t))
                j=day==first
                for symbol,x,scale,h in zip(ticker[j],a["test_x"][j],a["scale"][keep][j],a["h"][keep][j]):
                    eligible[symbol]=(x,scale,h)
    bars=data.read_bars(sorted(eligible),first-127,first+1)
    raw=[]
    for name,frame in bars.groupby("symbol"):
        assert (frame.session_index.to_numpy()==np.arange(first-127,first+1)).all()
        assert (frame.volume>0).all()
        raw.append(frame[["open","high","low","close","volume"]].to_numpy())
    x,scale=data.tensors(np.stack(raw),np.tile(data.dow[first-29:first+4],(len(raw),1)))
    cached,stored,hidden=(np.stack(c) for c in zip(*(eligible[k] for k in sorted(eligible))))
    np.testing.assert_array_equal(x,cached)
    np.testing.assert_array_equal(scale,stored)
    h=data.encode(x)
    err=float(abs(h-hidden).max())
    assert err<=1e-5
    cov=pd.read_csv(ROOT/"snapshot/coverage.csv",keep_default_na=False)
    mapped=set(data.panel.maps)&set(cov.loc[cov.rows>0,"symbol"])-{"SPY"}
    assert matched<=names<=mapped
    # Check outcome eligibility against each block's own label deadline.
    late_actions=0
    for symbol in names:
        issuers={m["issuer_id"] for m in data.panel.maps[symbol]}
        actions=data.panel.events[symbol]+[a for issuer in issuers for a in data.panel.events[issuer]]
        for b in data.blocks.values():
            stop=data.closes[b["stop"]-1]+60
            for a in actions:
                if data.closes[b["first"]]<a["effective_at"]<=stop<a["known_at"]<=data.closes[
                        1005 if b["stop"]<=1006 else 2011]+60:
                    late_actions+=1
    result=dict(day=first,prefix_rows=len(eligible),features_equal=True,hidden_error=err,
                total_tickers=len(names),any_label=len(matched),screened=len(cov),
                with_bars=int((cov.rows>0).sum()),mapped=len(mapped),
                no_window=len(mapped-names),decisions=len(identities),late_action_records=late_actions)
    print(result,flush=True)
    dst=OUT/"prefix.json"
    dst.write_text(json.dumps(result,indent=2))
    np.savez(OUT/"prefix.npz",x=x,ticker=sorted(eligible),scale=scale)
    log(phase="prefix",hashes={str(p):digest(p) for p in [Path(__file__),dst,OUT/"prefix.npz"]},**result)


if __name__=="__main__":
    audit()
