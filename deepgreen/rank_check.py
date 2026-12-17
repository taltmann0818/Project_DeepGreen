"""Offline preflight for the native Rust simulator and stock extension.

Run rank_data first. Then run this module, rank_train, rank_eval controls,
rank_eval models, rank_eval summary, unit tests, rank_publish and rank_pdf.
The verified wide-study cache is a required input. Use a fresh output directory.
"""
from .rank_data import OLD, OUT, ledger, digest, parent
from .rank_replay import RUST, compile_stock, market_data, native, scores
from .wide_eval import rank
from .wide_export import test_panel
import numpy as np


def preflight():
    compile_stock()
    d=test_panel()
    sessions,opens,closes,_,_=market_data(d)
    q=np.load(parent(OLD/"exports/T217/q.npy"))
    decisions=[]
    for t in (1896,1897):
        j=np.flatnonzero(d["day"]==t)
        for idx,v in zip(j,rank(scores(d,q,j))):
            decisions.append(dict(at=int(closes[t])+60,ticker=str(d["ticker"][idx]),
                issuer_id=str(d["issuer"][idx]),verified=False,
                signals=[None]*5+[float(v)],models=dict(candidate=float(v))))
    ds=dict(name="preflight",decisions=decisions,calendar=[
        dict(date=sessions.session[u],open_utc=int(opens[u]),close_utc=int(closes[u]),
             early_close=bool(closes[u]-opens[u]<23400)) for u in range(1896,2012)])
    dst=OUT/"preflight"
    dst.mkdir()
    record=native(dst,0,ds)
    ledger(phase="replay_preflight",status="checked",extension=digest(RUST),native=record)


if __name__=="__main__":
    preflight()
