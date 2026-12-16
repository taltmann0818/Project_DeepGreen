"""Reconcile every candidate symbol-date with the reconstructed eligibility filter."""
from collections import Counter
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .point_in_time import blocked
from .splits import load
from .tft_data import CORE_OUT as OUT, FOLDS, ROOT, core_symbols
from .tft_train import split


def audit(d):
    panel, schedule = load(ROOT, reconstructed=True)
    test = np.concatenate([split(d, fold)["test"] for fold in FOLDS])
    days = np.unique(d["day"][test])
    stop = int(days.max())+4
    if len(days) != 189 or stop > 775 or stop >= schedule["locked"]["first"]:
        raise ValueError("Unexpected calendar")
    names = core_symbols()
    frame = pq.read_table(ROOT/"snapshot/ohlcv.parquet",
                          filters=[("symbol","in",names), ("session_index","<",stop)],
                          columns=["symbol","session_index","volume"]).to_pandas()
    v = frame.pivot(index="session_index", columns="symbol", values="volume")
    v = v.reindex(index=np.arange(stop), columns=names)
    enough = (v > 0).rolling(128).sum() == 128
    rows = []
    for name in names:
        count = Counter()
        eligible = []
        for t in days:
            at = int(d["at"][t])
            exit_at = int(d["at"][t+3])-60
            m = panel.lookup(name, at)
            if not enough.at[t,name]:
                count["insufficient_bars"] += 1
                continue
            if not m:
                count["missing_mapping"] += 1
                continue
            issuer = m["issuer_id"]
            events = panel.events[name]+panel.events[issuer]
            start = int(d["at"][t-127])
            if blocked(events, issuer, name, at, exit_at) or any(
                    start-60 <= a["effective_at"] <= at and a["known_at"] <= at for a in events):
                count["action"] += 1
                continue
            cursor = start
            while cursor <= at:
                past = panel.lookup(name, cursor)
                if not past or (past["issuer_id"],past["security_id"]) != (issuer,m["security_id"]):
                    break
                cursor = past["effective_to"] or at+1
            if cursor <= at:
                count["identity_break"] += 1
                continue
            eligible.append(t)
        ix = test[d["ticker"][test]==name]
        np.testing.assert_array_equal(d["day"][ix], eligible)
        missing = int((d["known"][ix]<0).sum())
        rows.append(dict(ticker=name, forecasts=len(ix), matched=len(ix)-missing,
                         missing_labels=missing, **{k:count[k] for k in
                         ("insufficient_bars","missing_mapping","action","identity_break")}))
    coverage = pd.DataFrame(rows)
    assert len(coverage)==164 and (coverage.drop(columns=["ticker","forecasts"]).sum(axis=1)==189).all()
    coverage.to_csv(OUT/"coverage.csv", index=False)
    print(coverage.drop(columns="ticker").sum())
    print(coverage.loc[coverage.forecasts==0].to_string(index=False))


if __name__ == "__main__":
    with np.load(OUT/"inputs.npz") as archive:
        audit({k:archive[k] for k in ("ticker","day","at","dates","known")})
