"""Independently reconcile the saved full-core forecasts, checkpoint selection and scores."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .build import digest
from .tft_core import OUT, FOLDS, SEEDS, checked_data
from .tft_train import split, predict, validate, record
from .tft_model import TFT


def verify_selection(d, seeds=SEEDS):
    x = torch.from_numpy(d["x"])
    for fold in FOLDS:
        part = split(d, fold)
        val = part["validation"]
        for seed in seeds:
            path = OUT/f"T2-{seed}"/fold
            info = json.loads((path/"metrics.json").read_bytes())
            curve = pd.read_json(path/"epochs.jsonl", lines=True, precise_float=True)
            assert curve.epoch.iloc[curve.pinball.argmin()] == info["epoch"]
            assert len(curve) == min(info["epoch"]+5, 30)
            assert info["scale"] == float(d["y"][part["train"]].std())
            model = TFT(False).eval()
            model.load_state_dict(torch.load(path/"best.pt", weights_only=True))
            with torch.no_grad():
                q = predict(model, x, val)*info["scale"]
                y = torch.tensor(d["y"][val], dtype=torch.float32)
                restored = validate(q,y)
            np.testing.assert_allclose(restored["pinball"],curve.pinball.min(),atol=1e-8,rtol=0)


def verify_metrics():
    p = pd.read_parquet(OUT/"predictions.parquet")
    daily = pd.read_csv(OUT/"daily.csv")
    keys = ["arm","fold","seed","date"]
    assert p.date.max()=="2019-01-28" and not p.duplicated(keys+["issuer"]).any()
    assert set(p.arm)=={"T0","T2"} and (p.groupby(["arm","seed"]).size()==25853).all()
    matched = p.dropna(subset=["h3_residual"])
    assert (matched.groupby(["arm","seed"]).size()==25847).all()
    ranks = matched.groupby(keys)[["score","h3_residual"]].rank()
    for key in keys:
        ranks[key] = matched[key]
    ic = ranks.groupby(keys).apply(lambda g:g.score.corr(g.h3_residual))
    directional = matched.loc[matched.h3_realized!=0]
    direction = (directional.h3_realized*directional.h3_q50>0).groupby([directional[k] for k in keys]).mean()
    expected = daily.rename(columns={"day":"date"}).set_index(keys)
    for k, v in [("ic",ic),("direction",direction)]:
        np.testing.assert_allclose(expected[k],v.reindex(expected.index),atol=1e-12,rtol=0)
    diff = pd.read_csv(OUT/"contrasts.csv").iloc[0]
    summary = pd.read_csv(OUT/"summary.csv",index_col="arm")
    for k in summary.columns:
        np.testing.assert_allclose(summary.loc["T2",k]-summary.loc["T0",k],diff[k],atol=1e-12)
    book = {}
    for (arm,fold,seed), group in matched.groupby(["arm","fold","seed"]):
        book.clear()
        for date, day in group.groupby("date"):
            day = day.sort_values("score", kind="stable")
            k = len(day)//5
            spread = (day.h3_residual.tail(k).mean()-day.h3_residual.head(k).mean())*10000
            current = {**dict.fromkeys(day.issuer.head(k), -1/k), **dict.fromkeys(day.issuer.tail(k), 1/k)}
            churn = sum(abs(current.get(i,0)-book.get(i,0)) for i in current.keys()|book.keys())/2
            book = current
            net = expected.loc[(arm,fold,seed,date),"net_bp"]
            np.testing.assert_allclose(net,spread-5*churn,atol=1e-9,rtol=0)


def main():
    torch.set_num_threads(1)
    verify_selection(checked_data())
    verify_metrics()
    files = [*OUT.glob("*.csv"), OUT/"predictions.parquet", OUT/"protocol.md", OUT/"data.json",
             *OUT.glob("T2-*/*/verification.json"), *OUT.glob("T2-*/*/epochs.jsonl"),
             *Path("deepgreen").glob("tft_*.py")]
    manifest = OUT/"evaluation-sha256.json"
    manifest.write_text(json.dumps({str(p):digest(p) for p in files},sort_keys=True,indent=2))
    record(out=OUT,phase="exploratory_verification",arm="T2-T0",seed=None,fold="tft_1-3",
           run_id="core164",status="verified",failure=None,trial_count=4,remaining=0,
           launch_cost_cents=0,locked_access=False,manifest_sha256=digest(manifest))
    print("All nine validation checkpoints and all paired daily scores verified.")


if __name__ == "__main__":
    main()
