"""Read-only verification of existing exploratory checkpoints, replay and prefix artifacts."""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from .build import digest
from .h3_data import OUT as H3, PRIOR, read, sessions
from .h3_replay import read_stock
from .ng_data import OUT, DESIGN, cftc_series, fetch_cftc, log, verify_inputs
import pandas as pd
from .ng_data import events
from .ng_replay import ALL_ARMS, FROZEN_CONTROLS
from .ng_train import ALL_TRAINED, build_model, load_day, load_stats, model_args
from .wide_control import checked
from .wide_export import reversals

DATES = (2381, 2514, 2628, 2751)


def prefix(t, stats, transformed, reports):
    days = sessions().iloc[:t+1]
    reports = [r for r in reports if r["known_at"] <= days.close_at.iloc[-1]+60]
    macro = cftc_series(days, reports)[-30:]
    ref = read(OUT / "inputs.json")
    macro[:, :3] = (macro[:, :3] - np.float32(ref["cftc_mean"])) / np.float32(ref["cftc_sd"])
    macro[macro[:, 3] > 0, :3] = 0
    with np.load(OUT / f"prefix-{t}.npz") as f:
        x = np.arcsinh(f["z"]) if transformed else f["z"].clip(-5, 5)
        x[:, :, 0] = 30
        return dict(x=x, static=(f["static_raw"]-stats["s_mean"])/stats["s_sd"],
                    sigma20=f["sigma20"][:, None], cftc=np.broadcast_to(macro, (len(x),30,4)),
                    regime=np.broadcast_to((f["regime"]-stats["r_mean"])/stats["r_sd"], (len(x),4)))


@torch.inference_mode()
def check_model(a, info, stats, reports, *, root=OUT, factory=build_model):
    folder = root / a
    meta = read(folder / "metrics.json")
    checked(folder / "best.pt", meta["checkpoint"])
    checked(folder / "candidate.onnx", meta["onnx"])
    model = factory(a)
    model.load_state_dict(torch.load(folder / "best.pt", weights_only=True))
    model.eval()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(folder / "candidate.onnx"), options, providers=["CPUExecutionProvider"])
    names = [x.name for x in sess.get_inputs()]
    transformed = a in ("NextGen", "T7T8")
    cross = a in ("NextGen", "T11")
    results = {}
    for t in DATES:
        day = load_day(t, info, stats, arcsinh=transformed, test=t != 2381)
        prior = prefix(t, stats, transformed, reports)
        for k in names:
            np.testing.assert_array_equal(prior[k], day[k])
        feed = {k:day[k] for k in names}
        q = sess.run(None, feed)[0]
        pt = model(*model_args(a, day)).numpy()
        pf = sess.run(None, {k:prior[k] for k in names})[0]
        flips = reversals(pt[:,2,3], q[:,2,3], np.full(len(q), t))
        row = dict(error=float(abs(pt-q).max()), flips=int(flips), prefix=float(abs(q-pf).max()))
        if cross:
            order = np.random.default_rng(29).permutation(len(q))
            shuffled = sess.run(None, {k:v[order] for k,v in feed.items()})[0]
            row["permutation"] = float(abs(q[order]-shuffled).max())
        if t != 2381:
            np.testing.assert_allclose(q, np.load(folder / f"{t}.npy"), atol=1e-5, rtol=0)
        results[t] = row
    print(a, results, flush=True)
    return results


def check_replay(a):
    folder = (H3 if a in FROZEN_CONTROLS else OUT) / a
    rep = read(folder / "replay.json")
    for name, key in [("stock.txt","stock_input"),("stock.out","stock_output"),("predictions.json","predictions")]:
        checked(folder / name, rep[key])
    if a not in FROZEN_CONTROLS:
        for t,h in read(folder / "predictions.json").items():
            checked(folder / f"{t}.npy", h)
    _, frame, stats = read_stock((folder / "stock.out").read_bytes())
    np.testing.assert_allclose(frame, pd.read_csv(folder/"equity.csv")[frame.columns], atol=1e-11)
    np.testing.assert_allclose(stats, pd.read_csv(OUT/"scores.csv",index_col=0).loc[a,["sharpe","alpha_pct","drawdown_pct","return_pct","realized_beta"]], atol=1e-10)
    assert len(rep["native"]) == 15
    for i, part in enumerate(rep["native"]):
        path = folder / f"native-{i}.json"
        checked(path, part["output"])
        r = read(path)
        assert r["chronology"]["passed"] and not r["quarantined_events"] and r["walk_forward"]["adaptive_windows"]
        for name, cash in [("capped",50000),("uncapped",10000000)]:
            book = r[name+"_ledger"]
            assert book["starting_cash_cents"] == cash and book["trade_count"] == 0
            assert book["funnel"]["rejections_by_reason"]["Review evidence"] == part["decisions"]
    assert sum(p["decisions"] for p in rep["native"]) == 828199


def audit():
    torch.set_num_threads(2)
    h3 = verify_inputs()
    checked(OUT/"evaluation.json", next(e["sha256"] for e in reversed(events()) if e["phase"]=="evaluation"))
    for path, sha in read(OUT/"evaluation.json").items():
        checked(Path(path),sha)
    info = read(OUT / "inputs.json")
    checked(DESIGN,info["design"])
    checked(OUT / "cftc_043602.json",info["cftc_json"])
    checked(OUT / "cftc_features.npy",info["cftc_features"])
    checked(PRIOR / "E29/candidate.onnx",read(OUT / "T13/metrics.json")["checkpoint"])
    for a in ALL_ARMS:
        check_replay(a)
    print("Replays reconciled", flush=True)
    for root, hashes in [(H3/"cache", h3["cache"]), (OUT/"cache", info["cache"]), (OUT/"aux2026", info["aux2026"])]:
        for t,h in hashes.items():
            checked(root/f"{t}.npz", h)
    _, reports = fetch_cftc()
    stats = load_stats(info)
    result = {a:check_model(a, info, stats, reports) for a in ALL_TRAINED}
    path = OUT / "four-date-audit.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False))
    log(phase="audit",status="measured",audit_sha256=digest(path),worker=digest(Path(__file__)),
        spec=digest(OUT/"nextgen_spec.json"),evaluation=digest(OUT/"evaluation.json"))


if __name__ == "__main__":
    audit()


@torch.inference_mode()
def validation():
    """Inspect the selected weights only. No fitting or checkpoint reselection."""
    torch.set_num_threads(2)
    info = read(OUT / "inputs.json")
    stats = load_stats(info)
    result = {}
    for a in ("NextGen","T7T8","T11","Refit29","CFTC29","T9","T12"):
        model = build_model(a)
        model.load_state_dict(torch.load(OUT/a/"best.pt",weights_only=True))
        model.eval()
        crossed = total = 0
        for t in info["val_days"]:
            d = load_day(t,info,stats,arcsinh=a in ("NextGen","T7T8"))
            args = model_args(a,d)
            if a in ("NextGen","T11"):
                q = model(*args)
            else:
                q = torch.cat([model(*part) for part in zip(*(x.split(512) for x in args))])
            assert torch.isfinite(q).all()
            crossed += (q.diff(dim=2)<0).any(dim=2).any(dim=1).sum().item()
            total += len(q)
        result[a] = dict(crossed=crossed,total=total)
        print(a,result[a],flush=True)
    path = OUT/"validation-audit.json"
    path.write_text(json.dumps(result,indent=2))
    log(phase="validation_audit",status="measured",audit_sha256=digest(path),worker=digest(Path(__file__)),
        evaluation=digest(OUT/"evaluation.json"))
