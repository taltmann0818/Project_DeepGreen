"""Unregistered integration demonstration on earlier development data only."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from Research.wandb_backtest import configure_wandb, replay, log_backtest
from .build import digest
from .splits import examples, load
from .track import REVISION

NAMES = "AAPL AMZN CAT IBM JPM KO MCD MSFT NKE PEP PG XOM".split()
STUDY = "demo-ohlcv-linear-v1"


def features(bars):
    close = np.log(bars[:, 3])
    return [close[-1]-close[-1-lag] for lag in (1, 5, 20)] + [np.diff(close[-21:]).std()]


def fit(train, validation, epochs=8):
    """Deterministic full-batch regression. Returns and loss are in basis points."""
    x = np.array([features(r.bars) for r in train])
    y = np.array([r.log_returns[-1] for r in train])*10000
    mean, scale = x.mean(axis=0), x.std(axis=0)
    if not len(train) or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Insufficient variation in training set")

    def design(matrix):
        return np.column_stack((np.ones(len(matrix)), (matrix-mean)/scale))

    x = design(x)
    val = design(np.array([features(r.bars) for r in validation]))
    targets = np.array([r.log_returns[-1]*10000 if r.log_returns is not None else np.nan
                        for r in validation])
    if not np.isfinite(targets).any():
        raise ValueError("No validation labels")
    w = np.zeros(x.shape[1])
    history = []
    for epoch in range(1, epochs+1):
        w -= 0.1 * x.T @ (x @ w - y) / len(x)
        history.append({"epoch": epoch, "train/rmse_bp": float(np.sqrt(np.mean((x @ w-y)**2))),
                        "val/rmse_bp": float(np.sqrt(np.nanmean((val @ w-targets)**2))),
                        "val/flat_rmse_bp": float(np.sqrt(np.nanmean(targets**2)))})
    checkpoint = dict(mean=mean.tolist(), scale=scale.tolist(), weights=w.tolist())
    return checkpoint, history, val @ w


def fixture(validation, predictions, panel, trained_at):
    data = panel.rust(NAMES)
    data.update(name="DEMO reconstructed common-stock closes only", decisions=[], outcomes=[])
    scores, by_date = [], defaultdict(list)
    for row, value in zip(validation, predictions, strict=True):
        if row.at <= trained_at:
            raise ValueError("Checkpoint and validation overlap")
        data["decisions"].append(dict(ticker=row.ticker, issuer_id=row.issuer, at=row.at,
                                      evidence="DEMO schema-checked price observation only",
                                      verified=True, signals=[None]*6))
        scores.append(dict(issuer_id=row.issuer, at=row.at, known_at=row.at,
                           option_signal=float(np.tanh(value/100))))
        by_date[row.at].append(row)
    for at, observations in by_date.items():
        # Refuse a partial peer basket. Never remove a decision because of a future gap.
        if len(observations) < 3 or any(r.log_returns is None for r in observations):
            continue
        known = max(r.label_known for r in observations)
        returns = np.expm1([r.log_returns[-1] for r in observations])
        for row, excess in zip(observations, returns - returns.mean(), strict=True):
            data["outcomes"].append(dict(ticker=row.ticker, at=at, known=known,
                                         excess_bps=float(excess*10000), horizon_sessions=3))
    return data, scores


def run(folder, binary, online):
    panel, schedule = load(folder, reconstructed=True)
    train, val = [list(examples(folder, panel, schedule, "pretrain", role, symbols=NAMES))
                  for role in ("train", "validation")]
    if not train or not val:
        raise ValueError("Empty fold")
    checkpoint, history, preds = fit(train, val)
    cutoff = max(r.label_known for r in train)
    data, scores = fixture(val, preds, panel, cutoff)
    report, sha = replay(binary, data, scores, 0)
    model = next(m for m in report["model_comparison"] if m["name"] == "Model: candidate")
    if not model["ic_dates"] or report["quarantined_events"]:
        raise ValueError("Inconclusive signal replay or unexplained quarantines")
    print(len(train), len(val), history[-1], model, flush=True)
    if not online:
        return
    import wandb
    target = configure_wandb(".env")
    manifest = json.loads((folder/"panel"/"manifest.json").read_bytes())
    output = Path("reports")/STUDY
    output.mkdir(parents=True, exist_ok=False)
    (output/"model.json").write_text(json.dumps(checkpoint, allow_nan=False))
    (output/"report.json").write_text(json.dumps(report, allow_nan=False))
    config = dict(study=STUDY, arm="demo", status="exploratory", rust_revision=REVISION,
                  binary_sha256=digest(binary), dataset_sha256=manifest["dataset_sha256"],
                  split_sha256=manifest["files"]["splits.json"],
                  reference_sha256=manifest["files"]["reference.json"],
                  model_sha256=digest(output/"model.json"), code_sha256=digest(Path(__file__)),
                  fold="pretrain", train_rows=len(train), validation_rows=len(val),
                  learning_rate=0.1, epochs=len(history), context=128, horizon=3,
                  point_in_time_verified=False, checkpoint_cutoff=cutoff, research_expense_cents=0)
    with wandb.init(**target, name="DEMO price-only linear model", group=STUDY,
                    job_type="demo-train-backtest", config=config, save_code=False,
                    settings=wandb.Settings(disable_git=True, console="off")) as job:
        (output/"run.txt").write_text(job.id)
        print(job.url, flush=True)
        for step in history:
            job.log(step)
        log_backtest(job, report, sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("artifacts/rust")/REVISION/"DeepGreen")
    parser.add_argument("--online", action="store_true")
    args = parser.parse_args()
    run(args.folder, args.binary, args.online)
