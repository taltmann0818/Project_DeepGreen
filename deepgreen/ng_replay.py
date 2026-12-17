"""Three-session Rust beta-neutral stock replay, native verification and paired evaluation for NextGen arms."""
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from .build import digest
from .h3_data import BINARY, FIRST, OUT as H3_OUT, read, sessions
from .h3_replay import SOURCE, STOCK, cohort, native, read_stock, reconcile, scores, statistics
from .ng_data import DESIGN, OUT, events, log
from .ng_train import ALL_TRAINED
from .wide_control import checked
from .wide_eval import blocks, daily, rank

FROZEN_CONTROLS = ("V3", "T217", "E29")
CANDIDATES = ("T13", *ALL_TRAINED)
ALL_ARMS = (*FROZEN_CONTROLS, *CANDIDATES)
FORECAST_COLS = ["ic", "raw_ic", "direction", "spread_bp", "pinball", "coverage80", "coverage96"]


def replay_arm(arm):
    start = time.monotonic()
    h3_inputs = read(H3_OUT / "inputs.json")
    days = sessions()
    dates = range(FIRST, h3_inputs["last"] + 1)
    folder = OUT / arm
    meta = read(folder / "metrics.json")
    checked(folder / "predictions.json", meta["predictions"])
    pred = read(folder / "predictions.json")

    opens = (
        pd.to_datetime(days.session + " 09:30")
        .dt.tz_localize("America/New_York")
        .dt.tz_convert("UTC")
        .to_numpy(dtype="datetime64[s]")
        .astype("int64")
    )
    closes = days.close_at.values
    calendar = [
        dict(date=days.session[u], open_utc=int(opens[u]), close_utc=int(closes[u]), early_close=bool(closes[u] - opens[u] < 23400))
        for u in range(FIRST, len(days))
    ]
    parts, ref, native_log, decisions, forecasts = [], [], [], [], []
    tickers = set()
    crossed = 0
    stream = folder / "stock.txt"
    benchmark = []
    with stream.open("w") as out:
        for t in dates:
            p = H3_OUT / "cache" / f"{t}.npz"
            checked(p, h3_inputs["cache"][str(t)])
            with np.load(p) as f:
                d = {k: f[k] for k in f.files if k != "x"}
            target = folder / f"{t}.npy"
            checked(target, pred[str(t)])
            ix = d["issuer"].argsort(kind="stable")
            q = np.load(target)
            crossed += int((np.diff(q, axis=2) < 0).any((1, 2)).sum())
            s = scores(d, q, ix)
            count, leg = cohort(s, d["betas"][ix], d["marks"][ix], d["spy"])
            ref.append([t, *count])
            parts.append(leg)
            tickers.update(d["ticker"])
            n = len(ix)
            assert len(set(d["ticker"])) == len(set(d["issuer"])) == n and np.isfinite(s).all()
            at = int(closes[t]) + 60
            header = [t, at, at, n]
            for u in range(3):
                header.extend([opens[t + u + 1], closes[t + u + 1], *d["spy"][u]])
            print(*header, file=out)
            if t == FIRST:
                benchmark.append(d["spy"][0, 0])
            benchmark.append(d["spy"][0, 1])
            values = np.column_stack((s, np.concatenate((d["betas"][ix, :, None], d["marks"][ix]), axis=2).reshape(n, -1)))
            np.savetxt(out, values, fmt="%.17g")
            for j, v in zip(ix, rank(s)):
                decisions.append(
                    dict(at=at, ticker=str(d["ticker"][j]), issuer_id=str(d["issuer"][j]), verified=False, signals=[None] * 5 + [float(v)], models=dict(candidate=float(v)))
                )
            if (t - FIRST + 1) % 16 == 0 or t == dates[-1]:
                dataset = dict(name="ng-2026-" + arm, decisions=decisions, calendar=calendar)
                native_log.append(native(folder, len(native_log), dataset))
                decisions = []
            row = next(daily(d, q, ix))
            row.pop("turnover")
            row.pop("net_bp")
            forecasts.append(row)
        benchmark.extend(d["spy"][1:, 1])

    with stream.open("rb") as f:
        result = subprocess.check_output([STOCK], stdin=f, env={})
    (folder / "stock.out").write_bytes(result)
    counts, frame, stats = read_stock(result)
    np.testing.assert_array_equal(counts.values, ref)
    np.testing.assert_allclose(frame.spy, np.diff(benchmark) / benchmark[:-1], atol=1e-12)
    reconcile(frame, stats, parts)

    days_out = pd.DataFrame(forecasts)
    frame["session"] = days.session.iloc[FIRST + 1 :].values
    assert frame.session.iloc[0] == "2026-01-05" and frame.session.iloc[-1] == "2026-12-16"
    frame.to_csv(folder / "equity.csv", index=False)
    days_out.to_csv(folder / "daily.csv", index=False)
    counts.to_csv(folder / "counts.csv", index=False)
    assert int((days_out.matched + days_out.missing).sum()) == sum(r["decisions"] for r in native_log)

    report = dict(
        native=native_log, stock_input=digest(stream), stock_output=digest(folder / "stock.out"),
        source=digest(SOURCE), binary=digest(BINARY), extension=digest(STOCK), chronology=True,
        predictions=meta["predictions"], checkpoint=meta["checkpoint"], onnx=meta["onnx"], worker=digest(Path(__file__)),
    )
    (folder / "replay.json").write_text(json.dumps(report, indent=2))
    summary = dict(zip(["sharpe", "alpha_pct", "drawdown_pct", "return_pct", "realized_beta"], stats))
    summary.update(
        gross_pct=float(100 * (frame.gross_nav.iloc[-1] - 1)),
        stress_pct=float(100 * (frame.stress_nav.iloc[-1] - 1)),
        stale_pct=float(100 * (frame.stale_nav.iloc[-1] - 1)),
        fees_bp=float(1e4 * frame.fees.mean()),
        borrow_bp=float(1e4 * frame.borrow.mean()),
        gross_exposure=float(frame.exposure.mean()),
        max_beta=float(frame.beta.abs().max()),
        hedge_abs=float(frame.hedge.abs().mean()),
        long_slots=int(counts.longs.sum()),
        short_slots=int(counts.shorts.sum()),
        omitted=int((2 * counts.k - counts.longs - counts.shorts).sum()),
        missing_marks=int(counts.missing.sum()),
        unresolved=int(counts.expired.sum()),
        forecasts=int((days_out.matched + days_out.missing).sum()),
        matched=int(days_out.matched.sum()),
        tickers=len(tickers),
        crossed=crossed,
        **days_out[FORECAST_COLS].mean().to_dict(),
    )
    (folder / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2))
    log(
        phase="replay", status="finished", arm=arm, replay=digest(folder / "replay.json"),
        summary=digest(folder / "summary.json"), seconds=time.monotonic() - start,
    )
    print(arm, {k: round(summary[k], 4) if isinstance(summary[k], float) else summary[k] for k in ("sharpe", "return_pct", "gross_pct", "stress_pct", "drawdown_pct", "alpha_pct", "ic", "spread_bp", "coverage80", "coverage96", "unresolved")}, flush=True)
    return summary


def summarize():
    h3_eval = read(H3_OUT / "evaluation.json")
    for p, h in h3_eval.items():
        checked(Path(p), h)
    checked(STOCK, h3_eval[str(STOCK)])
    files = [DESIGN, OUT / "inputs.json", STOCK, SOURCE, BINARY, Path(__file__), Path("deepgreen/ng_data.py"), Path("deepgreen/ng_models.py"), Path("deepgreen/ng_train.py")]

    daily_by_arm, equity_by_arm, scores_dict = {}, {}, {}
    spy_ref = None
    for arm in ALL_ARMS:
        if arm in FROZEN_CONTROLS:
            folder = H3_OUT / arm
        else:
            folder = OUT / arm
            if not (folder / "summary.json").exists():
                continue
            for fname in ("metrics.json", "predictions.json", "replay.json", "summary.json", "daily.csv", "equity.csv", "counts.csv", "stock.txt", "stock.out"):
                files.append(folder / fname)
        rep = read(folder / "replay.json")
        summ = read(folder / "summary.json")
        assert rep["chronology"] is True and summ["max_beta"] < 1e-8
        days_df = pd.read_csv(folder / "daily.csv", index_col="day")
        eq_df = pd.read_csv(folder / "equity.csv")
        if spy_ref is None:
            spy_ref = eq_df.spy.to_numpy()
        else:
            np.testing.assert_allclose(eq_df.spy.to_numpy(), spy_ref, atol=1e-12)
        daily_by_arm[arm] = days_df[FORECAST_COLS]
        equity_by_arm[arm] = eq_df
        scores_dict[arm] = summ

    active_cands = [a for a in CANDIDATES if a in scores_dict]
    controls = [b for b in ("E29", "Refit29", "T217") if b in scores_dict]
    w_sig = blocks(len(next(iter(daily_by_arm.values()))), seed=17)
    w_eq = blocks(len(spy_ref), seed=17)

    contrasts_rows = []
    for a in active_cands:
        eq_a = equity_by_arm[a]
        for b in controls:
            eq_b = equity_by_arm[b]
            diff_sig = daily_by_arm[a] - daily_by_arm[b]
            boot_sig = w_sig @ diff_sig.values
            lo_s, hi_s = np.quantile(boot_sig, [0.025, 0.975], axis=0)
            row = dict(pair=f"{a}-{b}", **diff_sig.mean().to_dict())
            for col, lo_v, hi_v in zip(FORECAST_COLS, lo_s, hi_s):
                if col in ("ic", "spread_bp"):
                    row[f"{col}_lo"], row[f"{col}_hi"] = float(lo_v), float(hi_v)
            row["pinball_pct"] = 100.0 * row["pinball"] / scores_dict[b]["pinball"]

            net_diff_bp = 1e4 * (eq_a.net.to_numpy() - eq_b.net.to_numpy())
            gross_diff_bp = 1e4 * (eq_a.gross.to_numpy() - eq_b.gross.to_numpy())
            row["net_diff_bp"] = float(net_diff_bp.mean())
            row["net_diff_bp_lo"], row["net_diff_bp_hi"] = map(float, np.quantile(w_eq @ net_diff_bp, [0.025, 0.975]))
            row["gross_diff_bp"] = float(gross_diff_bp.mean())
            row["gross_diff_bp_lo"], row["gross_diff_bp_hi"] = map(float, np.quantile(w_eq @ gross_diff_bp, [0.025, 0.975]))
            for col in ("return_pct", "sharpe", "alpha_pct", "drawdown_pct", "stress_pct"):
                row[f"{col}_diff"] = float(scores_dict[a][col] - scores_dict[b][col])
            contrasts_rows.append(row)

    scores_df = pd.DataFrame(scores_dict).T
    contrasts_df = pd.DataFrame(contrasts_rows).set_index("pair")
    benchmark = read(H3_OUT / "benchmark.json")

    gates = {}
    for a in active_cands:
        sc = scores_df.loc[a]
        gates[a] = dict(
            positive_sharpe=bool(sc.sharpe > 0.0),
            positive_return=bool(sc.return_pct > 0.0),
            beats_t217=bool(sc.return_pct > scores_df.loc["T217", "return_pct"] and sc.sharpe > scores_df.loc["T217", "sharpe"] and contrasts_df.loc[f"{a}-T217", "net_diff_bp_lo"] > 0),
            beats_e29=bool(sc.return_pct > scores_df.loc["E29", "return_pct"] and sc.sharpe > scores_df.loc["E29", "sharpe"] and contrasts_df.loc[f"{a}-E29", "net_diff_bp_lo"] > 0),
            beats_refit29=bool("Refit29" in scores_df.index and sc.return_pct > scores_df.loc["Refit29", "return_pct"] and sc.sharpe > scores_df.loc["Refit29", "sharpe"]),
            max_beta_ok=bool(sc.max_beta < 1e-8),
        )
        gates[a]["winner"] = bool(gates[a]["positive_sharpe"] and gates[a]["positive_return"] and gates[a]["beats_t217"] and gates[a]["beats_e29"] and gates[a]["max_beta_ok"] and (a == "Refit29" or gates[a]["beats_refit29"]))

    scores_df.to_csv(OUT / "scores.csv")
    contrasts_df.to_csv(OUT / "contrasts.csv")
    (OUT / "benchmark.json").write_text(json.dumps(benchmark, indent=2))
    (OUT / "gates.json").write_text(json.dumps(gates, indent=2))
    files.extend([OUT / "scores.csv", OUT / "contrasts.csv", OUT / "benchmark.json", OUT / "gates.json"])
    (OUT / "evaluation.json").write_text(json.dumps({str(p): digest(p) for p in files}, indent=2))
    log(phase="evaluation", status="verified", sha256=digest(OUT / "evaluation.json"))
    print(scores_df[["sharpe", "alpha_pct", "drawdown_pct", "return_pct", "gross_pct", "stress_pct", "ic", "spread_bp", "coverage80", "coverage96"]].round(4).to_string())
    print(contrasts_df[["net_diff_bp", "net_diff_bp_lo", "net_diff_bp_hi", "return_pct_diff", "sharpe_diff", "ic", "spread_bp"]].round(4).to_string())


if __name__ == "__main__":
    targets = sys.argv[1:] if len(sys.argv) > 1 else [a for a in CANDIDATES if (OUT / a / "predictions.json").exists()]
    for arm in targets:
        if arm == "summary":
            continue
        if any(e.get("phase") == "replay" and e.get("arm") == arm and e.get("status") == "finished" for e in events()):
            continue
        replay_arm(arm)
    summarize()
