"""Paired 2026 evaluation, 5-session block intervals and decision-gate audit."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from .h3_data import ARMS, BINARY, DESIGN, FIRST, OUT, checked, digest, events, log, read
from .h3_replay import SOURCE, STOCK, statistics
from .wide_eval import blocks

NEW = ARMS[2:]
CONTROLS = ARMS[:2]
FORECAST_COLS = ["ic", "raw_ic", "direction", "spread_bp", "pinball", "coverage80", "coverage96"]


def gate_status(scores, contrasts):
    """Evaluate predeclared 2026 follow-up gates for each control."""
    out = {}
    for b in CONTROLS:
        out[b] = dict(
            all_seeds_return=all(float(scores.loc[a, "return_pct"]) > float(scores.loc[b, "return_pct"]) for a in NEW),
            all_seeds_sharpe=all(float(scores.loc[a, "sharpe"]) > float(scores.loc[b, "sharpe"]) for a in NEW),
            all_seeds_daily_lo=all(float(contrasts.loc[f"{a}-{b}", "net_diff_bp_lo"]) > 0 for a in NEW),
            mean_daily_lo=float(contrasts.loc[f"Mean-{b}", "net_diff_bp_lo"]) > 0,
        )
    out["technical"] = dict(
        max_beta_ok=bool((scores.loc[list(ARMS), "max_beta"] < 1e-8).all()),
        zero_unresolved=bool((scores.loc[list(ARMS), "unresolved"] == 0).all()),
    )
    out["followup_flag"] = (
        all(out[b]["all_seeds_return"] and out[b]["all_seeds_sharpe"] and out[b]["all_seeds_daily_lo"] for b in CONTROLS)
        and out["technical"]["max_beta_ok"]
        and out["technical"]["zero_unresolved"]
    )
    return out


def summarize():
    src = OUT / "inputs.json"
    checked(src, next(e["inputs"] for e in events() if e["phase"] == "features"))
    info = read(src)
    for name, h in info["files"].items():
        checked(Path(name), h)
    last = info["last"]
    n_days = last - FIRST + 1
    assert n_days == 238

    files = [
        DESIGN,
        src,
        STOCK,
        SOURCE,
        BINARY,
        Path("deepgreen/h3_data.py"),
        Path("deepgreen/h3_predict.py"),
        Path("deepgreen/h3_replay.py"),
        Path(__file__),
    ]

    daily_by_arm = {}
    equity_by_arm = {}
    scores = {}
    spy_ref = None

    for arm in ARMS:
        inf = next(e for e in events() if e["phase"] == "inference" and e["arm"] == arm)
        fin = next(e for e in events() if e["phase"] == "trial" and e.get("status") == "finished" and e["arm"] == arm)
        folder = OUT / arm
        checked(folder / "predictions.json", inf["predictions"])
        checked(folder / "replay.json", fin["replay"])
        checked(folder / "summary.json", fin["summary"])

        rep = read(folder / "replay.json")
        summ = read(folder / "summary.json")
        assert rep["chronology"] is True
        assert rep["binary"] == digest(BINARY)
        assert rep["extension"] == digest(STOCK)
        assert rep["source"] == digest(SOURCE)
        assert summ["max_beta"] < 1e-8
        checked(folder / "stock.txt", rep["stock_input"])
        checked(folder / "stock.out", rep["stock_output"])
        for i, nat in enumerate(rep["native"]):
            checked(folder / f"native-{i}.json", nat["output"])
            files.append(folder / f"native-{i}.json")

        days = pd.read_csv(folder / "daily.csv", index_col="day")
        np.testing.assert_array_equal(days.index, np.arange(FIRST, last + 1))
        assert int((days.matched + days.missing).sum()) == summ["forecasts"]
        assert int(days.matched.sum()) == summ["matched"]
        assert sum(r["decisions"] for r in rep["native"]) == summ["forecasts"]

        eq = pd.read_csv(folder / "equity.csv")
        assert len(eq) == 240 and eq.session.iloc[0] == "2026-01-05" and eq.session.iloc[-1] == "2026-12-16"
        np.testing.assert_allclose(
            [summ["sharpe"], summ["alpha_pct"], summ["drawdown_pct"], summ["return_pct"]],
            statistics(eq.net, eq.spy),
            atol=1e-9,
        )
        if spy_ref is None:
            spy_ref = eq.spy.to_numpy()
        else:
            np.testing.assert_allclose(eq.spy.to_numpy(), spy_ref, atol=1e-12)

        for fname in ("predictions.json", "replay.json", "summary.json", "daily.csv", "equity.csv", "counts.csv", "stock.txt", "stock.out"):
            files.append(folder / fname)

        daily_by_arm[arm] = days[FORECAST_COLS]
        equity_by_arm[arm] = eq
        scores[arm] = summ

    daily_by_arm["Mean"] = sum(daily_by_arm[a] for a in NEW) / len(NEW)
    scores["Mean"] = daily_by_arm["Mean"].mean().to_dict()
    scores_df = pd.DataFrame(scores).T

    mean_eq = pd.DataFrame(
        {
            "net": sum(equity_by_arm[a].net for a in NEW) / len(NEW),
            "gross": sum(equity_by_arm[a].gross for a in NEW) / len(NEW),
        }
    )

    w_sig = blocks(n_days, seed=17)
    w_eq = blocks(len(spy_ref), seed=17)
    contrasts_rows = []
    for a in (*NEW, "Mean"):
        eq_a = mean_eq if a == "Mean" else equity_by_arm[a]
        for b in CONTROLS:
            eq_b = equity_by_arm[b]
            diff_sig = daily_by_arm[a] - daily_by_arm[b]
            assert len(diff_sig) == n_days and np.isfinite(diff_sig.to_numpy()).all()
            boot_sig = w_sig @ diff_sig.values
            row = dict(pair=f"{a}-{b}", **diff_sig.mean().to_dict())
            lo_s, hi_s = np.quantile(boot_sig, [0.025, 0.975], axis=0)
            for col, lo_v, hi_v in zip(FORECAST_COLS, lo_s, hi_s):
                if col in ("ic", "spread_bp"):
                    row[f"{col}_lo"], row[f"{col}_hi"] = float(lo_v), float(hi_v)
            row["pinball_pct"] = 100.0 * row["pinball"] / scores[b]["pinball"]

            net_diff_bp = 1e4 * (eq_a.net.to_numpy() - eq_b.net.to_numpy())
            gross_diff_bp = 1e4 * (eq_a.gross.to_numpy() - eq_b.gross.to_numpy())
            row["net_diff_bp"] = float(net_diff_bp.mean())
            row["net_diff_bp_lo"], row["net_diff_bp_hi"] = map(float, np.quantile(w_eq @ net_diff_bp, [0.025, 0.975]))
            row["gross_diff_bp"] = float(gross_diff_bp.mean())
            row["gross_diff_bp_lo"], row["gross_diff_bp_hi"] = map(float, np.quantile(w_eq @ gross_diff_bp, [0.025, 0.975]))

            for col in ("return_pct", "sharpe", "alpha_pct", "drawdown_pct", "stress_pct"):
                if a == "Mean":
                    row[f"{col}_diff"] = float(np.mean([scores[s][col] - scores[b][col] for s in NEW]))
                else:
                    row[f"{col}_diff"] = float(scores[a][col] - scores[b][col])
            contrasts_rows.append(row)

    contrasts_df = pd.DataFrame(contrasts_rows).set_index("pair")
    spy_stats = statistics(spy_ref, spy_ref)
    benchmark = dict(
        sessions=len(spy_ref),
        start=str(equity_by_arm["V3"].session.iloc[0]),
        end=str(equity_by_arm["V3"].session.iloc[-1]),
        sharpe=float(spy_stats[0]),
        alpha_pct=float(spy_stats[1]),
        drawdown_pct=float(spy_stats[2]),
        return_pct=float(spy_stats[3]),
    )
    gates = gate_status(scores_df, contrasts_df)

    scores_path = OUT / "scores.csv"
    contrasts_path = OUT / "contrasts.csv"
    bench_path = OUT / "benchmark.json"
    gates_path = OUT / "gates.json"
    scores_df.to_csv(scores_path)
    contrasts_df.to_csv(contrasts_path)
    bench_path.write_text(json.dumps(benchmark, indent=2))
    gates_path.write_text(json.dumps(gates, indent=2))
    files.extend([scores_path, contrasts_path, bench_path, gates_path])

    eval_path = OUT / "evaluation.json"
    eval_path.write_text(json.dumps({str(p): digest(p) for p in files}, indent=2))
    log(phase="evaluation", status="verified", sha256=digest(eval_path), followup_flag=gates["followup_flag"])
    print("Benchmark:", benchmark, flush=True)
    print(scores_df[["sharpe", "alpha_pct", "drawdown_pct", "return_pct", "gross_pct", "stress_pct", "stale_pct", "ic", "spread_bp"]].round(4).to_string())
    print(contrasts_df[["net_diff_bp", "net_diff_bp_lo", "net_diff_bp_hi", "return_pct_diff", "sharpe_diff", "ic", "ic_lo", "ic_hi", "spread_bp"]].round(4).to_string())
    print("Gates:", json.dumps(gates, indent=2), flush=True)


if __name__ == "__main__":
    summarize()
