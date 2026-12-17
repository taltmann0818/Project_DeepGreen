"""Allowlisted aggregate W&B publication and report verification for tempus-nextgen-2026."""
import json
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .h3_data import OUT as H3_OUT, read
from .h3_publish import STOCK_EXTRA, STATS, flag
from . import h3_publish
from .h3_replay import SOURCE, STOCK, statistics
from .ng_data import BINARY, DESIGN, OUT, START_CKPT, events, log
from .ng_replay import ALL_ARMS, CANDIDATES, FROZEN_CONTROLS
from .tft_core_wandb import KEYS, PROJECT, TARGET, matches, online
from .track import REVISION
from .wide_control import checked
from .build import digest

TITLE = "Exploratory 2026 NextGen TFT architectures vs Seed 29 and T2-17"



def _group():
    from .build import digest
    return "tempus-nextgen-2026-exploratory-" + digest(DESIGN)[:10]


BASE = OUT
OUT = BASE / "ordered-v1"
IDS = OUT / "wandb-ids.json"
URL = BASE / "report-url.txt"
DESC = dict(
    V3="Frozen v3",
    T217="T2-17",
    E29="Seed 29",
    T13="T13 (E29+ACI)",
    Refit29="Refit 29",
    CFTC29="CFTC 043602",
    T12="T12 (Sharpe)",
    T7T8="T7+T8 (Diff/Scale)",
    T9="T9a (Patch/DCT)",
    T11="T11 (CS-MGA/MoE)",
    NextGen="NextGen (T7T8+T11)",
)


def table(name):
    return pd.read_csv(OUT / f"{name}.csv", index_col=0)


def equity(arm):
    folder = H3_OUT / arm if arm in FROZEN_CONTROLS else OUT / arm
    return pd.read_csv(folder / "equity.csv")


def correction():
    trial = next(e for e in reversed(events()) if e["phase"] == "trial"
                 and e.get("correction") == OUT.name and e["status"] == "finished")
    checked(OUT/"manifest.json", trial["manifest"])
    for p,h in read(OUT/"manifest.json").items():
        checked(Path(p), h)
    checked(BASE/"evaluation.json",trial["source_evaluation"])
    checked(OUT/"evaluation.json",trial["evaluation"])
    return trial


def payloads():
    trial = correction()
    for p, h in read(OUT / "evaluation.json").items():
        checked(Path(p), h)
    inputs = read(OUT / "inputs.json")
    h3_inputs = read(H3_OUT / "inputs.json")
    scores = table("scores")
    contrasts = table("contrasts")
    benchmark = read(OUT / "benchmark.json")
    output = {}

    for a in CANDIDATES:
        if a not in scores.index:
            continue
        folder = OUT / a
        meta = read(folder / "metrics.json")
        rep = read(folder / "replay.json")
        summ = read(folder / "summary.json")
        assert rep["chronology"] is True
        cfg = dict(
            study="tempus-nextgen-2026",
            arm=a,
            seed=29,
            fold="2024-2025-to-2026",
            evaluation="exploratory",
            source="local-sip-plus-cftc-043602",
            reconstructed=True,
            locked_access=True,
            holdout_released=True,
            point_in_time_verified=False,
            binary_sha256=digest(BINARY),
            extension_sha256=rep["extension"],
            stock_source_sha256=rep["source"],
            rust_revision=REVISION,
            replay_sha256=digest(folder / "replay.json"),
            summary_sha256=digest(folder / "summary.json"),
            design_sha256=digest(DESIGN),
            dataset_sha256=h3_inputs["files"]["data/sip-20261215/snapshot/ohlcv.parquet"],
            cftc_sha256=inputs["cftc_json"],
            evaluation_sha256=trial["evaluation" if a=="NextGen" else "source_evaluation"],
            train_cutoff="2022-12-20" if a == "T13" else "2025-05-30",
            val_cutoff="2025-12-10",
            warm_start_sha256=digest(START_CKPT),
            checkpoint_sha256=meta["checkpoint"],
            onnx_sha256=meta["onnx"],
            launch_cents=0,
            benchmark="SPY (2026-01-05 open to close, then close to close through 2026-12-16)",
            daily_risk_free=0.0,
            annualization=252,
            horizon_sessions=3,
            portfolio="3-sleeve staggered beta-neutral top/bottom fifth with SPY hedge",
            stock_one_way_cost_bp=5,
            short_borrow_annual_pct=3.0,
            decision_start="2026-01-02",
            decision_end="2026-12-11",
            stock_start=benchmark["start"],
            stock_end=benchmark["end"],
            option_ledger="no verified events or quotes",
        )
        if a != "T13":
            cfg["parameters"] = int(meta["parameters"])
        if a == "NextGen":
            cfg.update(correction=meta["correction"], parent_run=read(BASE/"wandb-ids.json")[a],
                       correction_worker_sha256=trial["worker"], protocol_sha256=trial["protocol"],
                       val_cutoff=trial["validation_last_session"], refit=False,
                       learning_curves="original fit before output correction")
        metrics = {f"signal/{label}": float(scores.loc[a, k]) for k, label in KEYS.items() if k in scores.columns}
        metrics.update({f"stock/{k}": float(scores.loc[a, k]) for k in STATS + STOCK_EXTRA})
        metrics.update({
            "signal/crossings": int(summ["crossed"]),
            "sample/decisions": int(summ["forecasts"]),
            "sample/dates": 238,
            "sample/equity_sessions": int(benchmark["sessions"]),
            "sample/matched": int(summ["matched"]),
            "sample/tickers": int(summ["tickers"]),
            "native/chronology_passed": 1,
            "native/capped_fills": 0,
            "native/uncapped_fills": 0,
            "native/quarantined": 0,
            "native/review_rejections": int(summ["forecasts"]),
        })
        if a != "T13":
            metrics["selection/epoch"] = int(meta["best_epoch"])
            metrics["train/seconds"] = float(meta["seconds"])
            metrics["audit/max_error"] = float(meta["max_error"])
            metrics["audit/flips"] = int(meta["flips"])
            metrics["audit/prefix_error"] = float(meta["prefix_error"])
            for k in ("ic", "spread_bp", "sharpe_proxy", "pinball", "coverage80", "coverage96", "score"):
                metrics[f"val2025/{k}"] = float(meta["best_val"][k])
        else:
            metrics["selection/gamma"] = float(meta["gamma"])
            metrics["selection/c_cal"] = float(meta["c_cal"])
        if a == "NextGen":
            audit = list(read(OUT/"four-date-audit.json")[a].values())
            metrics["audit/max_error"] = max(row["error"] for row in audit)
            metrics["audit/max_permutation_error"] = max(row["permutation"] for row in audit)
            metrics["val2025/crossings"] = meta["validation"]["crossed"]
            metrics["val2025/corrected"] = meta["validation"]["corrected"]
            metrics["signal/corrected"] = meta["corrected"]

        for b in ("E29", "Refit29", "T217"):
            if f"{a}-{b}" not in contrasts.index:
                continue
            row = contrasts.loc[f"{a}-{b}"]
            for key in (
                "net_diff_bp", "net_diff_bp_lo", "net_diff_bp_hi",
                "return_pct_diff", "sharpe_diff", "alpha_pct_diff", "drawdown_pct_diff",
                "ic", "ic_lo", "ic_hi", "spread_bp", "spread_bp_lo", "spread_bp_hi", "pinball_pct",
            ):
                metrics[f"vs_{b}/{key}"] = float(row[key])

        frame = equity(a)
        np.testing.assert_allclose(statistics(frame.net, frame.spy), scores.loc[a, STATS], atol=1e-9)
        spy_nav = (1.0 + frame.spy).cumprod()
        peaks = frame.nav.cummax().clip(lower=1.0)
        hist = []
        if (folder / "curves.jsonl").exists():
            for c in [json.loads(s) for s in (folder / "curves.jsonl").read_text().splitlines()]:
                hist.append(
                    dict(
                        epoch=int(c["epoch"]),
                        val_ic=float(c["ic"]),
                        val_sharpe_proxy=float(c["sharpe_proxy"]),
                        val_pinball_bp=float(c["pinball"] * 1e4),
                        train_pinball_bp=float(c["train_pinball_bp"]),
                    )
                )
        hist.extend(
            dict(
                calendar_day=int((pd.Timestamp(r.session) - pd.Timestamp(benchmark["start"])).days),
                stock_nav=float(r.nav),
                gross_nav=float(r.gross_nav),
                stress_nav=float(r.stress_nav),
                stale_nav=float(r.stale_nav),
                stock_drawdown_pct=float(100.0 * (1.0 - r.nav / pk)),
                daily_net_bp=float(1e4 * r.net),
                spy_cum_nav=float(sn),
            )
            for r, pk, sn in zip(frame.itertuples(), peaks, spy_nav)
        )
        assert all(math.isfinite(v) for row in [metrics, *hist] for v in row.values())
        output[a] = (cfg, metrics, hist)
    return output


def upload(payload):
    wandb = online()
    grp = _group()
    original = read(BASE/"wandb-ids.json")
    corrected = dict(original, NextGen=correction()["run_id"])
    if not IDS.exists():
        with IDS.open("x") as f:
            json.dump(corrected, f, indent=2)
    ids = json.loads(IDS.read_bytes())
    assert ids == corrected
    uploaded = {e["run_id"] for e in events() if e["phase"] == "publication" and e.get("status") == "uploaded"}
    if uploaded.issuperset(ids.values()):
        return
    remote = {r.id: r for r in wandb.Api(timeout=45).runs(PROJECT, filters={"group": grp})}
    if set(remote) - set(ids.values()) - set(original.values()):
        raise ValueError("Unexpected runs")
    for arm, (cfg, metrics, hist) in payload.items():
        rid = ids[arm]
        if rid in uploaded:
            continue
        assert arm == "NextGen" and rid not in original.values()
        if rid in remote:
            assert remote[rid].state == "finished"
            continue
        settings = wandb.Settings(
            disable_git=True, disable_code=True, disable_job_creation=True,
            x_disable_meta=True, x_disable_stats=True, x_disable_machine_info=True,
            console="off", silent=True,
        )
        fields = dict(
            phase="publication", arm=arm, seed=29, run_id=rid, group=grp,
            checkpoint_sha256=cfg["checkpoint_sha256"], replay=cfg["replay_sha256"],
        )
        try:
            with wandb.init(
                **TARGET, id=rid, resume="never", name=f"NextGen 2026 | {DESC[arm]} | ordered | exploratory",
                group=grp, job_type="local-exploratory-2026-nextgen", config=cfg, save_code=False,
                tags=["exploratory", "nextgen", "h3", "beta-neutral", "reconstructed"], settings=settings,
            ) as job:
                assert job.id == rid and job.entity == TARGET["entity"] and job.project == TARGET["project"]
                for item in hist:
                    job.log(item)
                job.log(metrics)
                url = job.url
            log(**fields, status="uploaded", url=url, failure=None)
            print(arm, url, flush=True)
        except BaseException as e:
            log(**fields, status="failed", failure=type(e).__name__)
            raise


def readback(payload):
    wandb = online()
    grp = _group()
    ids = json.loads(IDS.read_bytes())
    api = wandb.Api(timeout=45)
    assert set(payload) == set(ids) == set(CANDIDATES)
    frozen = h3_publish.payloads()
    result = h3_publish.readback({a:frozen[a] for a in FROZEN_CONTROLS})
    for arm, (cfg, metrics, hist) in payload.items():
        for i in range(24):
            # Api.run caches the first response, including an incomplete upload.
            client = api if i == 0 else wandb.Api(timeout=45)
            r = client.run(f"{PROJECT}/{ids[arm]}")
            if r.state == "finished" and "signal/mean_ic" in r.summary_metrics and "stock/sharpe" in r.summary_metrics:
                rows = [item for item in r.scan_history(use_cache=False) if item.get("calendar_day") is not None or item.get("epoch") is not None]
                if len(rows) == len(hist):
                    break
            time.sleep(4)
        else:
            raise ValueError(f"Incomplete upload of {arm}")
        assert r.id == ids[arm] and r.group == grp and r.entity == TARGET["entity"] and r.project == TARGET["project"]
        for actual, expected in [(r.config, cfg), (r.summary_metrics, metrics), *zip(rows, hist, strict=True)]:
            for k, v in expected.items():
                if not matches(actual.get(k), v):
                    raise ValueError(f"{arm} readback mismatch on {k}: {actual.get(k)} != {v}")
        result[arm] = r
        print("verified", arm, r.id, len(rows), flush=True)
    for a, run in result.items():
        old = a in FROZEN_CONTROLS
        ledger = h3_publish.events() if old else events()
        entry = next(e for e in ledger if e["phase"] == "publication" and e["status"] == "uploaded" and e["run_id"] == run.id)
        assert entry["arm"] == a and entry["seed"] == run.config["seed"] and entry["group"] == run.group
        assert entry["checkpoint_sha256"] == run.config["checkpoint_sha256"]
        assert entry["replay"] == run.config["replay_sha256"] == digest((H3_OUT if old else OUT)/a/"replay.json")
        if old:
            assert entry["training_cutoff"] == run.config["train_cutoff"]
        np.testing.assert_allclose([run.summary_metrics["stock/"+k] for k in STATS], table("scores").loc[a, STATS], rtol=1e-6)
    return result


TRAINED = tuple(a for a in CANDIDATES if a != "T13")
CONTROLS = ("E29", "Refit29", "T217")
QUESTION = "Did combining T7T8 and T11 improve Seed 29?"


def study_notes():
    s = table("scores")
    d = table("contrasts")
    b = read(OUT/"benchmark.json")
    r = s.loc["NextGen"]
    val = read(OUT/"validation-audit.json")
    parity = read(OUT/"four-date-audit.json")
    correction()
    for a in TRAINED:
        rows = parity[a]
        assert set(rows) == {"2381","2514","2628","2751"}
        assert all(x["flips"] == x["prefix"] == 0 and max(x.values()) <= 1e-5 for x in rows.values())
    assert not any(x["winner"] for x in read(OUT/"gates.json").values())
    assert all(s.loc[a,"max_beta"] < 1e-8 for a in ALL_ARMS)
    assert val["NextGen"]["crossed"] == r.crossed == 0
    return dict(
        decision=f"Yes on this path. Keep the controls. NextGen had the highest annualized net Sharpe ({r.sharpe:+.2f}) and earned {r.return_pct:+.2f}% after costs. T7T8 earned {s.loc['T7T8','return_pct']:+.2f}% and T11 earned {s.loc['T11','return_pct']:+.2f}%. No candidate met every requirement for review.",
        evidence=f"Compared with frozen Seed 29, NextGen gained {d.loc['NextGen-E29','return_pct_diff']:.2f} percentage points. Its mean advantage was {d.loc['NextGen-E29','net_diff_bp']:+.2f} bp/day. The 95% interval included zero against each control. Doubling fees cut the return to {r.stress_pct:+.2f}%. Charging a full loss on {r.unresolved:,.0f} unresolved marks instead took it to {r.stale_pct:+.2f}%.",
        sample=f"From Jan 2 to Dec 11, 2026, each model made {r.forecasts:,.0f} decisions across {r.tickers:,.0f} eligible stocks on 238 dates. Three-session outcomes matched {r.matched:,.0f} forecasts. We kept the {r.forecasts-r.matched:,.0f} decisions without labels in the simulation.",
        context="The team chose T7T8 plus T11 after seeing 2026 results and omitted T9 and T12. The 126 previously held-out sessions were already open. One seed and one reused year cannot establish a repeatable gain or isolate the effect of CFTC positioning.",
        future="The original selection skipped the ordering test. Standalone T7T8 still fails it. Freeze the corrected model and require positive lower bounds on unseen dates with archived releases, executable quotes and borrow evidence.",
        budget="The correction used local CPU start 11 of 12. We resumed summary generation after a file interruption and verified it against the original worker. Paid launch cost was $0. Eight candidates completed and all 23 planned pairs are available. Two earlier starts share ID 891f72b-NextGen with no completed result. The corrected run replaces 20b95c66 in every comparison.",
        stock="The Rust stock simulation invests one third of prior NAV at each next open for three sessions. It buys the top fifth and shorts the bottom fifth in equal amounts within each side. It resets the SPY hedge each open using prior 60-session betas. Missing opens are skipped and the remaining legs and hedge are rescaled. Missing marks retain prior values.",
        costs="Trading costs are 5 bp each way without netting across sleeves, plus 3% annual short borrow. Fee stress doubles trading costs to 10 bp. Mark stress separately charges the full unresolved position value. Exposure is mean gross exposure including SPY. Fees and borrow are daily means in bp of NAV.",
        benchmark=f"Matched SPY returned {b['return_pct']:+.2f}% (Sharpe {b['sharpe']:+.2f}, maximum drawdown {b['drawdown_pct']:.2f}%). The 240 daily returns run from open to close on Jan 5, then close to close through Dec 16, 2026. Initial NAV is 1 including idle cash. The risk-free rate is zero.",
        risk="Annualized Sharpe uses the daily mean divided by sample standard deviation times the square root of 252. Annual Jensen alpha is 25,200 times the daily OLS intercept against SPY. Drawdown measures the largest decline from a running peak. Net return compounds daily returns after costs.",
        native="The pinned Rust app ran 15 adaptive batches per model with --no-env, --backtest-verify and --backtest. Slot 5 matched models.candidate with slots 0-4 empty. All chronology checks passed with zero quarantines. Each capped ($500) and uncapped ($100,000) book rejected all decisions for missing review evidence.",
        unavailable="Neither book had a fill. Verified events and option quotes were missing. Native net cents, costs, returns, alpha, Sharpe, drawdown, pooled comparisons and concentration are unavailable. All trading performance here comes from the separate stock simulation.",
        forecast="At the XNYS close plus 60 seconds, the score removes cross-sectional beta exposure from the three-session median and divides by forecast volatility. RankIC compares score ranks with stock log returns less beta times SPY log return. Spread is the equal-weight top minus bottom fifth of matched residuals in bp.",
        coverage="Raw IC uses unadjusted medians. Sign accuracy excludes flat outcomes. Pinball loss and interval coverage average all three horizons by date. Crossings count forecasts with any reversed quantile. A forecast spread measures separation between stocks before trading costs.",
        uncertainty="Each interval uses 10,000 paired draws of five-session moving blocks (seed 17). Returns use 240 marks and forecast differences use 238 dates. The 95% bounds are per comparison with no adjustment for model search.",
        gates="Each candidate needs positive net return and Sharpe and must beat all three controls on both. E29 and T2-17 also require a positive lower 95% bound on daily net improvement. Refit29 has no self-test. Every model passed the target beta limit of 1e-8 and native chronology.",
        train="Seven seed 29 fits started from E29 on 1,284,118 rows across 354 dates from Jan 2, 2024 to May 30, 2025. Five purge and ten embargo sessions separated each split. Validation indices 2381-2498 cover Jun 24 to Dec 9, 2025 (118 dates). The design and original runs listed Dec 10 as the cutoff.",
        selection="Original curves show the fit before correction. Selection used RankIC plus 0.25 times a Sharpe proxy after 10 bp, with a 105% initial loss cap. NextGen peaked at epoch 3. The proxy fell to -0.18 in epoch 4 despite lower loss. T12 used tail weights. Reported epoch 3 metrics include the correction.",
        monotone=f"With epoch 3 weights fixed, NextGen now orders the quantiles outward from the median. Crossings fell from 51 to zero in {val['NextGen']['total']:,} validation forecasts and from 127 to zero in {r.forecasts:,.0f} replay forecasts. All medians and previously ordered rows stayed fixed. The Rust replay reproduced the original stock signals and daily equity exactly.",
        model="NextGen combines differential attention, arcsinh inputs, static scales and volatility weighting with cross-stock attention and a four-expert router. The router includes ATR and additional CFTC features alongside the specified regime inputs. T13 calibrated frozen E29 without refitting (gamma 0.005, scale 0.7279).",
        audit="All seven trained ONNX exports passed at sessions 2381, 2514, 2628 and 2751. Maximum absolute error stayed below 1e-5 with zero H3 median reversals beyond the 1e-7 tie tolerance. Truncated prefixes matched exactly. T11 and NextGen also passed permutation checks. T13 had no new export.",
        limits="SIP split adjustments and annual issuer mappings are retrospective. CFTC 043602 uses reconstructed availability on the following Monday at 09:30 ET. Actual receipts, market impact, dividends and borrow availability remain unverified. The stock ledger models execution at bar prices.",
    )


def curves(a):
    return [json.loads(x) for x in (OUT/a/"curves.jsonl").read_text().splitlines()]


def concentration(a):
    returns = equity(a).net
    return 100 * returns.nlargest(5).sum() / returns[returns>0].sum()


def interval(r, key, n=2):
    return f"{r[key]:+.{n}f} [{r[key+'_lo']:+.{n}f}, {r[key+'_hi']:+.{n}f}]"


def narrative(runs):
    import wandb_workspaces.reports.v2 as wr
    from wandb_workspaces import expr

    s = table("scores")
    d = table("contrasts")
    g = read(OUT / "gates.json")
    ordered_arms = [a for a in ALL_ARMS if a in s.index]
    cand_arms = [a for a in CANDIDATES if a in s.index]
    blocks = []

    def text(*lines):
        blocks.extend(wr.P(line) for line in lines)

    def grid(arms, title, items, x=None):
        scope = wr.Runset(**TARGET, name=title, filters=[expr.Metric("name").isin([runs[a].id for a in arms])])
        panels = []
        for i, (label, key) in enumerate(items):
            place = wr.Layout((i % 2) * 12, (i // 2) * 6, 12, 6)
            if x:
                p = wr.LinePlot(title=label, x=x, y=[key], smoothing_factor=0, title_x="Calendar days since 2026-01-05" if x == "calendar_day" else "Epoch", title_y=label, layout=place)
            else:
                p = wr.BarPlot(title=label, metrics=[key], orientation="v", layout=place)
            panels.append(p)
        blocks.append(wr.PanelGrid(runsets=[scope], panels=panels))

    n = study_notes()
    blocks.append(wr.H2(QUESTION))
    text(n["decision"], n["evidence"], n["monotone"], n["context"], n["sample"], n["budget"])
    blocks.append(wr.H2("Stock returns after fees and borrow"))
    text(n["stock"], n["costs"], n["benchmark"], n["risk"])
    grid(ordered_arms, "2026 Portfolio risk and return", [("Annualized Sharpe", "stock/sharpe"), ("Annualized Jensen alpha (%)", "stock/alpha_pct"), ("Maximum drawdown (%)", "stock/drawdown_pct"), ("Cumulative net return (%)", "stock/return_pct")])
    grid(ordered_arms, "2026 Net NAV and drawdown", [("Net NAV from 1.0", "stock_nav"), ("Stressed NAV (10 bp)", "stress_nav"), ("Drawdown (%)", "stock_drawdown_pct"), ("Matched SPY NAV", "spy_cum_nav")], "calendar_day")
    for a in ordered_arms:
        r = s.loc[a]
        text(f"{DESC[a]} | Sharpe {r.sharpe:+.2f}, alpha {r.alpha_pct:+.2f}%, max drawdown {r.drawdown_pct:.2f}%, net {r.return_pct:+.2f}%, gross {r.gross_pct:+.2f}%, fee stress {r.stress_pct:+.2f}%, mark stress {r.stale_pct:+.2f}%. "
             f"Daily fees {r.fees_bp:.2f} bp, borrow {r.borrow_bp:.2f} bp, exposure {r.gross_exposure:.2%}, max absolute target beta {r.max_beta:.2e}. "
             f"Long/short entries {r.long_slots:,.0f}/{r.short_slots:,.0f}, omitted entries {r.omitted:.0f}, unresolved {r.unresolved:.0f}. Five best days accounted for {concentration(a):.1f}% of summed positive daily returns.")
    blocks.append(wr.H2("Native options replay"))
    text(n["native"], n["unavailable"])
    blocks.append(wr.H2("Three-session forecasts"))
    text(n["forecast"], n["coverage"])
    grid(ordered_arms, "2026 H3 forecast quality", [("Daily RankIC", "signal/mean_ic"), ("H3 quintile spread (bp)", "signal/mean_spread_bps"), ("80% coverage (fraction)", "signal/coverage80"), ("96% coverage (fraction)", "signal/coverage96")])
    for a in ordered_arms:
        r = s.loc[a]
        text(f"{DESC[a]} | RankIC {r.ic:+.5f}, spread {r.spread_bp:+.2f} bp, 80% and 96% coverage {r.coverage80:.1%} and {r.coverage96:.1%}, {r.crossed:.0f} crossings.")
    blocks.append(wr.H2("How much did each candidate improve?"))
    text(n["uncertainty"], n["gates"])
    grid(cand_arms, "2026 Paired net differences vs controls", [("Daily net diff vs E29 (bp)", "vs_E29/net_diff_bp"), ("Daily net diff vs Refit29 (bp)", "vs_Refit29/net_diff_bp"), ("Daily net diff vs T2-17 (bp)", "vs_T217/net_diff_bp"), ("H3 IC diff vs E29", "vs_E29/ic")])
    for a in cand_arms:
        ga = g[a]
        text(f"{a} | Positive Sharpe {flag(ga['positive_sharpe'])}, positive return {flag(ga['positive_return'])}, overall {flag(ga['winner'])}.")
        for c in CONTROLS:
            if a == c:
                continue
            r = d.loc[f"{a}-{c}"]
            text(f"{a} vs {c} | {flag(ga['beats_'+c.lower()])} | Net {interval(r,'net_diff_bp')} bp/day, return {r.return_pct_diff:+.2f} pp, Sharpe {r.sharpe_diff:+.2f}. RankIC {interval(r,'ic',4)}, spread {interval(r,'spread_bp')} bp.")
    blocks.append(wr.H2("Checkpoint selection and validation"))
    text(n["train"], n["model"], n["selection"])
    grid(TRAINED, "2025 validation curves", [("Validation RankIC", "val_ic"), ("Validation Sharpe proxy", "val_sharpe_proxy"), ("Validation pinball (bp)", "val_pinball_bp"), ("Train pinball (bp)", "train_pinball_bp")], "epoch")
    for a in TRAINED:
        m = read(OUT/a/"metrics.json")
        v = m["best_val"]
        text(f"{a} | Epoch {m['best_epoch']} of {len(curves(a))}, score {v['score']:+.4f}, validation loss {v['pinball']*1e4:.2f} bp, cap {m['start_val']['pinball']*10500:.2f} bp.")
    text(n["audit"], n["limits"], n["future"])
    blocks.append(wr.H2("Run provenance"))
    for a in ordered_arms:
        blocks.append(wr.P([wr.Link(text=f"{DESC[a]} / {runs[a].id}", url=runs[a].url)]))
        cfg = runs[a].config
        text(f"Seed {cfg['seed']} | Training cutoff {cfg['train_cutoff']} | Checkpoint {cfg['checkpoint_sha256'][:16]} | Replay {cfg['replay_sha256'][:16]}")
    text(f"Rust {REVISION} | Binary SHA-256 {digest(BINARY)}", f"Design SHA-256 {digest(DESIGN)}",
         f"Evaluation SHA-256 {digest(OUT/'evaluation.json')}")
    return blocks


def signature(saved):
    from wandb_workspaces.reports import v2 as wr
    def key(v): return getattr(v, "name", v)
    def text_parts(v):
        if isinstance(v, list): return tuple(x for z in v for x in text_parts(z))
        if isinstance(v, wr.Link): return ((v.text, v.url),)
        return (str(v),) if v else ()
    def sig(items):
        out = []
        for b in items:
            if isinstance(b, wr.PanelGrid):
                assert len(b.runsets) == 1
                rs = b.runsets[0]
                ps = [("line", p.title, key(p.x), *[key(k) for k in p.y]) if isinstance(p, wr.LinePlot) else ("bar", p.title, *[key(k) for k in p.metrics]) for p in b.panels]
                out.append((rs.entity, rs.project, str(rs.filters), ps))
            elif isinstance(b, (wr.P, wr.H2)) and b.text:
                out.append((type(b).__name__, text_parts(b.text)))
        return out
    assert saved.title == TITLE and saved.entity == TARGET["entity"] and saved.project == TARGET["project"]
    return sig(saved.blocks)


def verify_blocks(saved, blocks):
    from types import SimpleNamespace
    a = signature(saved)
    b = signature(SimpleNamespace(**TARGET, title=TITLE, blocks=blocks))
    if a != b:
        raise ValueError(f"Report readback differs: {len(a)} vs {len(b)}")
    return a


def publish():
    from .build import digest
    from wandb_workspaces.reports import v2 as wr

    url = URL.read_text().strip()
    assert url.endswith("--VmlldzoxODQ1MzEzMg==")
    payload = payloads()
    upload(payload)
    runs = readback(payload)
    blocks = narrative(runs)
    report = wr.Report.from_url(url)
    current = json.loads(json.dumps(signature(report)))
    if current == read(OUT/"original-report.json"):
        report.blocks = blocks
        report.description = "Corrected T7T8 + T11 quantiles and repeated 2026 exploratory stock and options replays."
        report.save(draft=False)
        assert report.url.split("--")[-1] == url.split("--")[-1]
    else:
        verify_blocks(report, blocks)
    saved = wr.Report.from_url(url)
    verified = verify_blocks(saved, blocks)
    path = OUT / "verified-report.json"
    path.write_text(json.dumps(verified, indent=2))
    log(phase="report", status="verified", correction=OUT.name, report_url=url,
        report_sha256=digest(path), run_ids={a:r.id for a,r in runs.items()})
    print("Verified", url, flush=True)


if __name__ == "__main__":
    publish()
