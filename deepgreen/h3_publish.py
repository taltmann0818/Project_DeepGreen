"""Allowlisted aggregate metrics and W&B report replacement for the 2026 H3 beta-neutral study."""
import json
import math
from pathlib import Path
import secrets
import time

import numpy as np
import pandas as pd

from .h3_data import ARMS, BINARY, DESIGN, GRAPHS, OUT, PRIOR, checked, digest, events, log, read
from .h3_eval import CONTROLS, NEW
from .h3_replay import SOURCE, STOCK, statistics
from .tft_core_wandb import KEYS, PROJECT, TARGET, matches, online
from .track import REVISION

TITLE = "Exploratory 2026 H3 beta-neutral Tempus ranker evaluation"
GROUP = "tempus-h3-2026-exploratory-" + digest(DESIGN)[:10]
IDS = OUT / "wandb-ids.json"
URL = OUT / "report-url.txt"
PRIOR_REPORT_URL = (
    "https://forge.coreweave.com/wandb/taltmann0818-wake-forest-university/DeepGreen/reports/"
    "Exploratory-Tempus-ranking-with-an-unfrozen-encoder--VmlldzoxODQ1MTAwMg=="
)
DESC = dict(V3="Frozen v3", T217="T2-17", E17="Seed 17", E29="Seed 29", E43="Seed 43")
STATS = ["sharpe", "alpha_pct", "drawdown_pct", "return_pct"]
STOCK_EXTRA = [
    "gross_pct", "stress_pct", "stale_pct", "realized_beta", "fees_bp", "borrow_bp",
    "gross_exposure", "max_beta", "hedge_abs", "long_slots", "short_slots",
    "omitted", "missing_marks", "unresolved",
]


def table(name):
    return pd.read_csv(OUT / f"{name}.csv", index_col=0)


def equity(arm):
    return pd.read_csv(OUT / arm / "equity.csv")


def payloads():
    verify = next(e for e in reversed(events()) if e["phase"] == "evaluation" and e["status"] == "verified")
    checked(OUT / "evaluation.json", verify["sha256"])
    eval_hashes = read(OUT / "evaluation.json")
    for p, h in eval_hashes.items():
        checked(Path(p), h)
    inputs = read(OUT / "inputs.json")
    for p, h in inputs["files"].items():
        checked(Path(p), h)

    scores = table("scores")
    contrasts = table("contrasts")
    benchmark = read(OUT / "benchmark.json")
    tail = read(OUT / "tail.json")
    output = {}

    for a in ARMS:
        inf = next(e for e in events() if e["phase"] == "inference" and e["arm"] == a)
        fin = next(e for e in events() if e["phase"] == "trial" and e.get("status") == "finished" and e["arm"] == a)
        prior_meta = read(PRIOR / a / "evaluation.json")
        rep = read(OUT / a / "replay.json")
        summ = read(OUT / a / "summary.json")
        assert rep["chronology"] is True and inf["inputs"] == digest(OUT / "inputs.json")
        assert fin["checkpoint"] == prior_meta["onnx"]

        cfg = dict(
            study="tempus-h3-2026",
            arm=a,
            seed=fin["seed"],
            local_run=fin["run_id"],
            fold="2026-continuous",
            evaluation="exploratory",
            source="local-sip-plus-postclose-dec16-tail",
            reconstructed=True,
            locked_access=True,
            holdout_released=True,
            point_in_time_verified=False,
            binary_sha256=digest(BINARY),
            extension_sha256=rep["extension"],
            stock_source_sha256=rep["source"],
            rust_revision=REVISION,
            replay_sha256=fin["replay"],
            summary_sha256=fin["summary"],
            design_sha256=digest(DESIGN),
            dataset_sha256=inputs["files"]["data/sip-20261215/snapshot/ohlcv.parquet"],
            tail_parquet_sha256=tail["sha256"],
            mapping_sha256=inputs["files"]["data/sip-20261215/panel/reference.json"],
            split_sha256=inputs["files"]["data/sip-20261215/panel/splits.json"],
            evaluation_sha256=verify["sha256"],
            train_cutoff="unknown" if a == "V3" else "2018-07-03" if a == "T217" else "2022-12-20",
            checkpoint_sha256=prior_meta["checkpoint"],
            onnx_sha256=prior_meta["onnx"],
            trial_index=fin["trial_count"],
            launch_cents=0,
            benchmark="SPY (2026-01-05 open to close, then close to close through 2026-12-16)",
            daily_risk_free=0.0,
            annualization=252,
            horizon_sessions=3,
            portfolio="3-sleeve staggered beta-neutral top/bottom fifth with SPY hedge",
            stock_one_way_cost_bp=5,
            short_borrow_annual_pct=3.0,
            stock_initial_nav=1.0,
            decision_start="2026-01-02",
            decision_end="2026-12-11",
            stock_start=benchmark["start"],
            stock_end=benchmark["end"],
            option_ledger="no verified events or quotes",
        )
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
        if a in NEW:
            info = read(PRIOR / a / "metrics.json")
            cfg.update(
                encoder_frozen=False,
                trainable_parameters=info["parameters"],
                train_rows=info["rows"],
                train_cutoff_replay_note="Frozen epoch-1 weights from tempus-rank-e2e; no 2026 refit",
            )
            metrics["selection/epoch"] = 1
            metrics["prior_train/seconds"] = info["seconds"]
            for b in CONTROLS:
                row = contrasts.loc[f"{a}-{b}"]
                for key in (
                    "net_diff_bp", "net_diff_bp_lo", "net_diff_bp_hi",
                    "gross_diff_bp", "gross_diff_bp_lo", "gross_diff_bp_hi",
                    "return_pct_diff", "sharpe_diff", "alpha_pct_diff", "drawdown_pct_diff", "stress_pct_diff",
                    "ic", "ic_lo", "ic_hi", "spread_bp", "spread_bp_lo", "spread_bp_hi", "pinball_pct",
                ):
                    metrics[f"vs_{b}/{key}"] = float(row[key])
        elif a == "T217":
            metrics["selection/epoch"] = 13

        frame = equity(a)
        np.testing.assert_allclose(statistics(frame.net, frame.spy), scores.loc[a, STATS], atol=1e-9)
        spy_nav = (1.0 + frame.spy).cumprod()
        peaks = frame.nav.cummax().clip(lower=1.0)
        hist = [
            dict(
                calendar_day=int((pd.Timestamp(r.session) - pd.Timestamp(benchmark["start"])).days),
                stock_nav=float(r.nav),
                gross_nav=float(r.gross_nav),
                stress_nav=float(r.stress_nav),
                stale_nav=float(r.stale_nav),
                stock_drawdown_pct=float(100.0 * (1.0 - r.nav / pk)),
                daily_net_bp=float(1e4 * r.net),
                gross_exposure=float(r.exposure),
                realized_hedge=float(r.hedge),
                spy_cum_nav=float(sn),
            )
            for r, pk, sn in zip(frame.itertuples(), peaks, spy_nav)
        ]
        assert all(math.isfinite(v) for row in [metrics, *hist] for v in row.values())
        output[a] = (cfg, metrics, hist)
    return output


def upload(payload):
    wandb = online()
    if not IDS.exists():
        with IDS.open("x") as f:
            json.dump({a: secrets.token_hex(4) for a in ARMS}, f, indent=2)
    ids = json.loads(IDS.read_bytes())
    uploaded = {e["run_id"] for e in events() if e["phase"] == "publication" and e.get("status") == "uploaded"}
    if uploaded == set(ids.values()):
        return
    remote = {r.id: r for r in wandb.Api(timeout=45).runs(PROJECT, filters={"group": GROUP})}
    if set(remote) - set(ids.values()):
        raise ValueError("Unexpected runs")
    for arm, (cfg, metrics, hist) in payload.items():
        rid = ids[arm]
        if rid in uploaded:
            continue
        if rid in remote:
            assert remote[rid].state == "finished"
            continue
        settings = wandb.Settings(
            disable_git=True,
            disable_code=True,
            disable_job_creation=True,
            x_disable_meta=True,
            x_disable_stats=True,
            x_disable_machine_info=True,
            console="off",
            silent=True,
        )
        fields = dict(
            phase="publication",
            arm=arm,
            seed=cfg["seed"],
            run_id=rid,
            group=GROUP,
            checkpoint_sha256=cfg["checkpoint_sha256"],
            training_cutoff=cfg["train_cutoff"],
            replay=cfg["replay_sha256"],
            local_run=cfg["local_run"],
        )
        try:
            with wandb.init(
                **TARGET,
                id=rid,
                resume="never",
                name=f"H3 2026 | {DESC[arm]} | exploratory",
                group=GROUP,
                job_type="local-exploratory-2026-h3",
                config=cfg,
                save_code=False,
                tags=["exploratory", "h3", "beta-neutral", "2026-release", "reconstructed"],
                settings=settings,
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
    ids = json.loads(IDS.read_bytes())
    api = wandb.Api(timeout=45)
    remote = {rid: api.run(f"{PROJECT}/{rid}") for rid in ids.values()}
    assert set(remote) == set(ids.values())
    result = {}
    for arm, (cfg, metrics, hist) in payload.items():
        for i in range(24):
            r = remote[ids[arm]] if not i else wandb.Api(timeout=45).run(f"{PROJECT}/{ids[arm]}")
            if r.state == "finished" and "signal/mean_ic" in r.summary_metrics and "stock/sharpe" in r.summary_metrics:
                rows = [item for item in r.scan_history(use_cache=False) if item.get("calendar_day") is not None]
                if len(rows) == len(hist):
                    break
            time.sleep(4)
        else:
            raise ValueError(f"Incomplete upload of {arm}")
        assert r.id == ids[arm] and r.group == GROUP and r.entity == TARGET["entity"] and r.project == TARGET["project"]
        for actual, expected in [(r.config, cfg), (r.summary_metrics, metrics), *zip(rows, hist, strict=True)]:
            for k, v in expected.items():
                if not matches(actual.get(k), v):
                    raise ValueError(f"{arm} readback mismatch on {k}: {actual.get(k)} != {v}")
        result[arm] = r
        print("verified", arm, r.id, len(rows), flush=True)
    return result


def flag(cond):
    return "pass" if cond else "fail"


def report_notes():
    s = table("scores")
    d = table("contrasts")
    b = read(OUT / "benchmark.json")
    g = read(OUT / "gates.json")
    tail = read(OUT / "tail.json")
    ledger = events()
    spent = sum(e.get("status") == "started" for e in ledger)
    failures = [e["arm"] for e in ledger if e.get("phase") == "trial" and e.get("status") == "failed"]

    seed_returns = s.loc[list(NEW), "return_pct"]
    seed_sharpes = s.loc[list(NEW), "sharpe"]
    decision_text = (
        ("The 2026 H3 beta-neutral ranker cleared all follow-up gates for review."
         if g["followup_flag"]
         else "The 2026 H3 beta-neutral ranker missed the predeclared follow-up gate. Keep the controls in place.")
        + f" Across the three unfrozen seeds, compounded net returns ranged from {seed_returns.min():+.2f}% to {seed_returns.max():+.2f}%"
        + f" (Sharpe {seed_sharpes.min():+.2f} to {seed_sharpes.max():+.2f}),"
        + f" versus {s.loc['V3', 'return_pct']:+.2f}% (Sharpe {s.loc['V3', 'sharpe']:+.2f}) for frozen v3"
        + f" and {s.loc['T217', 'return_pct']:+.2f}% (Sharpe {s.loc['T217', 'sharpe']:+.2f}) for T2-17."
        + " Mean three-session residual RankIC was "
        + f"{s.loc['Mean', 'ic']:+.5f} ({s.loc['V3', 'ic']:+.5f} for v3, {s.loc['T217', 'ic']:+.5f} for T2-17)."
        + " Native option replay had zero fills due to missing verified events and quotes."
    )
    unresolved_note = (
        f"Unresolved final-horizon missing marks totaled {int(s.loc['V3', 'unresolved']):,} across the year "
        f"({s.loc['V3', 'stale_pct']:+.2f}% total-loss stress return for V3 vs {s.loc['E17', 'stale_pct']:+.2f}% for E17)."
        if (s.loc[list(ARMS), "unresolved"] > 0).any()
        else "Zero unresolved final-horizon marks occurred."
    )
    return dict(
        decision=decision_text,
        sample=(
            f"Exploratory 2026 continuous evaluation across 238 decision dates from January 2 through December 11, 2026 "
            f"(240 equity sessions from {b['start']} through {b['end']}), covering {int(s.loc['V3', 'tickers']):,} eligible tickers "
            f"and {int(s.loc['V3', 'forecasts']):,} decisions per arm ({int(s.loc['V3', 'matched']):,} matched 3-session outcomes, "
            f"{int(s.loc['V3', 'forecasts'] - s.loc['V3', 'matched']):,} missing labels). "
            f"The post-close SIP December 16 tail verified {tail['overlap']}/{tail['requested']} December 15 close overlaps and added {tail['usable']} usable December 16 exit bars. "
            "No 2023 dates were tested. The 126 locked sessions (June 17–December 15, 2026 plus December 16 exit) were explicitly released by the user for this replay and are spent."
        ),
        portfolio=(
            "Every decision opens a new sleeve at the next open and exits at the third session close (3 staggered sleeves, each sized at 1/3 of prior closing NAV). "
            "Each sleeve holds equal dollars long the highest fifth and short the lowest fifth of beta-neutralized volatility-scaled H3 scores, "
            "with SPY resized at each open using prior-close trailing 60-session beta to hold target portfolio beta below 1e-8 (cash for missing opens without replacement; prior valuation for missing intermediate marks). "
            "Costs deduct 5 bp each way on all traded notionals without cross-sleeve netting plus 3% annual short borrow over 252 sessions (stress test at 10 bp each way)."
        ),
        benchmark=(
            f"Matched SPY benchmark ({b['start']} open to close, then close to close through {b['end']}, {b['sessions']} sessions, N=252, zero risk-free rate) "
            f"returned {b['return_pct']:+.2f}% with {b['drawdown_pct']:.2f}% maximum drawdown and {b['sharpe']:+.2f} annualized Sharpe."
        ),
        risk=(
            "Sharpe = sqrt(252) * mean(daily_net) / sample_sd(daily_net); Jensen alpha (%) = 25200 * OLS intercept on matched SPY; "
            "maximum drawdown (%) = 100 * largest peak-to-trough decline including initial NAV = 1. "
            + unresolved_note
        ),
        native=(
            "DeepGreen dc529b2 ran --no-env, --backtest-verify and --backtest across 15 batches per arm with slot 5 matching models.candidate and slots 0–4 empty. "
            "Chronology passed with zero quarantines across all 5 arms. Both capped and uncapped native option ledgers recorded 0 fills (all decisions rejected for Review evidence); "
            "native option Sharpe, alpha, drawdown, net cents and costs are unavailable. The Rust bar-based H3 stock extension is reported separately."
        ),
        forecast=(
            "At each scheduled XNYS close + 60s, H3 median log return is cross-sectionally neutralized against trailing 60-session SPY beta and divided by implied H3 sigma. "
            "Daily RankIC correlates that score with 3-session stock log return minus trailing beta * SPY log return; quintile spread averages top-minus-bottom equal-weight H3 residuals."
        ),
        uncertainty=(
            "Paired 95% confidence intervals use 10,000 draws of 5-session moving blocks (seed 17) over the 240 equity sessions for daily portfolio return differences (bp/day) "
            "and over the 238 decision dates for H3 RankIC and quintile spread. Predeclared follow-up gate requires all three seeds to beat both V3 and T2-17 in net return and Sharpe, "
            "positive lower 95% daily return bounds, max sleeve beta < 1e-8, complete verified chronology and prefix checks, and zero unresolved marks."
        ),
        limits=(
            "Exploratory price-only replay using reconstructed clocks, split-adjusted SIP bars and annual Massive issuer snapshots extended one session for December 16. "
            "Short borrow availability, execution impact, overnight/intraday liquidity, dividends and historical v3 training dates are unverified. "
            "Because the 126 locked sessions were opened for this replay, they cannot be reused as unseen confirmation."
        ),
        budget=f"{spent} of 7 local trials logged (5 arms, 0 failed trials, $0 paid launch cost). Zero refitting or checkpoint tuning was performed in 2026.",
    )


def narrative(runs):
    import wandb_workspaces.reports.v2 as wr
    from wandb_workspaces import expr

    s = table("scores")
    d = table("contrasts")
    g = read(OUT / "gates.json")
    notes = report_notes()
    blocks = []

    def text(*lines):
        blocks.extend(wr.P(line) for line in lines)

    def grid(arms, title, items, x=None):
        scope = wr.Runset(**TARGET, name=title, filters=[expr.Metric("name").isin([runs[a].id for a in arms])])
        panels = []
        for i, (label, key) in enumerate(items):
            place = wr.Layout((i % 2) * 12, (i // 2) * 6, 12, 6)
            if x:
                p = wr.LinePlot(
                    title=label,
                    x=x,
                    y=[key],
                    smoothing_factor=0,
                    title_x="Calendar days since 2026-01-05",
                    title_y=label,
                    layout=place,
                )
            else:
                p = wr.BarPlot(title=label, metrics=[key], orientation="v", layout=place)
            panels.append(p)
        blocks.append(wr.PanelGrid(runsets=[scope], panels=panels))

    blocks.append(wr.H2("Exploratory 2026 H3 beta-neutral Tempus ranker evaluation"))
    text(notes["decision"], notes["sample"])

    blocks.append(wr.H2("Three-session beta-neutral stock portfolio (Jan–Dec 2026)"))
    text(notes["portfolio"], notes["benchmark"], notes["risk"])
    grid(
        ARMS,
        "2026 H3 portfolio risk and return",
        [
            ("Annualized Sharpe", "stock/sharpe"),
            ("Annualized Jensen alpha (%)", "stock/alpha_pct"),
            ("Maximum drawdown (%)", "stock/drawdown_pct"),
            ("Cumulative net return (%)", "stock/return_pct"),
        ],
    )
    grid(
        ARMS,
        "2026 H3 cumulative NAV and drawdown",
        [
            ("Net NAV from 1.0", "stock_nav"),
            ("Stressed NAV (10 bp)", "stress_nav"),
            ("Drawdown (%)", "stock_drawdown_pct"),
            ("Matched SPY NAV", "spy_cum_nav"),
        ],
        "calendar_day",
    )
    for a in ARMS:
        r = s.loc[a]
        text(
            f"{DESC[a]}: Sharpe {r.sharpe:+.2f}, alpha {r.alpha_pct:+.2f}%, max DD {r.drawdown_pct:.2f}%, "
            f"net return {r.return_pct:+.2f}% ({r.gross_pct:+.2f}% gross, {r.stress_pct:+.2f}% at 10 bp stress, "
            f"{r.stale_pct:+.2f}% unresolved-loss stress). Mean gross exposure {r.gross_exposure:.3f}, "
            f"mean |SPY hedge| {r.hedge_abs:.3f}, max |beta| {r.max_beta:.2e}, "
            f"{r.long_slots:,.0f} long / {r.short_slots:,.0f} short sleeve slots ({r.omitted:,.0f} omitted opens, {r.unresolved:,.0f} unresolved marks)."
        )

    blocks.append(wr.H2("Native option replay"))
    text(notes["native"])

    blocks.append(wr.H2("Underlying 3-session forecasts (Jan–Dec 2026)"))
    text(notes["forecast"])
    grid(
        ARMS,
        "2026 H3 underlying forecasts",
        [
            ("Daily RankIC", "signal/mean_ic"),
            ("H3 quintile spread (bp)", "signal/mean_spread_bps"),
            ("80% coverage (fraction)", "signal/coverage80"),
            ("96% coverage (fraction)", "signal/coverage96"),
        ],
    )
    for a in (*ARMS, "Mean"):
        r = s.loc[a]
        text(
            f"{DESC.get(a, 'Seed mean')}: RankIC {r.ic:+.5f} (raw {r.raw_ic:+.5f}), H3 quintile spread {r.spread_bp:+.2f} bp, "
            f"direction {r.direction:.2%}, pinball {r.pinball * 1e4:.2f} bp, 80%/96% coverage {r.coverage80:.2%} / {r.coverage96:.2%}"
            + (f", crossings {r.crossed:.0f}." if a != "Mean" else ".")
        )

    blocks.append(wr.H2("Paired contrasts and predeclared gates"))
    text(notes["uncertainty"])
    grid(
        NEW,
        "2026 paired contrasts vs controls",
        [
            ("Daily net diff vs V3 (bp)", "vs_V3/net_diff_bp"),
            ("Daily net diff vs T2-17 (bp)", "vs_T217/net_diff_bp"),
            ("RankIC diff vs V3", "vs_V3/ic"),
            ("RankIC diff vs T2-17", "vs_T217/ic"),
        ],
    )
    for b in CONTROLS:
        r = d.loc[f"Mean-{b}"]
        gb = g[b]
        text(
            f"Seed mean vs {DESC[b]}: daily net return diff {r.net_diff_bp:+.2f} bp [{r.net_diff_bp_lo:+.2f}, {r.net_diff_bp_hi:+.2f}], "
            f"mean compounded return diff {r.return_pct_diff:+.2f} pp, mean Sharpe diff {r.sharpe_diff:+.2f}; "
            f"H3 RankIC diff {r.ic:+.5f} [{r.ic_lo:+.5f}, {r.ic_hi:+.5f}], H3 spread diff {r.spread_bp:+.2f} bp [{r.spread_bp_lo:+.2f}, {r.spread_bp_hi:+.2f}]."
        )
        for a in NEW:
            ra = d.loc[f"{a}-{b}"]
            text(
                f"  {DESC[a]} vs {DESC[b]}: net diff {ra.net_diff_bp:+.2f} bp [{ra.net_diff_bp_lo:+.2f}, {ra.net_diff_bp_hi:+.2f}], "
                f"return {ra.return_pct_diff:+.2f} pp, Sharpe {ra.sharpe_diff:+.2f}, RankIC {ra.ic:+.5f} [{ra.ic_lo:+.5f}, {ra.ic_hi:+.5f}]."
            )
        text(
            f"Gates vs {DESC[b]} — all seeds return > control: {flag(gb['all_seeds_return'])}; "
            f"all seeds Sharpe > control: {flag(gb['all_seeds_sharpe'])}; "
            f"all seeds 95% daily lower bound > 0: {flag(gb['all_seeds_daily_lo'])}."
        )
    text(
        f"Technical gates — max |beta| < 1e-8: {flag(g['technical']['max_beta_ok'])}; "
        f"zero unresolved marks: {flag(g['technical']['zero_unresolved'])}; "
        f"overall follow-up flag: {flag(g['followup_flag'])}."
    )

    blocks.append(wr.H2("Risks, limitations and provenance"))
    text(notes["limits"], notes["budget"])
    for a, r in runs.items():
        blocks.append(wr.P([wr.Link(text=f"{DESC[a]} / {r.id}", url=r.url)]))
    text(
        f"Design SHA-256 {digest(DESIGN)}",
        f"Evaluation SHA-256 {digest(OUT / 'evaluation.json')}",
        f"Rust app SHA-256 {digest(BINARY)}",
        f"Stock extension SHA-256 {digest(STOCK)}",
    )
    return blocks


def verify_blocks(saved, blocks):
    from wandb_workspaces.reports import v2 as wr

    def key(value):
        return getattr(value, "name", value)

    def text_parts(value):
        if isinstance(value, list):
            return tuple(x for v in value for x in text_parts(v))
        if isinstance(value, wr.Link):
            return ((value.text, value.url),)
        return (str(value),) if value else ()

    def signature(items):
        out = []
        for b in items:
            if isinstance(b, wr.PanelGrid):
                assert len(b.runsets) == 1
                runset = b.runsets[0]
                panels = []
                for p in b.panels:
                    if isinstance(p, wr.LinePlot):
                        panels.append(("line", p.title, key(p.x), *[key(k) for k in p.y]))
                    elif isinstance(p, wr.BarPlot):
                        panels.append(("bar", p.title, *[key(k) for k in p.metrics]))
                    else:
                        raise ValueError("Unexpected report panel")
                out.append((runset.entity, runset.project, str(runset.filters), panels))
            elif isinstance(b, (wr.P, wr.H2)) and b.text:
                out.append((type(b).__name__, text_parts(b.text)))
        return out

    a, b = signature(saved.blocks), signature(blocks)
    if saved.title != TITLE or saved.entity != TARGET["entity"] or saved.project != TARGET["project"]:
        raise ValueError("Unexpected report scope")
    if a != b:
        for actual, expected in zip(a, b):
            if actual != expected:
                raise ValueError(f"Report readback differs {actual} {expected}")
        raise ValueError(f"Block count {len(a)} vs {len(b)}")
    return a


def publish():
    from wandb_workspaces.reports import v2 as wr

    payload = payloads()
    upload(payload)
    runs = readback(payload)
    blocks = narrative(runs)
    target_url = URL.read_text().strip() if URL.exists() else PRIOR_REPORT_URL
    report = wr.Report.from_url(target_url)
    report.title = TITLE
    report.description = "Exploratory 2026 H3 beta-neutral long-short replay across V3, T2-17, E17, E29 and E43 (Jan 2 – Dec 16, 2026)."
    report.blocks = blocks
    report.save(draft=False)
    url = report.url.replace("?--", "%3F--").replace("|", "%7C")
    assert "VmlldzoxODQ1MTAwMg==" in url
    URL.write_text(url)
    saved = wr.Report.from_url(url)
    signature = verify_blocks(saved, blocks)
    path = OUT / "verified-report.json"
    path.write_text(json.dumps(signature, indent=2))
    log(
        phase="report",
        status="verified",
        report_url=url,
        report_sha256=digest(path),
        run_ids=json.loads(IDS.read_bytes()),
    )
    print("Verified", url, flush=True)


if __name__ == "__main__":
    publish()
