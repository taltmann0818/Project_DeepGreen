"""Audit and publish aggregate frozen-forecast results. Excludes individual forecasts."""
from pathlib import Path
import json
import time
import os

import numpy as np
import pandas as pd

from .kit_study import ARMS, OUT, GRAPH, DESIGN, ROOT, BINARY, STOCK, REVISION, read, digest, events, log
from .kit_replay import interval
from .kit_overlay import load_overlay, OVERLAY, LABEL, DESCRIPTION
from .tft_core_wandb import TARGET, PROJECT, matches, online

TITLE = "Exploratory | KiT FP8 vs Chronos-Bolt and Kronos"
GROUP = "kit-h3-exploratory-"+digest(DESIGN)[:10]
URL = OUT/"report-url.txt"
VERIFIED = OUT/"verified-report.json"
NAMES = dict(KiT="KiT FP8",Chronos="Chronos-Bolt",Kronos="Kronos")
QUESTION = "Did KiT reduce three-session forecast error?"
CONTROLS = ["Chronos","Kronos"]


def audit():
    done = {e["arm"]:e for e in events() if e["status"]=="finished"}
    assert set(done)==set(ARMS)
    reps,frames,daily = {},{},{}
    for a,e in done.items():
        d = OUT/a
        rep = read(d/"replay.json")
        assert e["design"]==digest(DESIGN) and e["replay"]==digest(d/"replay.json")
        assert rep["checkpoint"]==digest(ARMS[a]) and rep["predictions"]==digest(d/"predictions.json")
        assert rep["binary"]==digest(BINARY) and rep["extension"]==digest(STOCK)
        assert rep["chronology"] and rep["summary"]["beta"]<1e-8
        assert any(r.get("run_id")==e["run_id"] and r.get("prefix_cases")==24 for r in events())
        for p,h in rep["files"].items():
            assert digest(d/p)==h
        native = read(d/"native-0.json")
        assert native["walk_forward"]["adaptive_windows"] and native["chronology"]["passed"]
        for book,cents in [("capped",50000),("uncapped",10000000)]:
            ledger = native[book+"_ledger"]
            assert ledger["starting_cash_cents"]==cents and ledger["trade_count"]==0
            assert ledger["funnel"]["rejections_by_reason"]["Review evidence"]==240
        reps[a] = rep
        frames[a] = pd.read_csv(d/"equity.csv",index_col="session")
        daily[a] = pd.read_csv(d/"daily.csv",index_col=0)
        assert len(frames[a])==22 and len(daily[a])==20 and rep["summary"]["matched"]==240
        assert rep["summary"]["missing"]==0 and rep["summary"]["tickers"]==12
    pairs = read(OUT/"pairs.json")
    for a in CONTROLS:
        np.testing.assert_allclose(frames[a].spy,frames["KiT"].spy)
        np.testing.assert_allclose(pairs[a]["gain"],interval(daily[a].mae-daily["KiT"].mae))
        np.testing.assert_allclose(pairs[a]["net"],interval(1e4*(frames["KiT"].net-frames[a].net)))
    return done,reps,frames,pairs


def ci(triple,n=1):
    m,l,h = triple
    return f"{m:+.{n}f} [{l:+.{n}f}, {h:+.{n}f}]"


def notes(s,pairs):
    best = min(ARMS,key=lambda a:s[a]["mae"][0])
    top = max(ARMS,key=lambda a:s[a]["net"])
    gate = all(min(r["gain"][:2])>0 for r in pairs.values())
    return dict(
        decision=("KiT merits further review." if gate else "Keep both controls. KiT beat Kronos on error. Its gap with Chronos-Bolt was inconclusive.")+
            f" {NAMES[best]} had the lowest mean absolute error at {s[best]['mae'][0]:.1f} bp. "
            f"{NAMES[top]} had the highest simulated net stock return at {s[top]['net']:+.2f}%.",
        sample="Each model made 240 matched forecasts across 12 US stocks on 20 sessions from Jan 2 to Jan 30, 2026. "
            "We chose the first 12 eligible symbols alphabetically from the first 32 core tickers each day. The same stocks and dates enter each comparison.",
        method="Each forecast targets the log change from the decision close to the third close. We average absolute errors within each day, then across days. "
            "RankIC is the daily Spearman correlation. Spread is the realized log return of the two highest-ranked stocks minus the two lowest, before costs.",
        uncertainty="Positive error reductions favor KiT. Both averages and both lower limits must exceed zero. Brackets show 95% intervals from 10,000 paired resamples of five consecutive sessions. Only four full blocks fit in the forecast period.",
        stock="The separate Rust stock simulation starts with one unit including idle cash. Each day a third of equity funds a new sleeve, long the top two and short the bottom two. It enters at the next open and exits at the third close. A SPY hedge resets at each open using 60 prior daily returns.",
        costs="We charge 5 bp per side including the hedge and 3% annual short borrow. Stress doubles trading fees. All arms had 80 stock entries and no missing marks. The unresolved-mark stress therefore equals net return.",
        annual="Daily Sharpe uses sample volatility and a square-root-of-252 multiplier. Annual Jensen alpha is 252 times the daily OLS intercept in percent. The risk-free rate is zero. SPY runs from Jan 5 open to close, then close to close through Feb 4. Drawdown measures loss from peak equity.",
        native="All three pinned Rust replays passed chronology with no quarantines. The simulator used adaptive 14/5/5-day folds. Each capped ($500) and uncapped ($100,000) book rejected all 240 decisions for missing review evidence. No archived option chains or executable quotes were supplied.",
        missing="Both books had zero fills. Option net cents, costs, combined and pooled results, risk metrics, stress and matched option comparisons are unavailable. The price-only experiment cannot establish options profitability.",
        models="Chronos-Bolt small uses median log close. Kronos small uses the base tokenizer and four sampled paths per horizon. Both use 128 bars. KiT uses 64 daily tokens after 64 warm-up bars, four Euler steps and the median of four paths in two opposite-noise pairs.",
        transfer="KiT reports a Dec 31, 2025 training cutoff. The public scale file lacks US daily statistics. We estimated robust scales from 128 sessions ending Dec 10, then left a 15-session gap. US pretraining coverage and both control cutoffs remain unverified.",
        limits="The month was already explored. A small alphabetical basket, overlapping outcomes and one seed limit precision. Revised SIP prices and annual issuer records use reconstructed clocks. Real slippage, short availability and publication times are unknown.",
        future="Retest on unseen dates with broader coverage, archived releases, executable quotes and borrow records. Check more seeds, a longer sampler and full-precision KiT before attributing differences to the architecture.",
        checks="Prefix checks passed for 24 cases per model. All absolute target betas stayed below 1e-8. Stock equity, fees, borrow and risk metrics reconciled independently. All comparisons finished.",
        budget="Three frozen evaluations used three of six allowed local attempts, seed 29, one fold and $0 paid compute. No training, checkpoint selection or learning curves. Locked dates stayed sealed.",
        export="The 279 MiB ONNX velocity graph stores 285,474,816 weights in E4M3FN and computes in FP32. On two synthetic probes the largest absolute velocity difference from PyTorch was 0.0000021 or less before quantization and 0.0956 after it. These checks do not measure price accuracy.")


def payload(a,e,rep,frame,pairs):
    s = rep["summary"]
    cfg = dict(study="kit-h3",arm=a,seed=29,fold="jan26",evaluation="exploratory",
        reconstructed=True,locked_access=False,train_cutoff="2025-12-31" if a=="KiT" else "unverified",
        checkpoint_sha256=rep["checkpoint"],replay_sha256=e["replay"],design_sha256=e["design"],
        dataset_sha256=read(ROOT/"panel/manifest.json")["dataset_sha256"],worker_sha256=rep["worker"],
        rust_revision=REVISION,binary_sha256=rep["binary"],extension_sha256=rep["extension"],
        annualization=252,benchmark="SPY",daily_risk_free=0.,launch_cents=0)
    metrics = {"stock/"+k:s[k] for k in ("sharpe","alpha","drawdown","net","gross","stress","fees",
        "borrow","entries","missing","beta","exposure","top3","realized_beta")}
    metrics.update({"signal/"+k:s[k][0] for k in ("mae","ic","spread")})
    metrics.update({"sample/matched":s["matched"],"signal/direction":s["direction"],
        "native/chronology":1,"native/capped_fills":0,"native/uncapped_fills":0})
    if a=="KiT":
        for b,r in pairs.items():
            metrics["gain/"+b]=r["gain"][0]
    hist = [dict(horizon=i+1,forecast_bp=x,actual_bp=z) for i,(x,z) in enumerate(zip(s["pred"],s["actual"]))]
    hist.extend(dict(calendar_day=(pd.Timestamp(t)-pd.Timestamp("2026-01-05")).days,nav=r.nav,
                     drawdown_pct=100*(1-r.nav/max(1.,peak))) for (t,r),peak in zip(frame.iterrows(),frame.nav.cummax()))
    return cfg,metrics,hist


def sync(done,reps,frames,pairs):
    wandb = online()
    runs = {}
    remote = {r.id:r for r in wandb.Api(timeout=40).runs(PROJECT,filters={"group":GROUP})}
    assert set(remote)<=set(e["run_id"] for e in done.values())
    for a in ARMS:
        e = done[a]
        rid = e["run_id"]
        cfg,metrics,hist = payload(a,e,reps[a],frames[a],pairs)
        if rid not in remote:
            settings = wandb.Settings(disable_git=True,disable_code=True,disable_job_creation=True,
                x_disable_meta=True,x_disable_stats=True,x_disable_machine_info=True,console="off",silent=True)
            with wandb.init(**TARGET,id=rid,resume="never",name=NAMES[a]+" | H3 exploratory",group=GROUP,
                            config=cfg,settings=settings,save_code=False,job_type="exploratory-frozen") as job:
                for row in hist:
                    job.log(row)
                job.log(metrics)
        for _ in range(45):
            r = wandb.Api(timeout=45).run(PROJECT+"/"+rid)
            if r.state=="finished" and "stock/net" in r.summary_metrics and r.config.get("study"):
                rows = [v for v in r.scan_history(use_cache=False) if v.get("horizon") is not None or v.get("calendar_day") is not None]
                print(rid, r.state, len(rows), "aggregate rows", flush=True)
                if len(rows)==len(hist):
                    break
            time.sleep(3)
        else:
            raise ValueError("Incomplete readback "+rid)
        assert r.id==rid and r.group==GROUP and r.entity==TARGET["entity"] and r.project==TARGET["project"]
        for data,expected in [(r.config,cfg),(r.summary_metrics,metrics),*zip(rows,hist,strict=True)]:
            for k,v in expected.items():
                if not matches(data.get(k),v):
                    raise ValueError(f"{rid} readback mismatch for {k}")
        log(status="verified_run",arm=a,run_id=rid,group=GROUP,url=r.url,replay=e["replay"],
            train_cutoff=cfg["train_cutoff"],checkpoint=cfg["checkpoint_sha256"],trial=3,remaining=3)
        print("Verified",r.url,flush=True)
        runs[a] = r
    return runs


def sync_chart():
    chart = load_overlay()
    wandb = online()
    group = GROUP+"-chart"
    rid = chart["id"]
    cfg = dict(study="kit-h3",evaluation="post-hoc chart only",source_run="e512c01f",
               overlay_sha256=digest(OVERLAY),design_sha256=digest(DESIGN),matched=240)
    hist = [dict(horizon=i+1,**{k+"_bp":v[i] for k,v in chart["pooled"].items()}) for i in range(3)]
    remote = {r.id for r in wandb.Api(timeout=45).runs(PROJECT,filters={"group":group})}
    if rid not in remote:
        assert not remote
        settings = wandb.Settings(disable_git=True,disable_code=True,disable_job_creation=True,
            x_disable_meta=True,x_disable_stats=True,x_disable_machine_info=True,console="off",silent=True)
        with wandb.init(**TARGET,id=rid,resume="never",name=LABEL,group=group,config=cfg,
                        settings=settings,save_code=False,job_type="aggregate-chart") as job:
            for row in hist:
                job.log(row)
    for _ in range(50):
        r = wandb.Api(timeout=40).run(PROJECT+"/"+rid)
        if r.state=="finished" and "v3_bp" in r.summary_metrics and r.config.get("study"):
            rows = list(r.scan_history(use_cache=False))
            if len(rows)==3:
                break
        time.sleep(3)
    else:
        raise ValueError("Chart readback pending")
    assert r.id==rid and r.group==group and r.entity==TARGET["entity"] and r.project==TARGET["project"]
    for actual,expected in [(r.config,cfg),*zip(rows,hist,strict=True)]:
        assert all(matches(actual.get(k),v) for k,v in expected.items())
    log(arm="chart",status="verified_chart",run_id=rid,url=r.url,trial=3,remaining=3)
    return r


def narrative(s,pairs,runs,chart):
    from wandb_workspaces import expr
    from wandb_workspaces.reports import v2 as wr
    n = notes(s,pairs)
    blocks = [wr.H2(QUESTION)]
    def text(*keys):
        blocks.extend(wr.P(n[k]) for k in keys)
    def grid(title,charts):
        rs = wr.Runset(**TARGET,name=title,filters=[expr.Metric("name").isin([runs[a].id for a in ARMS])])
        panels = []
        for i,(label,x,y) in enumerate(charts):
            pos = wr.Layout((i%2)*12,(i//2)*6,12,6)
            if x:
                p = wr.LinePlot(title=label,x=x,y=y,title_y=label,smoothing_factor=0,layout=pos,
                    title_x="Sessions ahead" if x=="horizon" else "Calendar days from Jan 5, 2026")
            else:
                p = wr.BarPlot(title=label,metrics=y,orientation="v",layout=pos)
            panels.append(p)
        blocks.append(wr.PanelGrid(runsets=[rs],panels=panels))
    text("decision","sample","method","uncertainty")
    for b,r in pairs.items():
        blocks.append(wr.P(f"KiT vs {NAMES[b]} | Error reduction {ci(r['gain'])} bp | "
            f"Mean {'PASS' if r['gain'][0]>0 else 'FAIL'} | Lower bound {'PASS' if r['gain'][1]>0 else 'FAIL'} | "
            f"Net difference {ci(r['net'])} bp/day, RankIC change {ci(r['ic'],3)}, spread change {ci(r['spread'])} bp."))
    blocks.append(wr.H2("Forecast paths and realized returns"))
    blocks.append(wr.P("The curves show mean cumulative log returns across the same 240 cases at each horizon. Averages can hide large individual errors."))
    grid("Matched forecasts",[("Forecast and actual (bp)","horizon",["forecast_bp","actual_bp"]),
        ("Mean absolute error (bp)",None,["signal/mae"]),("RankIC",None,["signal/ic"]),
        ("Quintile spread (bp)",None,["signal/spread"])])
    for a,r in s.items():
        blocks.append(wr.P(f"{NAMES[a]} | Error {ci(r['mae'])} bp, RankIC {ci(r['ic'],3)}, "
            f"spread {ci(r['spread'])} bp, direction {r['direction']:.1f}%."))
    blocks.extend([wr.H2(LABEL),wr.P(DESCRIPTION)])
    rs = wr.Runset(**TARGET,name=LABEL,filters=[expr.Metric("name").isin([chart.id])])
    plot = wr.LinePlot(title="Mean cumulative log return, matched cases (bp)",x="horizon",
        y=["v3_bp","nextgen_bp","kit_bp","actual_bp"],title_x="Sessions ahead",
        title_y="Basis points",smoothing_factor=0,layout=wr.Layout(0,0,24,8))
    blocks.extend([wr.PanelGrid(runsets=[rs],panels=[plot]),
        wr.P("The v3 curve uses raw dollar predictions relative to each decision close. NextGen forecasts log returns. The lines show cross-sectional averages, which can conceal offsetting errors."),
        wr.P([wr.Link(text="Aggregate comparison / "+chart.id,url=chart.url)])])
    blocks.append(wr.H2("Simulated stocks from January 5 to February 4, 2026"))
    text("stock","costs","annual")
    grid("Stock simulation",[("Net equity (initial = 1)","calendar_day",["nav"]),
        ("Drawdown (%)","calendar_day",["drawdown_pct"]),("Annual Sharpe",None,["stock/sharpe"]),
        ("Net return (%)",None,["stock/net"])])
    for a,r in s.items():
        blocks.append(wr.P(f"{NAMES[a]} | Sharpe {r['sharpe']:+.2f}, annual alpha {r['alpha']:+.2f}%, max drawdown "
            f"{r['drawdown']:.2f}%, net {r['net']:+.2f}%, gross {r['gross']:+.2f}%, stressed {r['stress']:+.2f}%. "
            f"Mean gross exposure {r['exposure']:.1f}%, daily fees {r['fees']:.2f} bp and borrow {r['borrow']:.2f} bp. "
            f"Best three days contributed {r['top3']:.1f}% of positive daily returns. Max absolute target beta {r['beta']:.2e}."))
    blocks.append(wr.P(f"SPY returned {s['KiT']['spy']:+.2f}% over the same hours."))
    blocks.append(wr.H2("Native options replay"))
    text("native","missing")
    blocks.append(wr.H2("Evidence and limits"))
    text("models","transfer","export","checks","budget","limits","future")
    for a,r in runs.items():
        blocks.append(wr.P([wr.Link(text=NAMES[a]+" / "+r.id,url=r.url)]))
        blocks.append(wr.P(f"Cutoff {r.config['train_cutoff']} | Checkpoint {r.config['checkpoint_sha256'][:16]} | "
                           f"Replay {r.config['replay_sha256'][:16]}"))
    blocks.append(wr.P(f"Rust {REVISION} | Binary {digest(BINARY)} | Design {digest(DESIGN)}"))
    return blocks


def signature(report):
    from wandb_workspaces.reports import v2 as wr
    assert report.title==TITLE and report.project==TARGET["project"] and report.entity==TARGET["entity"]
    def name(k):
        return getattr(k,"name",k)
    def words(v):
        if isinstance(v,list):
            return [item for part in v for item in words(part)]
        if isinstance(v,wr.Link):
            return [[v.text,v.url]]
        return [str(v)] if v else []
    out = []
    for b in report.blocks:
        if isinstance(b,wr.PanelGrid):
            rs, = b.runsets
            panels = [[p.title,name(p.x),*[name(k) for k in p.y]] if isinstance(p,wr.LinePlot)
                      else [p.title,*[name(k) for k in p.metrics]] for p in b.panels]
            out.append([rs.entity,rs.project,str(rs.filters),panels])
        elif isinstance(b,(wr.H2,wr.P)) and b.text:
            out.append([type(b).__name__,words(b.text)])
    return out


def publish():
    assert __debug__
    done,reps,frames,pairs = audit()
    runs = sync(done,reps,frames,pairs)
    chart = sync_chart()
    from wandb_workspaces.reports import v2 as wr
    s = {a:reps[a]["summary"] for a in ARMS}
    draft = wr.Report(**TARGET,title=TITLE,width="fluid",blocks=narrative(s,pairs,runs,chart),
        description="Frozen three-session forecasts and separate stock and options simulations on reconstructed US data.")
    expected = signature(draft)
    if not URL.exists():
        draft.save(draft=False)
        URL.write_text(draft.url.replace("|","%7C"))
    url = URL.read_text().strip()
    actual = signature(wr.Report.from_url(url))
    assert actual==expected, "W&B report differs from verified run narrative"
    VERIFIED.write_text(json.dumps(dict(blocks=actual,report=url,summary=s,pairs=pairs,
        chart=chart.url,overlay=digest(OVERLAY),
        runs={a:dict(id=r.id,url=r.url) for a,r in runs.items()}),indent=2))
    log(status="verified_report",arm="all",url=url,sha256=digest(VERIFIED),trial=3,remaining=3)
    print(url,flush=True)


if __name__=="__main__":
    publish()
