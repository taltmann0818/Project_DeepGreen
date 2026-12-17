"""Allowlisted aggregate metrics and report for the exploratory unfrozen ranker."""
import json
import math
from pathlib import Path
import secrets
import time

import numpy as np
import pandas as pd

from .rank_data import OUT, OLD, DESIGN, ARMS, data, digest, checked, parent, ledger as log
from .rank_eval import events as entries, completed
from .rank_replay import STATS, statistics
from .tft_core_wandb import online, TARGET, PROJECT, matches, KEYS
from .track import REVISION

TITLE="Exploratory Tempus ranking with an unfrozen encoder"
GROUP="tempus-rank-e2e-exploratory-"+digest(DESIGN)[:10]
IDS=OUT/"wandb-ids.json"
URL=OUT/"report-url.txt"
DESC=dict(V3="Frozen v3",T217="T2-17",Rank="Prior Rank",E17="Seed 17",E29="Seed 29",E43="Seed 43")
NEW=ARMS[3:]


def location(arm):
    return OUT/completed()[arm]["folder"]


def table(key):
    return pd.read_csv(OUT/(key+".csv"),index_col=0)


def curves(arm):
    return [json.loads(s) for s in (location(arm)/"curves.jsonl").read_text().splitlines()]


def equity(arm):
    return pd.read_csv(location(arm)/"equity.csv")


def gates(delta,b):
    row=delta.loc["Mean-"+b]
    return dict(gain=row.ic>0,bound=row.ic_lo>0,seeds=all(delta.loc[a+"-"+b,"ic"]>0 for a in NEW),
                loss=row.pinball_pct<=2)


def payloads():
    verify=next(e for e in reversed(entries()) if e["phase"]=="evaluation" and e["status"]=="verified")
    checked(OUT/"evaluation.json",verify["sha256"])
    for p,h in json.loads((OUT/"evaluation.json").read_bytes()).items():
        checked(Path(p),h)
    src=json.loads(parent(OLD/"inputs.json").read_bytes())["hashes"]
    for p,h in src.items():
        checked(Path(p),h)
    scores,delta=table("scores"),table("contrasts")
    done=completed()
    output={}
    for a in ARMS:
        folder=location(a)
        meta=json.loads((folder/"evaluation.json").read_bytes())
        replay=json.loads((folder/"replay.json").read_bytes())
        entry=done[a]
        assert entry["checkpoint"]==meta["checkpoint"] and replay["chronology"]
        assert entry["inputs"]==digest(OUT/"inputs.json")
        assert entry["design"]==digest(DESIGN)
        cfg=dict(study="tempus-rank-e2e",arm=a,seed=entry["seed"] if a!="V3" else "unknown",
                 local_run=entry["run_id"],fold=entry["fold"],evaluation="exploratory",
                 source="local-backfill",reconstructed=True,locked_access=False,point_in_time_verified=False,
                 binary_sha256=digest(data.BINARY),extension_sha256=replay["extension"],rust_revision=REVISION,
                 replay_sha256=meta["replay"],design_sha256=digest(DESIGN),
                 dataset_sha256=src[str(data.ROOT/"snapshot/ohlcv.parquet")],
                 mapping_sha256=src[str(data.ROOT/"panel/reference.json")],
                 split_sha256=src[str(data.ROOT/"panel/splits.json")],evaluation_sha256=verify["sha256"],
                 train_cutoff="unknown" if a=="V3" else "2018-07-03" if a=="T217" else "2022-12-20",
                 checkpoint_sha256=entry["checkpoint"],onnx_sha256=meta["onnx"],
                 trial_index=entry["trial_count"],launch_cents=0,benchmark="SPY open to close",
                 daily_risk_free=0.,annualization=252,stock_one_way_cost_bp=5,stock_initial_nav=1.,
                 stock_start="2023-07-19",stock_end="2023-12-22",option_ledger="no verified events")
        metrics={"signal/"+label:float(scores.loc[a,k]) for k,label in KEYS.items()}
        metrics.update({"stock/"+k:float(scores.loc[a,k]) for k in STATS+["gross_pct","active","cash"]})
        metrics.update({"signal/crossings":int(meta["crossed"]),"sample/decisions":427179,
                        "sample/dates":111,"sample/matched":426142,"sample/tickers":4098,
                        "native/chronology_passed":1,"native/capped_fills":0,"native/uncapped_fills":0,
                        "native/quarantined":0,"native/review_rejections":427179})
        hist=[]
        if a in NEW:
            info=json.loads((folder/"metrics.json").read_bytes())
            cfg.update(encoder_frozen=False,trainable_parameters=info["parameters"],train_rows=info["rows"],
                       train_tickers=5521,train_days=1217,optimizer="AdamW",learning_rate=1e-5,
                       rank_weight=.1,epochs=1,warm_start_sha256=digest(OLD/"Rank/best.pt"))
            metrics["selection/epoch"]=1
            metrics["train/seconds"]=info["seconds"]
            metrics.update({"full_validation/"+k:v for k,v in info["validation"].items()})
            metrics.update({"audit/"+k:meta[k] for k in ("max_error","flips","prefix_error","parity_rows")})
            for b in ARMS[:3]:
                row=delta.loc[a+"-"+b]
                metrics.update({"vs_"+b+"/"+k:float(row[k]) for k in
                            ("ic","ic_lo","ic_hi","net_bp","net_bp_lo","net_bp_hi","pinball_pct")})
                metrics["vs_"+b+"/net_return_pp"]=float(scores.loc[a,"return_pct"]-scores.loc[b,"return_pct"])
            for c in curves(a):
                hist.append(dict(optimizer_step=c["step"],train_pinball_bp=c["train_pinball_bp"],
                                 monitor_pinball_bp=c["monitor_pinball_bp"],pair_loss=c["train_rank"],
                                 gradient_norm=c["gradient_norm"]))
        elif a!="V3":
            metrics["selection/epoch"]=13 if a=="T217" else 5
        frame=equity(a)
        np.testing.assert_allclose(statistics(frame.net,frame.spy),scores.loc[a,STATS[:4]],atol=1e-9)
        hist.extend(dict(calendar_day=int((pd.Timestamp(r.session)-pd.Timestamp("2023-07-19")).days),
                         stock_nav=r.nav,stock_drawdown_pct=100*(1-r.nav/peak))
                    for r,peak in zip(frame.itertuples(),frame.nav.cummax().clip(lower=1)))
        assert all(math.isfinite(v) for row in [metrics,*hist] for v in row.values())
        output[a]=(cfg,metrics,hist)
    return output


def upload(payload):
    wandb=online()
    if not IDS.exists():
        with IDS.open("x") as f:
            json.dump({a:secrets.token_hex(4) for a in ARMS},f,indent=2)
    ids=json.loads(IDS.read_bytes())
    uploaded={e["run_id"] for e in entries() if e["phase"]=="publication" and e.get("status")=="uploaded"}
    if uploaded==set(ids.values()):
        return
    remote={r.id:r for r in wandb.Api(timeout=45).runs(PROJECT,filters={"group":GROUP})}
    if set(remote)-set(ids.values()):
        raise ValueError("Unexpected runs")
    for arm,(cfg,metrics,hist) in payload.items():
        rid=ids[arm]
        if rid in uploaded:
            continue
        if rid in remote:
            assert remote[rid].state=="finished"
            continue
        settings=wandb.Settings(disable_git=True,disable_code=True,disable_job_creation=True,
            x_disable_meta=True,x_disable_stats=True,x_disable_machine_info=True,console="off",silent=True)
        fields=dict(phase="publication",arm=arm,seed=cfg["seed"],run_id=rid,group=GROUP,
                    checkpoint_sha256=cfg["checkpoint_sha256"],training_cutoff=cfg["train_cutoff"],
                    replay=cfg["replay_sha256"],local_run=cfg["local_run"])
        try:
            with wandb.init(**TARGET,id=rid,resume="never",name=f"Rank E2E | {DESC[arm]} | exploratory",
                            group=GROUP,job_type="local-exploratory-backfill",config=cfg,save_code=False,
                            tags=["exploratory","all-eligible","reconstructed","local-backfill"],settings=settings) as job:
                assert job.id==rid and job.entity==TARGET["entity"] and job.project==TARGET["project"]
                for item in hist:
                    job.log(item)
                job.log(metrics)
                url=job.url
            log(**fields,status="uploaded",url=url,failure=None)
            print(arm,url,flush=True)
        except BaseException as e:
            log(**fields,status="failed",failure=type(e).__name__)
            raise


def readback(payload):
    wandb=online()
    ids=json.loads(IDS.read_bytes())
    api=wandb.Api(timeout=45)
    remote={rid:api.run(f"{PROJECT}/{rid}") for rid in ids.values()}
    assert set(remote)==set(ids.values())
    result={}
    for arm,(cfg,metrics,hist) in payload.items():
        for i in range(10):
            r=remote[ids[arm]] if not i else wandb.Api(timeout=45).run(f"{PROJECT}/{ids[arm]}")
            if r.state=="finished" and "signal/mean_ic" in r.summary_metrics:
                rows=[item for item in r.scan_history(use_cache=False) if item.get("optimizer_step") is not None or item.get("calendar_day") is not None]
                if len(rows)==len(hist):
                    break
            time.sleep(4)
        else:
            raise ValueError(f"Incomplete upload of {arm}")
        assert r.id==ids[arm] and r.group==GROUP and r.entity==TARGET["entity"] and r.project==TARGET["project"]
        for actual,expected in [(r.config,cfg),(r.summary_metrics,metrics),*zip(rows,hist,strict=True)]:
            for k,v in expected.items():
                if not matches(actual.get(k),v):
                    raise ValueError(f"{arm} readback mismatch on {k}")
        result[arm]=r
        print("verified",arm,r.id,len(rows),flush=True)
    return result


def decision(scores,delta):
    passed=all(all(gates(delta,b).values()) for b in ARMS[:2])
    change=delta.loc["Mean-V3"]
    span=scores.loc[list(NEW),"return_pct"]
    return (("The ranker cleared the forecast screen for further review." if passed else
             "The ranker missed the forecast screen. Keep the controls in place.")+
            f" Mean RankIC was {scores.loc['Mean','ic']:.5f}, a change of {change.ic:+.5f} versus v3."
            f" Net stock returns ranged from {span.min():+.2f}% to {span.max():+.2f}%,"
            f" versus {scores.loc['V3','return_pct']:+.2f}% for v3 and {scores.loc['T217','return_pct']:+.2f}% for T2-17."
            " The native simulator had no eligible option trades. Keep the model in research.")


def contrast(delta,b):
    r=delta.loc["Mean-"+b]
    return (f"Versus {DESC[b]}, mean RankIC changed by {r.ic:+.5f} [{r.ic_lo:+.5f}, {r.ic_hi:+.5f}]. "
            f"Net spread changed by {r.net_bp:+.2f} bp [{r.net_bp_lo:+.2f}, {r.net_bp_hi:+.2f}]. "
            f"Pinball loss changed by {r.pinball_pct:+.2f}%.")


def report_notes():
    s=table("scores")
    d=table("contrasts")
    f=equity("V3")
    benchmark=statistics(f.spy,f.spy)
    ledger=entries()
    spent=sum(e.get("status")=="started" for e in ledger)
    failures=[e["arm"] for e in ledger if e.get("phase")=="trial" and e.get("status")=="failed"]
    return dict(
        decision=decision(s,d),
        sample="Decisions from July 18 to December 21, 2023 covered 111 sessions and 4,098 tickers. Each model produced 427,179 forecasts. There were 426,142 matched outcomes and 1,037 missing labels. The stock replay ranked all decisions before checking next-session prices.",
        forecast="At each scheduled close plus 60 seconds, remove cross-sectional beta exposure from the three-session median log forecast and divide by predicted volatility. RankIC is the daily Spearman correlation with log close returns less trailing 60-session beta times SPY log returns.",
        spread="Compare the highest and lowest issuer quintiles on matched returns. Deduct 5 bp per unit of half-L1 turnover including exits. Average daily spreads equally. Overlapping three-session spreads cannot be compounded into a portfolio return.",
        uncertainty="Average the three seed statistics within date. Resample paired five-session blocks 10,000 times. Two-sided 97.5% intervals allow for two primary IC comparisons. The prior Rank and spread intervals are descriptive. Shared dates and initialization limit independent evidence.",
        stock="The Rust stock extension uses the pinned app's signed ranks and market beta. Allocate unit NAV equally to the top fifth at the next open, exit at that close and hold cash overnight. Leave missing entries in cash without replacement. The OHLCV marks assume tradability and exclude overnight returns.",
        costs="Charge 5 bp per side of allocated capital, then stress at 10 bp per side. Gross, net and stressed returns compound over July 19 to December 22, 2023. Counts describe priced stock allocations. Liquidity, bid-ask variation, impact and execution capacity are unknown.",
        risk="Use zero cash and risk-free returns. Annualized Sharpe divides mean daily net return by sample volatility and multiplies by sqrt(252). Jensen alpha is 252 times the daily OLS intercept versus gross intraday SPY, in percent. Drawdown is the largest decline from a running peak including starting NAV. Short samples make annualization unstable.",
        benchmark=f"Gross SPY over the same open-to-close periods returned {benchmark[3]:+.2f}% with {benchmark[2]:.2f}% maximum drawdown and {benchmark[0]:+.2f} annualized Sharpe.",
        native="DeepGreen dc529b2 ran --no-env, --backtest-verify and --backtest in seven date batches per arm. Chronology passed with zero quarantines. Both capped ($500) and uncapped ($100,000) ledgers rejected every decision for review evidence. Signals 0 through 4 were empty and slot 5 matched models.candidate.",
        missing="The snapshot lacks verified events and executable option chains. With zero fills, native Sharpe, alpha, drawdown, cumulative return, net cents, costs, combined net, concentration, stress, pooled walk-forward and random-control comparisons are unavailable. The stock extension measures a separate strategy.",
        fit="The three local runs started from the same prior Rank weights. Each used all 3,566,357 labeled windows across 5,521 tickers and 5,413 issuers. One shuffled pass gave 1,217 date updates. Seeds 17, 29 and 43 changed date order, pair sampling and dropout.",
        objective="Train the selector, LSTM, attention and quantile heads with scaled pinball plus 0.1 times same-date logistic ranking loss. AdamW used a learning rate of 0.00001 and norm clip 1. The direct decoder replaces the prior bounded shift, so changes cannot be attributed solely to unfreezing.",
        split="Use 2016–2019 and 2021 through December 20, 2022, with fresh context after 2020. Keep five purge and ten embargo sessions at split boundaries. Validate January 13 to June 23, 2023 on 416,518 windows. Monitor every tenth validation date and select the fixed epoch-one endpoint.",
        limits="This reused development fold has reconstructed clocks and unverified revisions. Historical v3 training dates are unknown. V3 uses the original Rust center conversion. Its poor coverage limits interpretation. Prior Rank shares the initialization. Selection on this period can overstate future gains. All locked dates stayed sealed.",
        budget=f"{spent} of eight local attempts used, including three controls. Failed trials {', '.join(failures) if failures else 'none'}. No paid launches. No missing model comparisons. Four-hour local limit. No adaptive folds or locked evaluation.",
        interpretation="The ranker improved the three-session ordering, yet every new long-only basket lost money even before costs. A top-minus-bottom spread can be positive while both sides fall. The stock replay also excludes overnight moves and exits after one session.",
        caution=f"Across seeds, the 80% bands covered {s.loc['Mean','coverage80']:.2%} of matched outcomes. Validation sample loss rose slightly in all three runs. The direction hit rate trailed frozen v3 by {-100*d.loc['Mean-V3','direction']:.2f} percentage points.",
        followup="Before further review, repeat on independent development dates with verified receipt times and executable quotes. Preserve the locked period. Require stable gains, calibrated intervals and cost-adjusted performance on matched controls.")


def narrative(runs):
    import wandb_workspaces.reports.v2 as wr
    from wandb_workspaces import expr
    s,d=table("scores"),table("contrasts")
    notes=report_notes()
    blocks=[]
    def text(*lines):
        blocks.extend(wr.P(s) for s in lines)
    def grid(arms,title,items,x=None):
        scope=wr.Runset(**TARGET,name=title,filters=[expr.Metric("name").isin([runs[a].id for a in arms])])
        panels=[]
        for i,(label,key) in enumerate(items):
            place=wr.Layout((i%2)*12,(i//2)*6,12,6)
            if x:
                p=wr.LinePlot(title=label,x=x,y=[key],smoothing_factor=0,
                    title_x="Days since 19 July 2023" if x=="calendar_day" else "Training dates processed",
                    title_y=label,layout=place)
            else:
                p=wr.BarPlot(title=label,metrics=[key],orientation="v",layout=place)
            panels.append(p)
        blocks.append(wr.PanelGrid(runsets=[scope],panels=panels))
    blocks.append(wr.H2("Does training the full ranker improve on frozen v3 and T2-17?"))
    text(notes["decision"],notes["sample"])
    blocks.append(wr.H2("Stock replay on next-session bars"))
    text(notes["stock"],notes["costs"],notes["benchmark"])
    grid(ARMS,"Stock risk and return",[(label,"stock/"+k) for label,k in zip(
        ["Annualized Sharpe","Annualized Jensen alpha (%)","Maximum drawdown (%)","Cumulative return (%)"],STATS)])
    grid(ARMS,"Net stock paths",[("NAV from 1","stock_nav"),("Drawdown (%)","stock_drawdown_pct")],"calendar_day")
    for a in ARMS:
        r=s.loc[a]
        text(f"{DESC[a]} had Sharpe {r.sharpe:+.2f}, alpha {r.alpha_pct:+.2f}%, drawdown {r.drawdown_pct:.2f}% and return {r.return_pct:+.2f}% net ({r.gross_pct:+.2f}% gross, {r.stress_pct:+.2f}% stressed). {r.active:,.0f} priced allocations and {r.cash:.0f} held in cash.")
    text(notes["interpretation"],notes["risk"])
    blocks.append(wr.H2("Native option replay"))
    text(notes["native"],notes["missing"])
    blocks.append(wr.H2("Three-session stock forecasts"))
    text(notes["forecast"],notes["spread"])
    grid(ARMS,"Underlying forecast",[("Daily RankIC","signal/mean_ic"),("Net spread (bp)","signal/net_spread_bps"),
         ("80% coverage (fraction)","signal/coverage80"),("96% coverage (fraction)","signal/coverage96")])
    for a in ARMS:
        r=s.loc[a]
        text(f"{DESC[a]} had IC {r.ic:+.5f}, gross spread {r.spread_bp:+.2f} bp, net {r.net_bp:+.2f} bp, direction {r.direction:.2%} and pinball {r.pinball*1e4:.2f} bp. Coverage was {r.coverage80:.2%} and {r.coverage96:.2%}, with {r.crossed:.0f} crossing rows.")
    blocks.append(wr.H2("Paired changes and decision thresholds"))
    text(notes["uncertainty"])
    grid(NEW,"Matched changes",[(f"{metric} vs {DESC[b]}","vs_"+b+"/"+key)
        for b in ARMS[:2] for metric,key in [("RankIC change","ic"),("Net spread change (bp)","net_bp")]])
    for b in ARMS[:3]:
        text(contrast(d,b))
        if b!="Rank":
            g=gates(d,b)
            low=min(d.loc[a+"-"+b,"ic"] for a in NEW)
            text(f"Mean gain above zero {flag(g['gain'])}. Positive lower IC bound {flag(g['bound'])}. "
                 f"All seeds positive {flag(g['seeds'])} (minimum {low:+.5f}). Loss increase at most 2% {flag(g['loss'])}.")
    blocks.append(wr.H2("Unfrozen training and validation"))
    text(notes["fit"],notes["objective"],notes["split"])
    grid(NEW,"Fixed epoch one",[("Training pinball (bp)","train_pinball_bp"),("Validation sample pinball (bp)","monitor_pinball_bp"),
        ("Pair loss","pair_loss"),("Gradient norm before clipping","gradient_norm")],"optimizer_step")
    for a in NEW:
        info=json.loads((location(a)/"metrics.json").read_bytes())
        history=curves(a)
        text(f"{DESC[a]} ended at {info['validation']['pinball']*1e4:.2f} bp full validation pinball. Monitor loss moved from {history[0]['monitor_pinball_bp']:.2f} to {history[-1]['monitor_pinball_bp']:.2f} bp.")
    text(notes["caution"],notes["limits"],notes["budget"],notes["followup"])
    blocks.append(wr.H2("Run provenance"))
    for a,r in runs.items():
        blocks.append(wr.P([wr.Link(text=f"{DESC[a]} / {r.id}",url=r.url)]))
    text("Design SHA-256 "+digest(DESIGN),"Evaluation SHA-256 "+digest(OUT/"evaluation.json"))
    return blocks


def flag(condition):
    return "pass" if condition else "fail"


def verify_blocks(saved, blocks):
    from wandb_workspaces.reports import v2 as wr
    def key(value):
        return getattr(value,"name",value)
    def text_parts(value):
        if isinstance(value,list):
            return tuple(x for v in value for x in text_parts(v))
        if isinstance(value,wr.Link):
            return ((value.text,value.url),)
        return (str(value),) if value else ()
    def signature(items):
        out = []
        for b in items:
            if isinstance(b,wr.PanelGrid):
                assert len(b.runsets)==1
                runset = b.runsets[0]
                panels = []
                for p in b.panels:
                    if isinstance(p,wr.LinePlot):
                        panels.append(("line",p.title,key(p.x),*[key(k) for k in p.y]))
                    elif isinstance(p,wr.BarPlot):
                        panels.append(("bar",p.title,*[key(k) for k in p.metrics]))
                    else:
                        raise ValueError("Unexpected report panel")
                out.append((runset.entity,runset.project,str(runset.filters),panels))
            elif isinstance(b,(wr.P,wr.H2)) and b.text:
                out.append((type(b).__name__,text_parts(b.text)))
        return out
    a,b = signature(saved.blocks),signature(blocks)
    if saved.title!=TITLE or saved.entity!=TARGET["entity"] or saved.project!=TARGET["project"]:
        raise ValueError("Unexpected report scope")
    if a!=b:
        for actual,expected in zip(a,b):
            if actual!=expected:
                raise ValueError(f"Report readback differs {actual} {expected}")
        raise ValueError(f"Block count {len(a)} vs {len(b)}")
    return a


def publish():
    from wandb_workspaces.reports import v2 as wr
    payload=payloads()
    upload(payload)
    runs=readback(payload)
    blocks=narrative(runs)
    if not URL.exists():
        report=wr.Report(**TARGET,title=TITLE,width="fluid",blocks=blocks,
            description="Three seeds, three controls and Rust replay on reconstructed 2023 development dates.")
        report.save(draft=False)
        url=report.url.replace("?--","%3F--").replace("|","%7C")
        URL.write_text(url)
    url=URL.read_text().strip()
    saved=wr.Report.from_url(url)
    signature=verify_blocks(saved,blocks)
    path=OUT/"verified-report.json"
    path.write_text(json.dumps(signature,indent=2))
    log(phase="report",status="verified",report_url=url,report_sha256=digest(path),run_ids=json.loads(IDS.read_bytes()))
    print("Verified",url,flush=True)


if __name__=="__main__":
    publish()
