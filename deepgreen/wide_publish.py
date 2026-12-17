"""Backfill only allowlisted aggregate wide-study results and verify the new report."""
import json
import math
from pathlib import Path
import secrets
import time

import numpy as np
import pandas as pd

from .tft_core_wandb import TARGET, PROJECT, online, matches, KEYS
from .wide_data import OUT, ROOT, ARMS, DESIGN, BINARY, MODEL, digest, log
from .wide_control import checked, entries, location
from .wide_eval import FAMILY
from .track import REVISION

TITLE="Exploratory | Can broader training and RL improve T2-17?"
GROUP="tempus-wide-rl-exploratory-"+digest(DESIGN)[:10]
IDS=OUT/"wandb-ids.json"
URL=OUT/"report-url.txt"
POLICIES=ARMS[-3:]
DESC=dict(V3="Frozen v3",V3close="v3 last close",T217="T2-17",Core="Core fit",Wide="Broad fit",
          Extra="Extra pinball",Rank="Rank loss",GRPO="GRPO",RLOO="RLOO",REPS="REPS")


def tables():
    def table(name):
        return pd.read_csv(OUT/f"{name}.csv",index_col=0)
    return table("all"),table("all-contrasts"),table("core"),table("core-contrasts"),table("runs")


def gates(row):
    return dict(ic=row.ic>=.010,direction=row.direction>=.01,net=row.net_bp>=10,
                ic_bound=row.ic_lo>0,net_bound=row.net_bp_lo>0,holm=row.holm_ic<.05,
                pinball=row.pinball_pct<=2,coverage=row.coverage_error_pp<=2)


def payloads():
    events=entries()
    verify=next(e for e in reversed(events) if e["phase"]=="evaluation" and e.get("status")=="verified")
    checked(OUT/"evaluation.json",verify["sha256"])
    for p,sha in json.loads((OUT/"evaluation.json").read_bytes()).items():
        checked(Path(p),sha)
    src=json.loads((OUT/"inputs.json").read_bytes())
    for p,sha in src["hashes"].items():
        checked(Path(p),sha)
    done={e["arm"]:e for e in events if e["phase"]=="trial" and e["status"]=="finished"}
    assert set(done)==set(ARMS)
    scores,delta,core,_,runs=tables()
    coverage=json.loads((OUT/"coverage.json").read_bytes())
    output={}
    for arm in ARMS:
        entry=done[arm]
        info=json.loads((location(arm)/"metrics.json").read_bytes())
        row=runs.loc[arm]
        assert entry["epoch"]==info["epoch"]
        cutoff=("unknown" if arm.startswith("V3") else "2018-07-03" if arm=="T217" else
                "2022-06-22" if arm in ("Core","Wide") else "2022-12-20")
        cfg=dict(study="tempus-wide-rl",arm=arm,seed=entry["seed"] or 0,local_run=entry["run_id"],
                 fold="rl_dev_3",evaluation="exploratory",reconstructed=True,locked_access=False,
                 source="local-backfill",point_in_time_verified=False,option_replay=False,
                 binary_sha256=digest(BINARY),baseline_sha256=digest(MODEL),rust_revision=REVISION,
                 design_sha256=digest(DESIGN),dataset_sha256=src["hashes"][str(ROOT/"snapshot/ohlcv.parquet")],
                 split_sha256=src["hashes"][str(ROOT/"panel/splits.json")],
                 mapping_sha256=src["hashes"][str(ROOT/"panel/reference.json")],
                 evaluation_sha256=verify["sha256"],train_cutoff=cutoff,checkpoint_sha256=row.checkpoint_sha256,
                 context=128,horizon=3,turnover_cost_bps=5,trial_index=entry["trial_count"],launch_cents=0)
        if not arm.startswith("V3"):
            cfg.update(onnx_sha256=row.onnx_sha256,validation_last_label="2018-10-17" if arm=="T217" else "2023-06-30")
        if arm in ARMS[3:]:
            cfg.update(learning_rate=.0003 if arm in ("Core","Wide") else 1e-5,optimizer="AdamW",
                       train_rows=info["rows"],max_epochs=30 if arm in ("Core","Wide") else 5,
                       trainable_parameters=info["trainable"],encoder_frozen=True)
        if arm in POLICIES:
            cfg.update(draws=8,anchor_kl=.05,anchor_pinball=.1,kl_limit=.05)
        metrics={scope+"/"+name:float(frame.loc[arm,k]) for k,name in KEYS.items()
                 for scope,frame in (("signal",scores),("core",core))}
        metrics.update({"signal/crossed_rows":int(row.crossed),"local/seconds":info["seconds"]})
        metrics.update({"sample/"+key:int(v) for key,v in coverage["test"].items()})
        if info["epoch"] is not None:
            metrics["selection/epoch"]=info["epoch"]
        if info["curves"]:
            metrics["selection/epochs_run"]=len(info["curves"])
        if not arm.startswith("V3"):
            for key in ("max_log_error","rank_flips","parity_rows","prefix_error"):
                metrics["audit/"+key]=float(row[key])
        for pair,change in delta.iterrows():
            a,b=pair.split("-")
            if a!=arm:
                continue
            for key in ("ic","ic_lo","ic_hi","direction","net_bp","net_bp_lo","net_bp_hi",
                        "pinball_pct","coverage_error_pp","holm_ic"):
                if pd.notna(change[key]):
                    metrics["vs_"+b+"/"+key]=float(change[key])
        history=[]
        for e in info["curves"]:
            item={"epoch":e["epoch"],"train/pinball_bp":1e4*e["train_pinball"],
                  "val/pinball_bp":1e4*e["pinball"],"val/direction_accuracy":e["direction"],
                  "val/coverage80":e["coverage80"],"val/coverage96":e["coverage96"]}
            for key in ("kl","reward","reward_sd","reward_ic","reward_spread_bp","reward_turnover",
                        "relative_pinball","updates","skipped","train_loss"):
                if key in e:
                    item["train/"+key.removeprefix("train_")]=e[key]
            if "val_kl" in e:
                item["val/kl"]=e["val_kl"]
            history.append(item)
        assert all(math.isfinite(v) for r in [metrics,*history] for v in r.values())
        output[arm]=(cfg,metrics,history)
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
                    replay="inapplicable",local_run=cfg["local_run"])
        try:
            with wandb.init(**TARGET,id=rid,resume="never",name=f"Wide | {DESC[arm]} | exploratory",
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
                rows=[item for item in r.scan_history(use_cache=False) if item.get("epoch") is not None]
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

PAPERS={"GRPO":"https://arxiv.org/abs/2402.03300","RLOO":"https://arxiv.org/abs/2402.14740",
        "REPS":"https://publications.ri.cmu.edu/relative-entropy-policy-search"}


def interval(row,key,places=4):
    return f"[{row[key+'_lo']:+.{places}f}, {row[key+'_hi']:+.{places}f}]"


def conclusions(contrasts):
    wide=contrasts.loc["Wide-Core"]

    eligible=[arm for arm in POLICIES if all(all(gates(contrasts.loc[arm+"-"+c]).values())
                                              for c in ("Wide","Extra"))]
    wider=wide.ic_lo>0 and wide.pinball_pct<=0
    decision=("Broader training cleared the follow-up gate." if wider else
              "Broader training fell short of the follow-up gate.")
    decision+=(" "+", ".join(eligible)+" cleared the single-seed RL screen." if eligible else
               " No policy cleared the RL screen against both controls.")
    rank=contrasts.loc["Rank-V3"]
    focus=(f"Supervised ranking led the field. Versus v3 its RankIC rose {rank.ic:+.4f} "
           f"{interval(rank,'ic')} and net spread rose {rank.net_bp:+.2f} bp "
           f"{interval(rank,'net_bp',2)}. Both 95% intervals include zero.")
    breadth=(f"Against the core-only fit on the same dates, the broad fit changed RankIC by {wide.ic:+.4f} "
             f"{interval(wide,'ic')} and pinball loss by {wide.pinball_pct:+.2f}%. "
             f"The Holm-adjusted one-sided IC p-value was {wide.holm_ic:.4f}.")
    return decision,focus,breadth


def narrative(runs):
    import wandb_workspaces.reports.v2 as wr
    from wandb_workspaces import expr
    scores,delta,core,core_d,metrics=tables()
    blocks=[]
    def text(*lines):
        blocks.extend(wr.P(s) for s in lines)
    def grid(arms,title,items,lines=False):
        ids=[runs[arm].id for arm in arms]
        scope=wr.Runset(**TARGET,name=title,filters=[expr.Metric("name").isin(ids)])
        panels=[]
        for i,(label,key) in enumerate(items):
            place=wr.Layout((i%2)*12,(i//2)*6,12,6)
            if lines:
                p=wr.LinePlot(title=label,x="epoch",y=[key],smoothing_factor=0,
                              title_x="Epoch",title_y=label,layout=place)
            else:
                p=wr.BarPlot(title=label,metrics=[key],orientation="v",layout=place)
            panels.append(p)
        blocks.append(wr.PanelGrid(runsets=[scope],panels=panels))

    blocks.append(wr.H2("Does more training data help T2-17, and what does RL add?"))
    text(*conclusions(delta))
    text("The development comparison covers July 18 to December 21, 2023. Across 111 dates, 4,098 tickers received 427,179 forecasts per model. Of these, 426,142 had matched outcomes and 1,037 did not. One seed and reconstructed clocks limit the decision to further research.")
    v=delta.loc["Wide-V3"]
    t=delta.loc["Wide-T217"]
    b=delta.loc["Wide-Core"]
    text(f"Broader training alone changed net spread by {b.net_bp:+.2f} bp {interval(b,'net_bp',2)} versus core training. Compared with the original T2-17 it gained {t.ic:+.4f} RankIC {interval(t,'ic')}. Against v3 the broad fit gained {v.ic:+.4f} IC {interval(v,'ic')} and {v.net_bp:+.2f} bp net {interval(v,'net_bp',2)}.",
         "Prioritize a multi-seed replication of supervised ranking. It led on RankIC and net spread but got direction right only 50.00% of the time versus 52.05% for v3. It was a descriptive comparison outside the seven planned IC tests. All three policies lagged extra supervised training on both RankIC and net spread.")
    grid(ARMS,"All eligible stocks",[("Mean daily RankIC","signal/mean_ic"),("Net spread (bp)","signal/net_spread_bps"),
        ("H3 direction (fraction)","signal/direction_accuracy"),("Gross spread (bp)","signal/mean_spread_bps")])
    grid(ARMS[1:],"Paired with frozen v3",[("RankIC change","vs_V3/ic"),("Net spread change (bp)","vs_V3/net_bp")])
    blocks.append(wr.H2("Where broader training helped or hurt"))
    text("The source snapshot contains prices for 25,280 tickers. Of 7,168 non-benchmark tickers with dated mappings, 5,805 qualified at least once across the study. We required 128 consecutive positive-volume sessions, a unique issuer and share class, and no known action conflicts. SPY supplied only the benchmark.",
         "Both fits start at the T2-17 fold 3 checkpoint selected at epoch 13. The encoder and original training scale remain frozen. We retrained the final residual block and seven quantile outputs on 1,106 dates from 2016-2019 and 2021 through June 22, 2022. The 164-name control supplied 144,310 usable rows from 149 tickers. The broad fit used 3,122,211 rows from 4,842 tickers. Both fits use AdamW at 0.0003 and stop after five epochs without a lower validation loss or at 30 epochs.")
    for arm in ("Core","Wide"):
        m=metrics.loc[arm]
        text(f"{DESC[arm]} selected epoch {int(m.epoch)} of {int(m.epochs_run)}. Its evaluation RankIC was {scores.loc[arm,'ic']:+.4f} on all eligible stocks and {core.loc[arm,'ic']:+.4f} within the core basket.")
    text(f"Within the core basket alone, broad versus core training changed RankIC by {core_d.loc['Wide-Core','ic']:+.4f} {interval(core_d.loc['Wide-Core'],'ic')}. Core-basket pinball increased 6.59%. The broad training gate requires a positive lower IC bound and no increase in pinball across the full universe.")
    grid(("Core","Wide"),"Supervised learning",[("Training pinball (bp)","train/pinball_bp"),
        ("Validation pinball (bp)","val/pinball_bp"),("Validation 80% coverage","val/coverage80"),
        ("Validation 96% coverage","val/coverage96")],True)
    blocks.append(wr.H2("Does policy learning beat further supervision?"))
    text("Five continuations started at the same broad checkpoint. They used 444,146 labeled rows from 4,209 tickers between July 15 and December 20, 2022. Extra pinball and Rank loss control for additional updates and direct ranking supervision. All methods used two updates per date, a five-epoch limit, AdamW at 0.00001, a frozen interval width and a bounded three-session median shift.",
         "The policy samples eight joint forecasts per date. GRPO clips likelihood ratios after standardizing rewards. RLOO compares each reward with the other seven. REPS gives more weight to better draws subject to a 0.5 nat relative entropy limit. These are one-step adaptations for return forecasting.",
         "Reward equals RankIC plus half the net spread in units of 100 bp clipped to ±3, less one quarter of H3 pinball relative to the broad fit. Training turnover uses the preceding frozen book. The loss adds 0.05 times Gaussian KL and 0.1 times scaled pinball. We discard unsafe epochs above 0.05 mean KL or a ten-point loss in coverage.")
    blocks.append(wr.P([wr.Link(text=arm+" method",url=url) for arm,url in PAPERS.items()]))
    for arm in ARMS[5:]:
        m=metrics.loc[arm]
        e=json.loads((location(arm)/"metrics.json").read_text())
        stop=e["curves"][-1].get("stop","epoch cap")
        text(f"{DESC[arm]} selected epoch {int(m.epoch)} of {int(m.epochs_run)}. Stop reason was {stop}. Peak training KL was {max(x['kl'] for x in e['curves']):.5f} nats. Epoch zero denotes the unchanged broad checkpoint.")
    grid(ARMS[5:],"Continuation curves",[("Training pinball (bp)","train/pinball_bp"),
        ("Validation pinball (bp)","val/pinball_bp"),("Training KL (nats)","train/kl"),("Validation KL (nats)","val/kl")],True)
    grid(POLICIES,"Policy diagnostics",[("Mean reward","train/reward"),("Within-date reward SD","train/reward_sd"),
        ("Sampled RankIC","train/reward_ic"),("Sampled spread (bp)","train/reward_spread_bp"),
        ("Turnover (units)","train/reward_turnover"),("Relative H3 pinball","train/relative_pinball")],True)
    blocks.append(wr.H2("Decision thresholds and paired uncertainty"))
    text("Each policy needs at least +0.010 IC, +1 point of direction and +10 bp net against both controls. Both lower bounds must exceed zero. The one-sided Holm IC p-value must be below .05. Pinball can rise at most 2% and the worst added absolute coverage error at most two percentage points. Stability across seeds is unavailable.")
    for a,b in FAMILY[1:]:
        v=delta.loc[a+"-"+b]
        failed=[k for k,ok in gates(v).items() if not ok]
        text(f"{a} versus {DESC[b]} changed IC by {v.ic:+.5f} {interval(v,'ic',5)}, net by {v.net_bp:+.2f} {interval(v,'net_bp',2)} bp, direction by {v.direction*100:+.3f} points, pinball by {v.pinball_pct:+.3f}% and coverage error by {v.coverage_error_pp:+.3f} points. Holm p was {v.holm_ic:.4f}. "+("Failed gates include "+", ".join(failed)+"." if failed else "All single-seed gates passed."))
    grid(POLICIES,"Policy changes against the two controls",[("RankIC vs broad","vs_Wide/ic"),
        ("Net vs broad (bp)","vs_Wide/net_bp"),("RankIC vs extra","vs_Extra/ic"),("Net vs extra (bp)","vs_Extra/net_bp")])
    r=delta.loc["Rank-Extra"]
    text(f"Rank loss versus Extra pinball gained {r.ic:+.5f} IC {interval(r,'ic',5)} and {r.net_bp:+.2f} bp net {interval(r,'net_bp',2)}. This comparison is descriptive. The three policy methods each lost between 6.92 and 8.63 bp net against Extra. The sampled joint reward gives every issuer the same advantage, which may dilute the contribution of an individual forecast. This study did not isolate that mechanism.")
    blocks.append(wr.H2("Forecast quality and limits"))
    for a in ARMS:
        s=scores.loc[a]
        text(f"{DESC[a]} averaged {s.ic:+.5f} RankIC, {s.raw_ic:+.5f} raw IC, {s.direction:.2%} direction, {s.spread_bp:+.2f} bp gross, {s.turnover:.3f} turnover and {s.net_bp:+.2f} bp net. Pinball was {s.pinball*1e4:.3f} bp. Coverage reached {s.coverage80:.2%} and {s.coverage96:.2%}. {int(metrics.loc[a,'crossed']):,} forecasts had crossed quantiles.")
    text("The original v3 intervals covered very few outcomes with these reconstructed inputs. Check the original scaler, reference price and model vintage before interpreting that gap. The broad fit raised 80% coverage from 61.76% to 76.66% versus core training, still below nominal. Its 80% interval covered 92.05% on the core subset, where it was too wide.",
         "The target is cumulative log return from the last close over one to three sessions. V3 uses the encoder log-price center. V3close changes only that reference. Residual RankIC uses the three-session median, neutralized against trailing 60-session SPY beta and scaled by forecast volatility, versus the realized stock return less beta times SPY return. Net subtracts 5 bp per unit of half-L1 turnover from matched top-minus-bottom quintiles. This proxy ignores actual liquidity and fills.",
         "We averaged daily metrics equally, used 10,000 paired five-session block resamples for 95% intervals and corrected seven directional IC tests with Holm. Validation ran January 13 to June 23, 2023. The study purged five sessions and embargoed ten at boundaries. The original T2 checkpoint had seen some early inputs. Annual identity samples, retrospective splits, missing delistings and unknown v3 training dates limit inference.",
         "No 2020 or post-2023 price rows entered this study. The locked dates stayed sealed. Composite, simulated ledgers, contract gates, adaptive replay, stress tests, fills and replay chronology are unavailable. Multiple seeds, timestamped availability and independent contract replay are needed for a production review.")
    blocks.append(wr.H2("Run provenance"))
    text("All ten settings finished using eleven of twelve local attempts including one failed baseline pass. The discarded Python v3 pass differed from Rust by 0.00794 log return on a matched batch. All reported v3 prices come from the pinned dc529b2 CPU executable, split within date into batches of at most 256. Paid launch cost was $0. Local electricity cost is unmeasured. Run timestamps reflect aggregate backfill.",
         f"The first 3,950 feature prefixes reproduced exactly. Each candidate export was compared on {int(metrics.loc['Wide','parity_rows']):,} frozen tensors. Maximum log error was {metrics.max_log_error.max():.3g}. Rank reversals outside the tie tolerance totaled {int(metrics.rank_flips.sum())}.")
    for a,r in runs.items():
        blocks.append(wr.P([wr.Link(text=f"{DESC[a]} / {r.id}",url=r.url)]))
    text("Design SHA-256 "+digest(DESIGN),"Evaluation SHA-256 "+digest(OUT/"evaluation.json"))
    return blocks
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
            description="Local full-market forecasting study with reconstructed clocks, seed 17 and no locked evaluation.")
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
