"""Publish only audited, aggregate core164 metrics. Never train or upload source data."""
import json
import math
import os
import secrets
from pathlib import Path
import time

import pandas as pd

from Research.wandb_backtest import configure_wandb
from .build import digest
from .track import REVISION

OUT = Path("reports/tempus-v1/core164")
TARGET = dict(entity="taltmann0818-wake-forest-university", project="DeepGreen")
PROJECT = "/".join(TARGET.values())
GROUP = "tempus-v1-exploratory-core164-053df3cc"
TITLE = "Exploratory - T2 versus frozen Tempus v3 across the 164-symbol core list"
RUNS = {"T0-frozen":0, "T2-17":17, "T2-29":29, "T2-43":43}
FOLDS = ("tft_1","tft_2","tft_3")
KEYS = dict(ic="mean_ic", raw_ic="raw_ic", direction="direction_accuracy", spread_bp="mean_spread_bps",
            turnover="turnover", net_bp="net_spread_bps", pinball="pinball", coverage80="coverage80",
            coverage96="coverage96")
URL_FILE = OUT/"report-url.txt"
ID_FILE = OUT/"wandb-ids.json"


def ledger():
    return [json.loads(line) for line in (OUT/"ledger.jsonl").read_text().splitlines()]


def append(**fields):
    from datetime import datetime, timezone
    with (OUT/"ledger.jsonl").open("a") as fp:
        print(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(),phase="wandb_publication",
                              trial_count=4,remaining=0,launch_cost_cents=0,locked_access=False,
                              **fields),allow_nan=False),file=fp)


def payloads():
    log = ledger()
    latest = next(v for v in log if v["phase"]=="exploratory_report" and v["status"]=="verified")
    manifest = OUT/"report-sha256.json"
    assert digest(manifest)==latest["manifest_sha256"]
    files = json.loads(manifest.read_bytes())
    for k, sha in files.items():
        if digest(Path(k))!=sha:
            raise ValueError(f"Changed evaluation file {k}")
    done = {(r["run_id"],r["fold"]):r for r in log if r["phase"]=="exploratory" and r["status"]=="finished"}
    assert len(done)==12 and not any(r.get("failure") for r in log if r["phase"]=="exploratory")
    source = json.loads((OUT/"data.json").read_bytes())["files"]
    split = json.loads(Path("data/sip-20261215/panel/splits.json").read_bytes())
    assert digest(Path("data/sip-20261215/panel/splits.json"))==source["data/sip-20261215/panel/splits.json"]
    seed_rows = pd.read_csv(OUT/"seeds.csv", index_col=["arm","seed"])
    folds = pd.read_csv(OUT/"folds.csv",index_col=["arm","seed","fold"])
    delta = pd.read_csv(OUT/"contrasts.csv",index_col=0).loc["T2-T0"]
    baseline = done["T0-frozen","tft_1"]["hashes"]
    results = {}
    for name,seed in RUNS.items():
        arm = name.split("-")[0]
        cfg = dict(study="tempus-v1", evaluation="exploratory-core164", arm=arm, seed=seed,
                   local_run=name, source="local-backfill", reconstructed=True, point_in_time_verified=False,
                   locked_access=False, option_replay=False, rust_revision=REVISION, core_symbols=164,
                   context=128, encoder=30, horizon=3, turnover_cost_bps=5, fold_count=3, launch_cents=0,
                   evaluation_sha256=digest(manifest), binary_sha256=baseline["DeepGreen"],
                   baseline_sha256=baseline["tft_20250628_122613_6d872b_fp8.onnx"],
                   dataset_sha256=source["data/sip-20261215/snapshot/ohlcv.parquet"],
                   reference_sha256=source["data/sip-20261215/panel/reference.json"],
                   split_sha256=source["data/sip-20261215/panel/splits.json"],
                   proposal_sha256=source["Research/tft_architecture_rl_experiment.md"],
                   code_sha256=files["deepgreen/tft_train.py"], protocol_sha256=files[str(OUT/"protocol.md")])
        if seed:
            cfg.update(width=64, heads=4, optimizer="AdamW", learning_rate=.0003, dropout=.1,
                       max_epochs=30, patience=5, batch_dates=8)
        metrics = {"signal/"+k:float(seed_rows.loc[(arm,seed),col]) for col,k in KEYS.items()}
        metrics.update({"signal/matched_outcomes":25847, "signal/ic_dates":189,"signal/issuers":138,
                        "signal/forecasts":25853,"signal/missing_outcomes":6})
        if seed:
            for col in ("ic","direction","net_bp","pinball"):
                metrics["paired/"+col] = float(seed_rows.loc[(arm,seed),col]-seed_rows.loc[("T0",0),col])
                for suffix in ("","_lo","_hi"):
                    metrics["pooled_t2_minus_t0/"+col+suffix] = float(delta[col+suffix])
        history = {}
        for f in FOLDS:
            local = done[name,f]
            assert (local["arm"],local["seed"] or 0)==(arm,seed)
            folder = OUT/name/f
            for key in ["predictions.npz","metrics.json","best.pt" if seed else "prices.npy"]:
                if digest(folder/key)!=local["hashes"][key]:
                    raise ValueError(f"Changed {name} {f} {key}")
            info = json.loads((folder/"metrics.json").read_bytes())
            cfg[f+"_predictions_sha256"] = local["hashes"]["predictions.npz"]
            cfg[f+"_checkpoint_sha256"] = local["hashes"]["best.pt"] if seed else cfg["baseline_sha256"]
            for col,k in KEYS.items():
                metrics[f+"/"+k] = float(folds.loc[(arm,seed,f),col])
            metrics[f+"/crossed"] = info["crossed"]
            metrics[f+"/test_rows"] = info["counts"]["test"]
            metrics[f+"/prefix_max_error"] = info["prefix_error"]
            if not seed:
                continue
            assert info["epoch"]==local["epoch"]
            cfg[f+"_last_train_origin"] = info["last_train"]
            cfg[f+"_label_deadline"] = split["folds"][f]["blocks"]["train"]["label_deadline"]
            cfg[f+"_validation_deadline"] = split["folds"][f]["blocks"]["validation"]["label_deadline"]
            check = json.loads((folder/"verification.json").read_bytes())
            assert check["checkpoint"]==cfg[f+"_checkpoint_sha256"] and not check["rank_flips"]
            cfg[f+"_onnx_sha256"] = check["onnx"]
            metrics[f+"/export_max_error"] = check["max_log_error"]
            metrics[f+"/selected_epoch"] = info["epoch"]
            metrics[f+"/epochs_run"] = len(info["curves"])
            for e in info["curves"]:
                row = history.setdefault(e["epoch"], {"epoch":e["epoch"]})
                row[f+"/train_pinball_bp"] = e["train_loss"]*info["scale"]*1e4
                row[f+"/val_pinball_bp"] = e["pinball"]*1e4
                for k in ("direction","coverage80","coverage96"):
                    row[f+"/val_"+k] = e[k]
        if not all(math.isfinite(x) for row in [metrics,*history.values()] for x in row.values()):
            raise ValueError("Nonfinite metric")
        results[name] = (cfg,metrics,list(history.values()))
    return results


def online():
    if os.getenv("WANDB_MODE")!="online" or configure_wandb(".env")!=TARGET:
        raise ValueError("Set the intended online project explicitly")
    import wandb
    return wandb


def upload(payload):
    wandb = online()
    if not ID_FILE.exists():
        ids = {name:secrets.token_hex(4) for name in RUNS}
        with ID_FILE.open("x") as fp:
            json.dump(ids,fp,indent=2)
    ids = json.loads(ID_FILE.read_bytes())
    remote = {r.id:r for r in wandb.Api(timeout=45).runs(PROJECT,filters={"group":GROUP})}
    if set(remote)-set(ids.values()):
        raise ValueError("Unexpected runs in this group")
    for name,(cfg,metrics,history) in payload.items():
        rid = ids[name]
        if rid in remote:
            if remote[rid].state!="finished":
                raise ValueError("Existing W&B run incomplete")
            continue
        settings = wandb.Settings(disable_git=True,disable_code=True,disable_job_creation=True,
                                  x_disable_meta=True,x_disable_stats=True,x_disable_machine_info=True,
                                  console="off",silent=True)
        try:
            with wandb.init(**TARGET,id=rid,resume="never",name=f"Core 164 | {name} | exploratory",
                            group=GROUP,job_type="local-exploratory-backfill",config=cfg,save_code=False,
                            tags=["exploratory","core164","reconstructed","local-backfill"],settings=settings) as job:
                assert job.id==rid and job.entity==TARGET["entity"] and job.project==TARGET["project"]
                for row in history:
                    job.log(row)
                job.log(metrics)
                link = job.url
            append(run_id=rid,local_run=name,arm=cfg["arm"],seed=cfg["seed"] or None,fold="tft_1-3",
                   status="uploaded",failure=None,url=link)
            print(name,link,flush=True)
        except BaseException as exc:
            append(run_id=rid,local_run=name,arm=cfg["arm"],seed=cfg["seed"] or None,fold="tft_1-3",
                   status="upload_failed",failure=type(exc).__name__)
            raise


def matches(value,expected):
    if isinstance(expected,float):
        return isinstance(value,(float,int)) and math.isclose(value,expected,rel_tol=1e-6,abs_tol=1e-10)
    return value==expected


def readback(payload):
    wandb = online()
    ids = json.loads(ID_FILE.read_bytes())
    indexed = {r.id:r for r in wandb.Api(timeout=45).runs(PROJECT,filters={"group":GROUP},lazy=False)}
    assert set(indexed)==set(ids.values())
    runs = {}
    for name,(cfg,metrics,hist) in payload.items():
        for i in range(10):
            r = indexed[ids[name]] if i == 0 else wandb.Api(timeout=45).run(f"{PROJECT}/{ids[name]}")
            if r.state=="finished" and "signal/mean_ic" in r.summary_metrics:
                rows = [row for row in r.scan_history(use_cache=False) if row.get("epoch") is not None]
                if len(rows)==len(hist):
                    break
            time.sleep(4)
        else:
            raise ValueError(f"Incomplete {name}")
        assert r.id==ids[name] and r.group==GROUP and r.entity==TARGET["entity"] and r.project==TARGET["project"]
        for actual,expected in [(r.config,cfg),(r.summary_metrics,metrics),*zip(rows,hist,strict=True)]:
            for key,v in expected.items():
                if not matches(actual.get(key),v):
                    raise ValueError(f"{name} mismatch for {key}")
        runs[name] = r
        print("verified",name,r.id,r.state,len(rows),flush=True)
    return runs


def blocks_for(runs):
    import wandb_workspaces.reports.v2 as wr
    from wandb_workspaces import expr
    all_runs = list(runs.values())
    seeds = all_runs[1:]
    b = all_runs[0].summary_metrics
    blocks = []

    def avg(key):
        return sum(r.summary_metrics[key] for r in seeds)/3

    def text(*lines):
        blocks.extend(wr.P(s) for s in lines)

    def grid(scope, title, panels):
        selection = wr.Runset(**TARGET,name=title,filters=[expr.Metric("name").isin([r.id for r in scope])])
        blocks.append(wr.PanelGrid(runsets=[selection],panels=panels))

    def bars(rows):
        return [wr.BarPlot(title=t,metrics=[k],orientation="v",layout=wr.Layout(i*12,0,12,6))
                for i,(t,k) in enumerate(rows)]

    blocks.append(wr.H2("Does refitting improve the three-session forecast?"))
    text("Keep T2 as an exploratory candidate. Its ranking and net spread were higher on average, but the paired 95% intervals include zero. These results do not justify replacing Tempus v3.",
         "We screened all 164 core symbols. Across 189 development dates from April 27, 2018 through January 28, 2019, 138 issuers qualified at least once. Six missing labels left 25,847 matched decisions per setting.",
         f"Daily RankIC rose from {b['signal/mean_ic']:+.4f} to {avg('signal/mean_ic'):+.4f}. Net residual spread moved from {b['signal/net_spread_bps']:+.2f} to {avg('signal/net_spread_bps'):+.2f} bp. Each T2 bar represents a separate seed.")
    grid(all_runs,"Frozen control and T2",bars([("Daily RankIC","signal/mean_ic"),
                                                  ("Net residual spread (bp)","signal/net_spread_bps")]))
    blocks.append(wr.H2("Paired changes versus the frozen graph"))
    for key,label,factor,decimals in [("ic","RankIC",1,4),("net_bp","Net spread in bp",1,2),
                                      ("direction","H3 direction in percentage points",100,2),
                                      ("pinball","Pinball loss in bp",1e4,2)]:
        values = [avg("pooled_t2_minus_t0/"+key+suffix)*factor for suffix in ("","_lo","_hi")]
        d,low,high = [format(v,f"+.{decimals}f") for v in values]
        text(f"{label} changed by {d}, with a paired 95% interval of [{low}, {high}].")
    text("We averaged paired seeds within each date and resampled five-session blocks within each fold 10,000 times. The three seeds share the same market history. All three improved net spread overall, but each lost ground in fold 2.")
    grid(seeds,"T2 paired with frozen T0",bars([("RankIC change vs T0","paired/ic"),
                                                  ("Net spread change vs T0 (bp)","paired/net_bp")]))
    blocks.append(wr.H2("Validation and checkpoint selection"))
    text("Each refit used width 64, four attention heads, one LSTM layer, AdamW at 0.0003 and eight whole dates per batch. Training stopped after five epochs without a new validation minimum, with a cap of 30. All nine fits stopped early. Seven selected a checkpoint beyond the earlier eight-epoch cap.",
         "The lines show mean pinball loss across three horizons and seven quantiles, in log-return basis points. Training loss fell while validation loss fluctuated, especially in fold 1. The first minimum determined each checkpoint.")
    for i,f in enumerate(FOLDS,1):
        vals = []
        for r in seeds:
            s = r.summary_metrics
            vals.append(f"seed {r.config['seed']} selected epoch {s[f+'/selected_epoch']} of {s[f+'/epochs_run']}")
        ic = avg(f+"/mean_ic")-b[f+"/mean_ic"]
        spread = avg(f+"/net_spread_bps")-b[f+"/net_spread_bps"]
        text(f"Fold {i} trained through the {seeds[0].config[f+'_last_train_origin']} origin. "
             +", ".join(vals).capitalize()+f". Mean RankIC changed by {ic:+.4f} and net spread by {spread:+.2f} bp.")
        grid(seeds,f"Fold {i} refits",[
            wr.LinePlot(title=f"Fold {i} {kind} pinball (bp)",x="epoch",y=[f+"/"+key+"_pinball_bp"],
                        title_x="Epoch",title_y="Basis points",smoothing_factor=0,
                        layout=wr.Layout(j*12,0,12,6))
            for j,(kind,key) in enumerate([("training","train"),("validation","val")])])
    blocks.append(wr.H2("What the comparison measures"))
    text(f"Direction accuracy was {b['signal/direction_accuracy']:.2%} for T0 and {avg('signal/direction_accuracy'):.2%} for T2. It excludes flat moves. Nominal 80% coverage rose from {b['signal/coverage80']:.2%} to {avg('signal/coverage80'):.2%}. Nominal 96% coverage rose from {b['signal/coverage96']:.2%} to {avg('signal/coverage96'):.2%}. Both T2 intervals still undercovered. Four T2 forecasts had crossed quantiles.",
         "Rust dc529b2 scored the frozen graph by date using the encoder log-price center. T2 forecasts returns from the last close. This comparison cannot isolate retraining from the change in reference price. Unknown sector and zero event features reflect missing inputs.",
         "RankIC is the daily Spearman correlation between volatility-scaled, beta-neutralized medians and residual stock returns. Each three-session residual subtracts trailing 60-session beta times the SPY return. Gross spread compares equal-weight top and bottom quintiles in the matched peer basket. Net spread deducts 5 bp per unit of half-L1 turnover, including exits. Positions reset at each fold.",
         "The revised SIP snapshot uses reconstructed availability. The frozen training cutoff is unknown. These development dates were used in the original screen. The expanding folds use a three-session purge and a five-session gap. The last permissible bar was January 31, 2019. The final 126 sessions stayed sealed.",
         "This local price study had no simulated contracts, composite, portfolio, RL update or locked evaluation. Replay chronology, adaptive replay folds, quarantines, fills, ledger P&L, controls, stress tests and contract gates are inapplicable. No deployment decision is supported.")
    blocks.append(wr.H2("Run provenance"))
    text("All four local settings finished with no missing comparisons, failed trials or paid launches. The curves and results are backfilled from verified local records. W&B run time reflects upload time. No locked outcomes or individual predictions are included.")
    for name,r in runs.items():
        blocks.append(wr.P([wr.Link(text=f"{name}  /  {r.id}",url=r.url)]))
    text(f"Dataset SHA-256 {seeds[0].config['dataset_sha256']}",
         f"Frozen graph SHA-256 {seeds[0].config['baseline_sha256']}",
         f"Evaluation SHA-256 {seeds[0].config['evaluation_sha256']}")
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
    runs = readback(payloads())
    from wandb_workspaces.reports import v2 as wr
    blocks = blocks_for(runs)
    if not URL_FILE.exists():
        report = wr.Report(**TARGET,title=TITLE,width="fluid",blocks=blocks,
                           description="Exploratory full-core comparison. Reconstructed SIP inputs, three expanding folds, no locked evaluation.")
        report.save(draft=False)
        with URL_FILE.open("x") as fp:
            fp.write(report.url)
    url = URL_FILE.read_text().strip()
    if "?--" in url:
        # The SDK leaves question marks in report titles unescaped in the generated URL.
        previous = wr.Report.from_url(url.replace("?--","%3F--").replace("|","%7C"))
        assert previous.entity==TARGET["entity"] and previous.project==TARGET["project"]
        assert previous.title=="Exploratory | Does T2 improve on frozen Tempus v3 across the 164-symbol core list?"
        previous.title = TITLE
        previous.blocks = blocks
        previous.save(draft=False)
        assert previous.url.rsplit("--",1)[1]==url.rsplit("--",1)[1]
        url=previous.url
        URL_FILE.write_text(url)
    print(url,flush=True)
    saved = wr.Report.from_url(url)
    checked = verify_blocks(saved,blocks)
    (OUT/"verified-wandb-report.json").write_text(json.dumps(checked,indent=2))
    print("Verified report text, links, scopes and 10 native panels",flush=True)
    return runs,url


def export_pdf():
    """Reuse the local charts with the audited W&B run filters and links."""
    from . import tft_core_report as local
    from .tft_report import Report
    from pypdf import PdfReader

    payloads()
    verified = json.loads((OUT/"verified-wandb-report.json").read_bytes())
    ids = json.loads(ID_FILE.read_bytes())
    url = URL_FILE.read_text().strip()
    links = [item[1][0] for item in verified if item[0]=="P" and isinstance(item[1][0],list)]
    assert [link.rsplit("/",1)[-1] for _,link in links]==list(ids.values())
    output = Path("Research")/f"tempus-v1-exploratory-{ids['T2-17']}.pdf"

    class Published(Report):
        def link(self,x,y,label,url):
            # Omit the private file links of the workstation copy.
            pass

        def start(self,title):
            super().start(title)
            Report.link(self,44,724,"W&B report",url)
            for x,name,(_,dest) in zip([137,252,363,474],RUNS,links,strict=True):
                label = "T0" if name=="T0-frozen" else name
                Report.link(self,x,724,label+" / "+ids[name],dest)

        def para(self,y,s,size=10.5):
            if self.page==1 and y==136:
                s = verified[1][1][0]+" "+verified[6][1][0]
                size = 11
            return super().para(y,s,size)

    r = Published(output)
    r.c.setTitle(TITLE)
    summary = pd.read_csv(OUT/"summary.csv",index_col=0)
    delta = pd.read_csv(OUT/"contrasts.csv",index_col=0).loc["T2-T0"]
    cov = pd.read_csv(OUT/"coverage.csv")
    fits = pd.read_csv(OUT/"fits.csv").query("arm == 'T2'").sort_values(["fold","seed"])
    curves = pd.read_csv(OUT/"learning.csv")
    daily = pd.read_csv(OUT/"daily.csv")
    local.overview(r,summary,delta,daily[daily.arm=="T0"],cov)
    local.stability(r,fits,daily,delta)
    local.curves_page(r,fits,curves)
    local.provenance(r,fits,cov,summary)
    r.c.save()
    pages = PdfReader(output).pages
    assert len(pages)==4
    for page in pages:
        assert "EXPLORATORY" in page.extract_text()
        assert {a.get_object()["/A"]["/URI"] for a in page["/Annots"]} == {url,*(v for _,v in links)}
    print(output,digest(output),flush=True)
    return output


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish",action="store_true",required=True)
    parser.parse_args()
    upload(payloads())
    publish()
    export_pdf()
