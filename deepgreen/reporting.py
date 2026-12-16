"""Publish a run-scoped demo Report, verify W&B readback, then render its PDF."""
import argparse
import json
import math
from pathlib import Path
import re
import time

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen.canvas import Canvas

from Research.wandb_backtest import configure_wandb
from .build import digest
from .demo import STUDY

CURVES = ["train/rmse_bp", "val/rmse_bp", "val/flat_rmse_bp"]
SCALARS = ["signal/mean_ic", "signal/mean_spread_bps", "signal/matched_outcomes"]
TITLE = "DeepGreen demo - Three-session stock forecasts"


def sections(run, history):
    """Study-specific interpretation. Keep demonstration results out of registered arms."""
    c, s = run.config, run.summary
    if c["study"] != STUDY or run.state != "finished" or s["backtest/chronology_verified"] != 1:
        raise ValueError("Expected a finished, chronology-checked demo run")
    if len(history) != c["epochs"] or [x["epoch"] for x in history] != list(range(1, c["epochs"]+1)):
        raise ValueError("Incomplete learning curves")
    for k in CURVES:
        if not math.isclose(history[-1][k], s[k], rel_tol=1e-6):
            raise ValueError("History differs from summary")
    if s["capped/trade_count"] or s["uncapped/trade_count"]:
        raise ValueError("Price-only demo unexpectedly traded")
    diff = s[CURVES[1]]-s[CURVES[2]]
    direction = "lower" if diff < 0 else "higher" if diff > 0 else "unchanged"
    folds = "adaptive folds on the short sample" if s["composite/adaptive_windows"] else "standard folds"
    judgement = ("Ranking was poor despite the small reduction in error. "
                 if diff < 0 and s[SCALARS[0]] < 0 and s[SCALARS[1]] < 0 else "")
    return [
        ("Training and validation", [
            f"Can a linear model improve on predicting zero return? Validation error was {abs(diff):.2f} bp "
            f"{direction} than the flat forecast. This small difference has no uncertainty estimate.",
            f"The model used {c['train_rows']:,} training windows from 2016-2018 and {c['validation_rows']:,} "
            "validation windows from 2019. The 12 US stocks were selected for a software check. "
            "The last five training origins and first ten validation origins were excluded.",
            "Inputs were 1-, 5- and 20-session log returns and 20-session volatility from 128 daily bars. "
            "Training-only scaling preceded eight full-batch gradient steps at 0.1. The last step was fixed in advance.",
            f"Three-session log-return RMSE ended at {s[CURVES[0]]:.2f} bp on train and "
            f"{s[CURVES[1]]:.2f} bp on validation. The flat validation baseline was {s[CURVES[2]]:.2f} bp."
        ]),
        ("Rust replay and decision", [
            f"Daily mean Spearman RankIC was {s[SCALARS[0]]:+.4f}. The top minus bottom quintile spread "
            f"was {s[SCALARS[1]]:+.2f} bp across {s['signal/ic_dates']:,} dates. "
            f"Rust matched {s[SCALARS[2]]:,} outcomes against same-date peer returns.",
            "The forecast entered signal slot 5 after tanh scaling. The five event slots were empty. "
            "The replay used three-session simple returns minus the equal-weight peer mean. "
            "The error comparison and issuer ranking answer different questions.",
            f"Chronology passed with {s['backtest/quarantined_events']} quarantined events. "
            f"Rust used {folds}. Both ledgers recorded zero trades. "
            "No events or option chains were supplied. "
            "Contract P&L, matched controls, stress tests and concentration are inconclusive. No costs were assigned.",
            f"{judgement}Keep this as a demonstration. "
            "Annual issuer snapshots and revised SIP bars "
            "use reconstructed clocks. Passing replay chronology cannot verify those source vintages. "
            "No registered model, RL arm, outer test or final holdout was evaluated."
        ])
    ]


def publish(run_id, directory):
    import wandb
    import wandb_workspaces.reports.v2 as wr
    from wandb_workspaces import expr

    target = configure_wandb(".env")
    # W&B may mark the run finished before indexing its history and summary.
    for attempt in range(13):
        run = wandb.Api().run(f"{target['entity']}/{target['project']}/{run_id}")
        if run.state == "finished" and "backtest/chronology_verified" in run.summary_metrics:
            history = sorted(run.scan_history(keys=["epoch", *CURVES], use_cache=False),
                             key=lambda d: d["epoch"])
            if len(history) == run.config["epochs"]:
                break
        if run.state in {"failed", "crashed", "killed"} or attempt == 12:
            raise ValueError("No complete run indexed. Retry publication without retraining.")
        time.sleep(10)
    narrative = sections(run, history)
    link = directory / "report-url.txt"
    if not link.exists():
        scope = wr.Runset(**target, name="Demo only", filters=[expr.Metric("name").isin([run_id])])
        charts = [
            [wr.LinePlot(title="Return RMSE in basis points", x="epoch", y=CURVES,
                         layout=wr.Layout(0, 0, 24, 7))],
            [wr.ScalarChart(metric=k, title=t, layout=wr.Layout(i*8, 0, 8, 5))
             for i, (k, t) in enumerate(zip(SCALARS, ["Daily RankIC", "Spread (bp)", "Matched outcomes"]))]
        ]
        blocks = []
        for (heading, paragraphs), panels in zip(narrative, charts, strict=True):
            blocks.extend([wr.H2(heading), *(wr.P(p) for p in paragraphs[:2]),
                           wr.PanelGrid(runsets=[scope], panels=panels), *(wr.P(p) for p in paragraphs[2:])])
        blocks.extend([wr.H2("Provenance"), wr.P(run.url),
                       wr.P(f"Rust dc529b2 | Data {run.config['dataset_sha256']}"),
                       wr.P(f"Model {run.config['model_sha256']} | Replay {run.summary['replay_sha256']}")])
        report = wr.Report(**target, title=TITLE, width="fluid", blocks=blocks,
                           description="Exploratory software check. No production or locked evaluation.")
        report.save(draft=False)
        link.write_text(report.url)
    url = link.read_text().strip()
    print(url, flush=True)
    saved = wr.Report.from_url(url)
    if saved.title != TITLE:
        raise ValueError("Wrong report title")
    text = [b.text for b in saved.blocks if isinstance(b, (wr.P, wr.H2)) and b.text]
    grids = [b for b in saved.blocks if isinstance(b, wr.PanelGrid)]
    if len(grids) != 2 or any(run_id not in str(g.runsets[0].filters) for g in grids):
        raise ValueError("Report lost its run binding")
    if ([k.name for k in grids[0].panels[0].y] != CURVES or
            [p.metric.name for p in grids[1].panels] != SCALARS):
        raise ValueError("Report metric mismatch")
    if text[:10] != [t for name, ps in narrative for t in [name, *ps]]:
        raise ValueError("Report narrative changed")
    pdf = Path("Research")/f"{STUDY}-validation-{run_id}.pdf"
    export(pdf, text, history, run, url)
    from pypdf import PdfReader
    pages = PdfReader(pdf).pages
    if len(pages) != 2 or not all(run_id in p.extract_text() for p in pages):
        raise ValueError("Incomplete PDF")
    record = dict(run_id=run.id, report=url, pdf=str(pdf), sha256=digest(pdf),
                  status="demo", registered_trials=0, replay_sha256=run.summary["replay_sha256"])
    (directory/"publication.json").write_text(json.dumps(record, indent=2))
    print(pdf)


def export(pdf, text, history, run, url):
    """Static export of verified Report blocks and the linked run's numerical series."""
    canvas = Canvas(str(pdf), pagesize=letter)
    canvas.setTitle(TITLE)
    canvas.setAuthor("DeepGreen Research")
    ink, green, gray, amber = "#112D36", "#007562", "#455F69", "#AA4F13"

    def label(x, y, value, size=10, color=ink, bold=False):
        canvas.setFillColor(HexColor(color))
        canvas.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        canvas.drawString(x, y, str(value))

    def rule(x, y, end, color="#CADCD9", width=0.7):
        canvas.setStrokeColor(HexColor(color))
        canvas.setLineWidth(width)
        canvas.line(x, y, end, y)

    def paragraph(y, value):
        for line in simpleSplit(value, "Helvetica", 11, 508):
            label(52, y, line, 11)
            y -= 15
        return y-11

    def chart():
        low = math.floor(min(r[k] for r in history for k in CURVES))-1
        high = math.ceil(max(r[k] for r in history for k in CURVES))+1
        label(52, 490, "Three-session return error", 14, ink, True)
        label(415, 490, "RMSE  /  BASIS POINTS", 9, gray, True)
        for i in range(5):
            y = 347 + i*24
            rule(90, y, 552)
            label(53, y-3, f"{low+(high-low)*i/4:.1f}", 9, gray)
        for k, color, name, left in zip(CURVES, [ink, green, amber],
                                        ["Training", "Validation", "Flat forecast"], [90, 225, 360]):
            rule(left, 464, left+15, color, 2)
            label(left+21, 461, name, 9, color, True)
            points = [(90+462*i/(len(history)-1), 347+96*(r[k]-low)/(high-low))
                      for i, r in enumerate(history)]
            canvas.setStrokeColor(HexColor(color))
            canvas.setLineWidth(1.8)
            for p, q in zip(points, points[1:]):
                canvas.line(*p, *q)
            for x, y in points:
                canvas.setFillColor(HexColor(color))
                canvas.circle(x, y, 2.2, fill=1, stroke=0)
        for r, (x, _) in zip(history, points):
            label(x-3, 331, r["epoch"], 9, gray)
        label(309, 312, "Epoch", 9, gray)

    for i in range(2):
        heading, a, b, c, d = text[5*i:5*i+5]
        rule(52, 751, 560, green, 3)
        label(52, 727, "DEEPGREEN    /    RESEARCH", 10, green, True)
        label(368, 727, "DEMO     /     VALIDATION ONLY", 10, amber, True)
        label(52, 686, heading, 26, ink, True)
        label(52, 661, "Three-session stock forecasts    /    Linear regression    /    Rust dc529b2", 11, gray)
        end = paragraph(paragraph(623, a), b)
        if end < 500:
            raise ValueError("Intro exceeds layout")
        if not i:
            chart()
        else:
            for j, (name, fmt) in enumerate([("MEAN RANK IC", "+.4f"), ("SPREAD (BP)", "+.2f"),
                                              ("MATCHED OUTCOMES", ",")]):
                x = 52+j*173
                rule(x, 474, x+158, green, 2)
                label(x, 452, name, 9, gray, True)
                label(x, 414, format(run.summary[SCALARS[j]], fmt), 24, ink, True)
            label(52, 373, "Capped ledger     0 fills                Uncapped ledger     0 fills", 12, ink, True)
            label(52, 349, "Contract evidence unavailable", 11, amber, True)
        end = paragraph(paragraph(283, c), d)
        if end < 127:
            raise ValueError("Conclusion exceeds layout")
        for j, (key, value) in enumerate([("Data", run.config["dataset_sha256"]),
                                         ("Model", run.config["model_sha256"]),
                                         ("Replay", run.summary["replay_sha256"])]):
            label(52, 112-12*j, key+"    "+value, 8, gray)
        rule(52, 70, 560)
        for x, title, dest in [(52, "Open W&B Report", url), (230, f"Run {run.id}", run.url)]:
            label(x, 49, title, 10, green, True)
            canvas.linkURL(dest, (x, 44, x+145, 63), relative=0)
        label(510, 49, f"0{i+1} / 02", 10, gray, True)
        canvas.showPage()
    canvas.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.parse_args()
    directory = Path("reports")/STUDY
    rid = (directory/"run.txt").read_text().strip()
    if not re.fullmatch("[a-zA-Z0-9_-]+", rid):
        raise ValueError("Invalid run ID")
    publish(rid, directory)
