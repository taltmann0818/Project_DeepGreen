"""Export the verified 2026 NextGen TFT report PDF."""
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
from pypdf import PdfReader

from .build import digest
from .h3_data import OUT as H3_OUT, read
from .h3_publish import flag
from . import h3_publish
from .ng_data import BINARY, DESIGN, events
from .ng_publish import (DESC, OUT, TARGET, TITLE, URL, equity, narrative, table, verify_blocks,
                         study_notes, QUESTION, TRAINED, CONTROLS, concentration, curves, interval, payloads)
from .ng_replay import ALL_ARMS, CANDIDATES, FROZEN_CONTROLS
from .rank_pdf import Print as RankPrint
from .tft_report import GRAY, GREEN, INK, RED

PALETTE = {
    "V3": "#495969",
    "T217": "#99421c",
    "E29": "#2853b2",
    "T13": "#6c7a89",
    "Refit29": "#976892",
    "CFTC29": "#0e7c7b",
    "T12": "#ca821a",
    "T7T8": "#d64550",
    "T9": "#5f4bb6",
    "T11": GREEN,
    "NextGen": "#003247",
    "SPY": "#978537",
}


class Print(RankPrint):
    def start(self, title):
        if self.page:
            self.c.showPage()
        self.page += 1
        self.text(40, 35, "DEEPGREEN    /    TEMPUS NEXTGEN    /    CORRECTED QUANTILES", 8.8, GREEN, True)
        self.text(572, 35, "EXPLORATORY    /    RECONSTRUCTED CLOCKS", 8.5, RED, True, True)
        self.rule(40, 47, 572, 47)
        self.text(40, 81, title, 17.0, INK, True)
        self.rule(40, 739, 572, 739)
        self.link(40, 760, "Verified W&B report", self.url)
        self.text(300, 760, "17 DEC 2026    /    2026 HOLDOUT RELEASED", 8.4, GRAY, True)
        self.text(572, 760, f"{self.page:02d}    /    07", 9, GRAY, True, True)

    def plot_values(self, x, y, w, h, xdata, values, labels):
        all_v = np.concatenate(list(values.values()))
        lo, hi = all_v.min(), all_v.max()
        for num in np.linspace(lo, hi, 4):
            yy = y + h * (hi - num) / max(hi - lo, 1e-12)
            self.text(x + 34, yy + 3, f"{num:.2f}", 8, GRAY, right=True)
            self.rule(x + 39, yy, x + w, yy)
        for a, v in values.items():
            u = xdata[a]
            xs = x + 39 + (w - 39) * (u - u.min()) / max(u.max() - u.min(), 1e-12)
            ys = y + h * (hi - v) / max(hi - lo, 1e-12)
            col = PALETTE.get(a, INK)
            for i in range(1, len(xs)):
                self.rule(xs[i - 1], ys[i - 1], xs[i], ys[i], col, 1.7 if a == "NextGen" else 0.9)
        for i, label in enumerate(labels):
            self.text(x + 39 + (w - 39) * i / (len(labels) - 1), y + h + 13, label, 8, GRAY, right=i == len(labels) - 1)

    def legend_for(self, y, arms):
        cols = 4
        dx = 532 / cols
        for i, a in enumerate(arms):
            r, c = i // cols, i % cols
            x = 40 + c * dx
            yy = y + r * 14
            col = PALETTE.get(a, INK)
            self.rule(x, yy - 3, x + 9, yy - 3, col, 2)
            self.text(x + 12, yy, DESC.get(a, a), 8.2, col, True)


def portfolio(p, s, n):
    p.start(QUESTION)
    p.body(110, n["decision"], 151, 11)
    p.body(166, n["evidence"], 211, 10)
    p.heading(233, "Three-session stock simulation   /   January 5 to December 16, 2026")
    p.grid(256, ["Model","Sharpe","Alpha %","Max DD %","Net %","Gross %","10 bp %","Mark %"],
           [[DESC[a],f"{r.sharpe:+.2f}",f"{r.alpha_pct:+.2f}",f"{r.drawdown_pct:.2f}",
             f"{r.return_pct:+.2f}",f"{r.gross_pct:+.2f}",f"{r.stress_pct:+.2f}",f"{r.stale_pct:+.2f}"]
            for a,r in s.iterrows()], [40,193,252,319,380,443,506,571],18,9)
    p.body(482, n["sample"],521,9.8)
    p.heading(546,"Why the result remains exploratory")
    p.body(570,n["context"],610,10)
    p.body(626,n["monotone"],667,9.7)
    p.body(682,n["future"],729,9.8)


def paths(p, n):
    p.start("Daily equity and drawdown")
    eq = {a:equity(a) for a in ALL_ARMS}
    times = np.r_[0,(pd.to_datetime(eq["E29"].session)-pd.Timestamp("2026-01-05")).dt.days.values+1]
    labels = ["Jan 5","Apr 1","Jun 26","Sep 20","Dec 16"]
    navs = {a:np.r_[1.,eq[a].nav.values] for a in ALL_ARMS}
    navs["SPY"] = np.r_[1.,(1+eq["E29"].spy).cumprod()]
    dds = {a:100*(1-v/np.maximum.accumulate(v)) for a,v in navs.items()}
    p.heading(111,"Net asset value   /   initial capital = 1")
    p.plot_values(40,132,532,154,dict.fromkeys(navs,times),navs,labels)
    p.heading(335,"Decline from the previous peak (%)")
    p.plot_values(40,355,532,143,dict.fromkeys(dds,times),dds,labels)
    p.legend_for(540,list(navs))
    p.body(610,n["benchmark"],657,10)
    p.body(675,n["risk"],728,10)


def costs(p,s,n):
    p.start("Trading costs, exposure and missing marks")
    p.body(112,n["stock"],165,10)
    p.body(182,n["costs"],225,10)
    p.grid(251,["Arm","Long","Short","Skipped","Unresolved","Exposure","Fees","Borrow","Top 5","Max |beta|"],
           [[a,f"{r.long_slots:,.0f}",f"{r.short_slots:,.0f}",f"{r.omitted:.0f}",f"{r.unresolved:.0f}",
             f"{r.gross_exposure:.2%}", f"{r.fees_bp:.2f}",f"{r.borrow_bp:.2f}",f"{concentration(a):.1f}%",f"{r.max_beta:.2e}"]
            for a,r in s.iterrows()],[40,139,195,243,308,368,412,459,509,571],18,8.6)
    p.body(479,"Long and short counts are simulated stock entries. Skipped entries lacked opens. Top 5 measures the share of the sum of positive daily returns attributable to the five best sessions. Target beta is measured after hedging at the open. Realized NextGen beta was -0.078.",530,9.6)
    p.heading(554,"Native option ledgers   /   inconclusive")
    p.body(579,n["native"],632,10)
    p.body(651,n["unavailable"],722,10)


def forecasts(p,s,d,n):
    p.start("What did the models predict?")
    p.body(110,n["forecast"],160,10)
    p.grid(186,["Arm","RankIC","Raw IC","Spread bp","Sign %","Loss bp","80% band","96% band","Crossings"],
           [[a,f"{r.ic:+.5f}",f"{r.raw_ic:+.5f}",f"{r.spread_bp:+.2f}",f"{r.direction:.1%}",
             f"{1e4*r.pinball:.2f}",f"{r.coverage80:.1%}",f"{r.coverage96:.1%}",f"{r.crossed:.0f}"]
            for a,r in s.iterrows()],[40,148,208,274,325,383,444,509,571],18,8.8)
    p.body(417,n["coverage"],469,10)
    p.heading(495,"NextGen minus each control   /   mean change and 95% interval")
    p.grid(519,["Control","RankIC","Residual spread (bp)"],
           [[c,interval(r,"ic",5),interval(r,"spread_bp")] for c in CONTROLS for r in [d.loc["NextGen-"+c]]],
           [40,332,571],20,9.5)
    p.body(609,"NextGen separated winners from losers better than each control on matched forecasts. It covered 77.9% of outcomes in the central 80% band. T7T8 had a slightly higher RankIC. The improvement in forecasts did not establish a reliable gain after trading costs.",657,10)
    p.body(677,n["uncertainty"],727,9.6)


def pairs(p,d,n):
    p.start("Paired improvements and decision criteria")
    p.body(110,n["gates"],154,9.8)
    p.grid(174,["Candidate","Control","Mean net bp/day [95% interval]","Return pp","Sharpe","Test"],
           [[a,c,interval(r,"net_diff_bp"),f"{r.return_pct_diff:+.2f}",f"{r.sharpe_diff:+.2f}",flag(g[a]["beats_"+c.lower()])]
            for g in [read(OUT/"gates.json")] for a in CANDIDATES for c in CONTROLS if c!=a
            for r in [d.loc[a+"-"+c]]],[40,166,365,441,510,571],16,9)
    p.heading(574,"Which criteria passed?")
    p.body(598,"Only T7T8, T11 and NextGen passed both positive return and positive Sharpe. The other five failed both. The table tests each matched control separately. Return differences are percentage points. The confidence bounds apply to daily net differences.",649,10)
    p.body(667,"NextGen beat the point estimates for all three controls. It failed the lower-bound tests against E29 and T2-17. T11 cleared the T2-17 threshold but missed the E29 threshold. All eight candidates failed overall.",717,10)


def training(p,n):
    p.start("Selecting the checkpoint before replay")
    p.body(108,n["train"],153,9.6)
    p.body(166,n["selection"],213,9.6)
    history = {a:curves(a) for a in TRAINED}
    for left,key,title in [(40,"train_pinball_bp","Training pinball (bp)"),(315,"pinball","Validation pinball (bp)")]:
        p.text(left,231,title,10,INK,True)
        series = {a:np.array([r[key] for r in v])*(1e4 if key=="pinball" else 1.) for a,v in history.items()}
        p.plot_values(left,249,255,98,dict.fromkeys(series,np.arange(4)),series,["1","2","3","4"])
    p.legend_for(386,TRAINED)
    p.heading(435,"Selected epoch of four   /   pinball in log-return basis points")
    val = read(OUT/"validation-audit.json")
    p.grid(458,["Arm","Epoch","RankIC","Proxy","Score","Loss","Cap","Crossings","Order"],
           [[a,m["best_epoch"],f"{v['ic']:+.4f}",f"{v['sharpe_proxy']:+.2f}",f"{v['score']:+.4f}",
             f"{1e4*v['pinball']:.2f}",f"{10500*m['start_val']['pinball']:.2f}",val[a]["crossed"],flag(not val[a]["crossed"])]
            for a in TRAINED for m in [read(OUT/a/"metrics.json")] for v in [m["best_val"]]],
           [40,135,205,263,328,387,447,516,571],18,9)
    p.body(612,n["model"],665,9.6)
    p.body(679,n["audit"],729,9.4)


def provenance(p,runs,n):
    p.start("Run links and reproducibility")
    p.body(109,n["budget"],163,9.5)
    p.grid(182,["Arm","W&B run","Seed","Training cutoff","Checkpoint SHA-256","Replay SHA-256"],
           [[a,"",run.config["seed"],run.config["train_cutoff"],run.config["checkpoint_sha256"][:16],run.config["replay_sha256"][:16]]
            for a,run in runs.items()],[40,174,226,322,451,572],19,8.8)
    for i,run in enumerate(runs.values()):
        p.link(121,201+19*i,run.id,run.url)
    p.body(422,"The table shows 16-character digest prefixes. T13 uses the frozen E29 graph. Frozen controls retain their original H3 run IDs. The seven fits and T13 use seed 29. The V3 training cutoff and seed are unknown.",460,9.4)
    p.heading(484,"Study and engine provenance")
    from .track import REVISION
    for i,(label,h) in enumerate([("Rust revision",REVISION),("Rust binary",digest(BINARY)),
              ("Stock binary",digest(h3_publish.STOCK)),("Design",digest(DESIGN)),
              ("Evaluation",digest(OUT/"evaluation.json")),("CFTC 043602",read(OUT/"inputs.json")["cftc_json"])]):
        p.text(40,508+18*i,label,9,GRAY,True)
        p.text(130,508+18*i,h,9,GRAY)
    p.body(637,n["limits"],690,10)


def export():
    record = next(e for e in reversed(events()) if e["phase"]=="report" and e["status"]=="verified")
    ids = record["run_ids"]
    assert digest(OUT/"verified-report.json") == record["report_sha256"]
    assert URL.read_text().strip() == record["report_url"]
    frozen, fresh = h3_publish.payloads(), payloads()
    runs = {}
    for a in ALL_ARMS:
        ledger = h3_publish.events() if a in FROZEN_CONTROLS else events()
        entry = next(e for e in ledger if e.get("status")=="uploaded" and e.get("run_id")==ids[a])
        runs[a] = SimpleNamespace(id=ids[a],url=entry["url"],config=(frozen if a in frozen else fresh)[a][0])
    blocks = narrative(runs)
    expected = SimpleNamespace(**TARGET,title=TITLE,blocks=blocks)
    assert json.loads(json.dumps(verify_blocks(expected,blocks))) == read(OUT/"verified-report.json")
    path = OUT / "tempus-nextgen-2026-exploratory-20b95c66.pdf"
    p = Print(path)
    p.url = record["report_url"]
    p.c.setTitle(TITLE)
    s,d,n = table("scores").loc[list(ALL_ARMS)],table("contrasts"),study_notes()
    portfolio(p,s,n)
    paths(p,n)
    costs(p,s,n)
    forecasts(p,s,d,n)
    pairs(p,d,n)
    training(p,n)
    provenance(p,runs,n)
    p.c.save()
    pages = PdfReader(path).pages
    assert len(pages) == 7
    links = {a.get_object()["/A"]["/URI"] for page in pages for a in page["/Annots"]}
    assert links == {p.url,*(r.url for r in runs.values())}
    assert all("EXPLORATORY" in page.extract_text() for page in pages)
    print(path, digest(path))


if __name__ == "__main__":
    export()
