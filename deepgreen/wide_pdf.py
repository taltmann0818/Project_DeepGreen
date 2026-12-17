"""Print the verified aggregate report. Links refer only to the new evaluation."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pypdf import PdfReader
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit

from .wide_data import OUT, ARMS, DESIGN, MODEL, digest, log
from .wide_control import entries, location
from .wide_publish import (TITLE,IDS,URL,POLICIES,DESC,interval,conclusions,tables,
                           gates,PAPERS,payloads,FAMILY)
from .tft_report import Report, GREEN, INK, RED, GRAY

BLUE="#3951a3"
GOLD="#ae591c"
PALETTE=[GREEN,BLUE,GOLD,RED,"#784991"]


class Study(Report):
    def start(self,title):
        if self.page:
            self.c.showPage()
        self.page+=1
        self.text(40,35,"DEEPGREEN    /    T2-17    /    ALL ELIGIBLE STOCKS",8.8,GREEN,True)
        self.text(572,35,"EXPLORATORY    /    RECONSTRUCTED CLOCKS",8.5,RED,True,True)
        self.rule(40,47,572,47)
        self.text(40,81,title,20,INK,True)
        self.rule(40,739,572,739)
        self.link(40,760,"Verified W&B report",URL.read_text().strip())
        self.text(310,760,"16 DEC 2026    /    LOCKED DATES SEALED",8.4,GRAY,True)
        self.text(572,760,f"{self.page:02d}    /    05",9,GRAY,True,True)

    def heading(self,y,s):
        self.text(40,y,s,12,INK,True)

    def body(self,y,s,limit,size=10.3):
        lines=simpleSplit(s,"Helvetica",size,530)
        if y+(len(lines)-1)*size*1.36>limit:
            raise ValueError((self.page,y,len(lines),s))
        for line in lines:
            self.text(40,y,line,size,INK)
            y+=size*1.36

    def grid(self,y,cols,rows,xs,dy=19,size=9.3):
        for i,row in enumerate([cols]+rows):
            for k,(x,v) in enumerate(zip(xs,row,strict=True)):
                font=size if i else min(8.5,size)
                v=str(v)
                width=self.c.stringWidth(v,"Helvetica-Bold" if not i or not k else "Helvetica",font)
                if k and x-width<prev+5:
                    raise ValueError((self.page,y,v,x-width,prev))
                self.text(x,y,v,font,GREEN if not i else INK,not i or not k,k>0)
                prev=x if k else x+width
            self.rule(40,y+5,572,y+5)
            y+=dy

    def forest(self,y,delta):
        pairs=[a+"-V3" for a in ARMS[1:]]
        lim=max(abs(delta.loc[pairs,"ic_lo"]).max(),abs(delta.loc[pairs,"ic_hi"]).max())*1.05
        self.text(40,y,"Forecast",8.7,GREEN,True)
        self.text(252,y,"0",8.7,GREEN,True,True)
        self.text(571,y,"RankIC change     [95% interval]",8.7,GREEN,True,True)
        self.rule(250,y+5,250,y+9*18+6,GRAY)
        for i,p in enumerate(pairs):
            t=y+18*(i+1)
            self.text(40,t,DESC[p.split("-")[0]],9.6,INK,True)
            a=delta.loc[p]
            color=GREEN if a.ic_lo>0 else RED if a.ic_hi<0 else BLUE
            self.rule(250+a.ic_lo*110/lim,t-3,250+a.ic_hi*110/lim,t-3,color,1.6)
            self.c.setFillColor(HexColor(color))
            self.c.circle(250+a.ic*110/lim,795-t,2.6,fill=1,stroke=0)
            self.text(571,t,f"{a.ic:+.4f}      {interval(a,'ic')}",9.6,INK,False,True)

    def chart(self,x,y,curves,arms,key,title,mult=1):
        self.text(x,y,title,9.5,INK,True)
        part=curves[curves.arm.isin(arms)]
        lo=part[key].min()*mult
        hi=part[key].max()*mult
        steps=int(part.epoch.max())
        for v,u in ((hi,y+18),(lo,y+92)):
            self.text(x+43,u+3,f"{v:.4g}",8,GRAY,False,True)
            self.rule(x+48,u,x+246,u)
        for idx,a in enumerate(arms):
            f=part[part.arm==a]
            color=PALETTE[idx]
            xs=x+48+198*(f.epoch.to_numpy()-1)/max(1,steps-1)
            ys=y+18+74*(hi-f[key].to_numpy()*mult)/max(1e-10,hi-lo)
            for t in range(1,len(f)):
                self.rule(xs[t-1],ys[t-1],xs[t],ys[t],color,1.35)
            self.c.setFillColor(HexColor(color))
            for u,v in zip(xs,ys):
                self.c.circle(u,792-v,1.6,fill=1,stroke=0)
        self.text(x+48,y+105,"Epoch 1",8,GRAY)
        self.text(x+246,y+105,str(steps),8,GRAY,False,True)

    def legend(self,y,arms):
        for i,a in enumerate(arms):
            self.text(40+105*i,y,DESC[a],9.5,PALETTE[i],True)


def overview(r,s,d):
    r.start("Can more data and RL improve T2-17?")
    decision,focus,breadth=conclusions(d)
    r.body(111,"Training on more stocks improved the forecast. None of the three RL methods beat extra supervised training on stock rankings or net spread.",142,12)
    r.body(162,focus,201,10.8)
    r.heading(222,"Paired changes against frozen Tempus v3")
    r.forest(246,d)
    r.body(434,"Dots are daily mean changes. Lines show 95% intervals from 10,000 paired five-session block resamples. All three policies trailed both the broad fit and extra supervision on RankIC and net spread.",470)
    r.heading(494,"What changed when training expanded")
    r.body(516,breadth,562)
    r.body(581,"The broad fit used 3,122,211 labeled windows from 4,842 tickers, compared with 144,310 windows from 149 eligible core tickers. Both started from the same T2-17 checkpoint and used the same 1,106 training dates. The encoder stayed frozen. The broad fit gained 13.91 bp net [6.32, 24.03] versus the core fit.",626)
    r.heading(653,"Scope of the decision")
    r.body(675,"Repeat supervised ranking across seeds before adoption. It achieved 50.00% direction accuracy versus 52.05% for v3. This descriptive comparison uses 426,142 matched outcomes over 111 dates from July 18 to December 21, 2023. Keep automation unchanged.",723)


def quality(r,s,d,core,core_d,metrics):
    r.start("Forecast accuracy and trading-cost proxy")
    r.body(110,"Daily averages on the full eligible basket. Spread and pinball are in basis points. Direction excludes flat returns. Net spread subtracts 5 bp per unit of half-L1 turnover including exits.",144)
    rows=[]
    for a in ARMS:
        m=s.loc[a]
        rows.append([DESC[a],f"{m.ic:+.4f}",f"{m.raw_ic:+.4f}",f"{m.direction:.2%}",
                     f"{m.spread_bp:+.2f}",f"{m.turnover:.3f}",f"{m.net_bp:+.2f}",f"{m.pinball*1e4:.2f}"])
    r.grid(163,["Model","RankIC","Raw IC","Direction","Gross","Turnover","Net","Pinball"],rows,
           [40,165,230,302,363,432,502,572])
    r.heading(390,"Calibration and sensitivity to the peer basket")
    rows=[]
    for a in ARMS:
        m=s.loc[a]
        rows.append([DESC[a],f"{m.coverage80:.2%}",f"{m.coverage96:.2%}",f"{int(metrics.loc[a,'crossed']):,}",
                     f"{core.loc[a,'ic']:+.4f}",f"{core.loc[a,'net_bp']:+.2f}"])
    r.grid(414,["Model","80% band","96% band","Crossed rows","Core RankIC","Core net (bp)"],
           rows,[40,193,278,373,470,572])
    r.body(632,"Coverage pools three horizons per date. The frozen v3 bands missed most outcomes. Check the scaler and forecast reference before interpreting that gap. We retained all crossed forecasts. Core metrics recompute ranks for the 164-name list on 16,800 matched outcomes.",674)
    a=core_d.loc["Wide-Core"]
    r.body(695,f"Inside the core basket, broader training changed RankIC by {a.ic:+.4f} {interval(a,'ic')} and net spread by {a.net_bp:+.2f} bp {interval(a,'net_bp',2)}. Core pinball worsened 6.59%.",728)


def policies(r,d,runs):
    r.start("What the policy updates added")
    r.body(110,"All five continuations trained on the same 444,146 labeled windows from July 15 to December 20, 2022. Each used two updates per date, five epochs at most and frozen forecast widths. Extra pinball controls for additional training. Rank loss also rewards correct ordering.",158)
    r.heading(181,"Changes against both predeclared controls")
    rows=[]
    for a,b in FAMILY[1:]:
        v=d.loc[a+"-"+b]
        rows.append([a+" / "+b,f"{v.ic:+.5f}",interval(v,"ic",5),f"{v.net_bp:+.2f}",
                     interval(v,"net_bp",2),f"{v.holm_ic:.4f}"])
    r.grid(204,["Policy / control","IC change","95% IC interval","Net (bp)","95% net interval","Holm p"],
           rows,[40,182,311,382,508,572],20,9.0)
    r.heading(359,"Gate checks for each comparison")
    rows=[]
    for a,b in FAMILY[1:]:
        v=d.loc[a+"-"+b]
        checks=gates(v)
        rows.append([a+" / "+b,f"{100*v.direction:+.3f}",f"{v.pinball_pct:+.3f}%",f"{v.coverage_error_pp:+.3f}",
                     f"{sum(checks.values())} of 8","Pass" if all(checks.values()) else "Fail"])
    r.grid(381,["Policy / control","Direction (pp)","Pinball","Coverage (pp)","Passed","Result"],
           rows,[40,211,298,404,507,572],19,9.1)
    r.body(528,"All six comparisons passed only the error limits of 2% higher pinball and two more points of coverage error. All missed the required gains of 0.010 IC, one point of direction and 10 bp net. Both lower bounds also fell short of zero, and every Holm-adjusted IC p-value exceeded .05.",592,9.8)
    r.heading(611,"Why test three policies?")
    r.body(632,"GRPO normalizes eight rewards and clips ratios. RLOO uses the other seven draws as a baseline. REPS reweights draws with a 0.5 nat entropy limit. Each policy lost 6.92 to 8.63 bp net versus Extra. Rank loss gained 4.67 bp [2.66, 7.38] versus Extra in a descriptive comparison. Seed stability is unknown.",692)
    for i,(name,url) in enumerate(PAPERS.items()):
        r.link(40+165*i,719,name+" method paper",url)


def curves_page(r,curves,metrics):
    r.start("Learning curves and policy stability")
    r.legend(105,["Core","Wide"])
    for i,key in enumerate(("train_pinball","pinball")):
        r.chart(40+275*i,128,curves,["Core","Wide"],key,["Training pinball (bp)","Validation pinball (bp)"][i],1e4)
    r.legend(259,POLICIES)
    for i,(key,label) in enumerate([("reward","Mean sampled reward"),("reward_sd","Within-date reward SD"),
                                    ("kl","Training KL (nats)"),("pinball","Validation pinball (bp)")]):
        r.chart(40+i%2*275,282+127*(i//2),curves,POLICIES,key,label,1e4 if key=="pinball" else 1)
    rows=[]
    for a in ARMS[3:]:
        m=metrics.loc[a]
        z=curves[curves.arm==a]
        e=z[z.epoch==m.epoch]
        val="Fallback" if e.empty else f"{1e4*e.pinball.iloc[0]:.3f}"
        rows.append([DESC[a],f"{int(m.epoch)} / {int(m.epochs_run)}",val,
                     *[("-" if z[k].isna().all() else f"{z[k].mean():.4f}") for k in
                       ["reward_ic","reward_spread_bp","reward_turnover","relative_pinball"]]])
    r.grid(541,["Model","Best / run","Val bp","Draw IC","Gross bp","Turnover","Loss ratio"],
           rows,[40,183,258,334,408,488,572],17,8.9)
    r.body(688,"Draw metrics average training samples. Loss ratio uses broad H3 pinball. Dashes indicate no draws. The KL limit is 0.05 nats on training and validation. Epoch zero denotes a fallback to the broad fit.",729,9.8)


def methods(r,metrics,links):
    r.start("Study design and provenance")
    r.heading(113,"Which tickers qualified?")
    r.body(134,"The SIP file had prices for 25,280 tickers. The dated common-stock panel mapped 7,168 non-benchmark names. Of these, 5,805 had eligible windows in at least one block. We required one issuer and class across 128 consecutive positive-volume sessions and excluded known action conflicts. Of 427,179 evaluation forecasts for 4,098 tickers, 1,037 lacked a matched outcome.",199,10)
    r.heading(218,"Chronology and model selection")
    r.body(240,"Decisions use the scheduled close plus 60 seconds. Training used 2016-2019 and 2021 through June 22, 2022, with fresh context after the break. Validation ran January 13 to June 23, 2023. Boundaries have five purged and ten embargoed sessions. No 2020 or post-2023 bars entered the fits. The starting T2-17 had seen early history. The original v3 cutoff is unknown.",297,10)
    r.body(317,"The supervised fits used AdamW at 0.0003, a 30-epoch limit and patience five. Continuations used 0.00001. We selected the earliest safe validation pinball minimum. Each policy drew eight forecasts per date and rewarded RankIC plus half the clipped net spread in 100 bp units minus one quarter of relative H3 pinball. KL and pinball anchors weighed 0.05 and 0.1.",376,10)
    r.heading(396,"What the numbers measure")
    r.body(416,"The model forecasts cumulative log returns at sessions 1-3. V3 uses the encoder log-price center. The last-close control changes only that reference. RankIC correlates beta-neutralized, volatility-scaled H3 medians with stock returns less trailing 60-session beta times SPY return. Spread compares equal-weight top and bottom quintiles. The cost proxy omits actual spreads, liquidity and fills.",473,10)
    r.body(493,"Revised bars, annual issuer observations and reconstructed receipt times limit inference. No archived contracts were replayed. Composite, chronology, adaptive folds, ledger and contract gates are unavailable. Further review needs independent seeds, timestamped inputs and execution evidence.",535,10)
    r.heading(555,"Run links and integrity checks")
    r.body(575,f"Ten settings used 11 of 12 local attempts. Paid launches cost $0. A Python baseline failed Rust parity by 0.00794 log return. All reported v3 prices use Rust dc529b2. The 3,950 first-date prefixes matched. Each export check used {int(metrics.loc['Wide','parity_rows']):,} rows with maximum error {metrics.max_log_error.max():.3g} and {int(metrics.rank_flips.sum())} rank reversals outside ties.",621,9.5)
    for i,(name,url) in enumerate(links):
        r.link(40+i%3*180,640+i//3*18,name,url)
    r.text(40,720,"Evaluation SHA-256   "+digest(OUT/"evaluation.json"),8.5,GRAY)


def render():
    payloads()
    ids=json.loads(IDS.read_bytes())
    verified=OUT/"verified-report.json"
    event=next(e for e in reversed(entries()) if e["phase"]=="report" and e["status"]=="verified")
    assert event["report_sha256"]==digest(verified) and event["run_ids"]==ids
    blocks=json.loads(verified.read_bytes())
    links=[s for b in blocks if b[0]=="P" for s in b[1] if isinstance(s,list) and "/runs/" in s[1]]
    assert [dest.rsplit("/",1)[-1] for _,dest in links]==list(ids.values())
    out=Path("Research")/f"tempus-wide-rl-exploratory-{ids['Wide']}.pdf"
    r=Study(out)
    r.c.setTitle(TITLE)
    s,d,c,cd,metrics=tables()
    assert all(any(msg in str(part) for part in blocks) for msg in conclusions(d))
    overview(r,s,d)
    quality(r,s,d,c,cd,metrics)
    policies(r,d,metrics)
    curves_page(r,pd.read_csv(OUT/"curves.csv"),metrics)
    methods(r,metrics,links)
    r.c.save()
    pages=PdfReader(out).pages
    assert len(pages)==5 and all("EXPLORATORY" in p.extract_text() for p in pages)
    destinations={link.get_object()["/A"]["/URI"] for p in pages for link in p["/Annots"]}
    assert destinations=={event["report_url"],*PAPERS.values(),*(link[1] for link in links)}
    print(out,digest(out))


if __name__=="__main__":
    render()
