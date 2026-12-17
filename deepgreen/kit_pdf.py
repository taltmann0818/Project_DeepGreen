"""Render the verified aggregate report and a private forecast detail page."""
from pathlib import Path
import sys

from pypdf import PdfReader
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .kit_publish import (ARMS, OUT, ROOT, NAMES, TITLE, VERIFIED, QUESTION, audit, ci, notes,
                          read, digest, events, log, REVISION, DESIGN, BINARY, GRAPH)
from .forecast_plot import candle_chart, legend, line_chart
from .kit_overlay import load_overlay, OVERLAY
from .tft_report import Report, GREEN, INK, GRAY, RED

COLORS = {"KiT FP8":"#245ccd","Chronos-Bolt":"#b85509","Kronos":"#833d97"}
ACTUAL = "Realized"


class Study(Report):
    def __init__(self,path,url):
        super().__init__(path)
        self.url = url
        self.c.setTitle(TITLE)

    def start(self,title):
        if self.page:
            self.c.showPage()
        self.page+=1
        self.text(44,35,"DEEPGREEN    /    KiT    +    CHRONOS-BOLT    +    KRONOS",8.6,GREEN,True)
        self.text(568,35,"EXPLORATORY    /    RECONSTRUCTED CLOCKS",8.3,RED,True,True)
        self.rule(44,47,568,47)
        self.text(44,81,title,18.5,INK,True)
        self.rule(44,741,568,741)
        if self.url:
            self.link(44,761,"Verified W&B report",self.url)
        else:
            self.text(44,761,"Local evaluation",9,GREEN,True)
        self.text(294,761,"17 DEC 2026    /    LOCKED DATES SEALED",8,GRAY,True)
        self.text(568,761,f"{self.page:02d}    /    06",9,GRAY,True,True)

    def h(self,y,s):
        self.text(44,y,s,11.5,GREEN,True)

    def body(self,y,limit,s,size=10.1):
        assert self.para(y,s,size)<=limit+3,(y,limit,s)


def overview(p,s,pairs,n):
    p.start(QUESTION)
    p.body(110,163,n["decision"],12)
    p.body(176,225,n["sample"])
    p.h(249,"Daily forecast quality   /   three sessions ahead")
    p.table(273,["Model","Error, bp","RankIC","Spread, bp","Direction"],
        [[NAMES[a],f"{r['mae'][0]:.1f}",f"{r['ic'][0]:+.3f}",f"{r['spread'][0]:+.1f}",f"{r['direction']:.1f}%"]
         for a,r in s.items()],[44,226,329,454,565],22)
    p.body(371,423,n["method"])
    p.h(440,"Did the error fall?   /   control minus KiT, in basis points")
    p.table(464,["Control","Reduction and 95% interval","Mean > 0","Lower limit > 0"],
        [[NAMES[a],ci(r["gain"]),"PASS" if r["gain"][0]>0 else "FAIL","PASS" if r["gain"][1]>0 else "FAIL"]
         for a,r in pairs.items()],[44,312,420,565],22)
    p.body(541,595,n["uncertainty"])
    p.h(611,"How much evidence does one month provide?")
    p.body(635,683,n["limits"])
    p.body(692,735,n["future"])


def example(p,chart_url=None):
    rows = {}
    for a in ARMS:
        raw = read(OUT/a/"predictions.json")["data"]
        rows[a] = next(r for r in raw if r["s"]=="AAPL")
    t = rows["KiT"]["t"]
    assert all(x["t"]==t==2514 for x in rows.values())
    d = pq.read_table(ROOT/"snapshot/ohlcv.parquet",filters=[("symbol","=","AAPL"),
        ("session_index",">=",t-23),("session_index","<=",t+3)]).to_pandas().sort_values("session_index")
    d["datetime"] = pd.to_datetime(d.session)
    assert len(d)==27 and d.datetime.iloc[-4]==pd.Timestamp("2026-01-02")
    all_q = {NAMES[a]:np.array(r["forecast"]) for a,r in rows.items()}
    paths = {name:q[:,0] for name,q in all_q.items()}
    k = all_q["KiT FP8"]
    p.start("Apple   /   forecasts at the January 2 close")
    legend(p,109,{**COLORS,"Realized close":INK})
    candle_chart(p,d,paths,COLORS,[(k[:,1],k[:,2],"#e2edff"),(k[:,3],k[:,4],"#c2d8fc")])
    p.table(541,["Close, USD","Jan 5","Jan 6","Jan 7","H3 range, USD"],
        [[a,*[f"{v:.2f}" for v in q[:,0]],f"{q[-1,1]:.2f} - {q[-1,2]:.2f}"] for a,q in all_q.items()]+
        [["Realized",*[f"{v:.2f}" for v in d.close.values[-3:]],"Observed"]],[44,200,294,381,565],18)
    p.body(644,684,"Gray candles show the last 24 sessions of context. Green and red candles show later trading. "
        "The colored lines connect predicted closes. Volume is observed. AAPL was selected before scoring.",9.8)
    p.body(691,735,"Blue bands show KiT's 5th to 95th and 25th to 75th sample percentiles. The table uses the outer band, "
        "Chronos's 10th to 90th percentiles and Kronos's sample range. Four paths give very rough limits.",9.8)
    overlay = load_overlay()
    row = next(r for r in overlay["paths"] if r["t"]==t and r["s"]=="AAPL")
    np.testing.assert_allclose(d.close.values[-3:],row["close"]*np.exp(row["actual"]))
    np.testing.assert_array_equal(k,row["kit"])
    p.start("Apple   /   Tempus v3, NextGen and KiT")
    keys = {"Production v3":"v3","NextGen (T7T8+T11)":"nextgen","KiT FP8":"kit"}
    colors = {"Production v3":"#b85509","NextGen (T7T8+T11)":"#833d97","KiT FP8":"#245ccd"}
    legend(p,109,{**colors,"Realized close":INK})
    detail = {a:np.array(row[key])[:,0] for a,key in keys.items()}
    candle_chart(p,d,detail,colors,[(k[:,1],k[:,2],"#e2edff"),(k[:,3],k[:,4],"#c2d8fc")])
    p.table(540,["Median close, USD","Jan 5","Jan 6","Jan 7","H3 range, USD"],
        [[a,*[f"{v:.2f}" for v in detail[a]],f"{row[key][-1][1]:.2f} - {row[key][-1][2]:.2f}"]
         for a,key in keys.items()]+[["Realized",*[f"{v:.2f}" for v in d.close.values[-3:]],"Observed"]],
         [44,230,309,381,565],18)
    p.body(642,682,"All three medians missed Apple's slide from $271.01 to $260.33. Blue shows KiT's 5-95% and 25-75% bands. The table shows the outer KiT band, v3's outer quantiles and NextGen's 10-90% band.",9.5)
    p.body(684,720,"Follow-up only. Production v3 uses offline Rust batches of 12 and raw prices. NextGen uses corrected seed 29 log returns from the full universe. Forecasts share the January 2 decision close.",9.5)
    if chart_url:
        p.link(44,728,"View all 240 cases in aggregate",chart_url)


def forecasts(p,s,pairs,n):
    p.start("Forecasts across all 240 decisions")
    p.h(108,"Mean cumulative log return   /   basis points from the decision close")
    legend(p,137,{**COLORS,ACTUAL:INK})
    paths = {NAMES[a]:[0,*r["pred"]] for a,r in s.items()}
    paths[ACTUAL] = [0,*s["KiT"]["actual"]]
    ticks = {0:"Origin",1:"+1 session",2:"+2 sessions",3:"+3 sessions"}
    line_chart(p,154,78,paths,ticks,
               {**COLORS,ACTUAL:INK},".1f")
    pooled = load_overlay()["pooled"]
    second = {"Production v3":"v3","NextGen (T7T8+T11)":"nextgen","KiT FP8":"kit",ACTUAL:"actual"}
    colors = dict(zip(second,["#b85509","#833d97","#245ccd",INK]))
    legend(p,277,colors)
    line_chart(p,296,78,{a:[0,*pooled[k]] for a,k in second.items()},ticks,colors,".1f")
    p.h(410,"Daily means and 95% block intervals")
    p.table(435,["Model","Absolute error, bp","RankIC","Spread, bp"],
        [[NAMES[a],ci(r["mae"]),ci(r["ic"],3),ci(r["spread"])] for a,r in s.items()],[44,259,413,566],20)
    p.h(535,"KiT minus each control   /   paired changes")
    p.table(558,["Control","RankIC","Spread, bp","Stock net, bp/day"],
        [[NAMES[a],ci(r["ic"],3),ci(r["spread"]),ci(r["net"])] for a,r in pairs.items()],[44,267,419,566],20)
    p.body(633,683,n["models"])
    p.body(694,736,"The signal ranks predicted log returns directly. A forecast spread begins at the decision close. "
        "The stock simulation starts at the next open, hedges exposure and charges costs.")


def equity(p,s,frames,n):
    p.start("How did the stock portfolios perform?")
    p.body(109,162,n["stock"])
    p.h(180,"Net equity   /   January 5 open to February 4 close, 2026")
    legend(p,204,{**COLORS,"SPY":INK})
    vals = {NAMES[a]:np.r_[1,frames[a].nav] for a in ARMS}
    vals["SPY"] = np.r_[1,(1+frames["KiT"].spy).cumprod()]
    dates = pd.to_datetime(frames["KiT"].index)
    ticks = {0:"Jan 5 open",**{i:dates[i-1].strftime("%b %d") for i in (6,11,16,22)}}
    line_chart(p,226,143,vals,ticks,{**COLORS,"SPY":INK},".3f",np.r_[-.27,(dates-dates[0]).days])
    p.table(417,["Model","Sharpe","Alpha %","Max DD %","Net %","Gross %","10 bp %"],
        [[NAMES[a],*[f"{r[k]:+.2f}" if k!="drawdown" else f"{r[k]:.2f}"
                     for k in ["sharpe","alpha","drawdown","net","gross","stress"]]] for a,r in s.items()],
        [44,195,270,353,421,491,565],21)
    p.body(515,566,n["costs"])
    p.body(575,646,n["annual"]+f" SPY returned {s['KiT']['spy']:+.2f}%.",9.9)
    p.table(662,["Model","Gross exposure","Fee bp/day","Borrow bp/day","Best 3 days*"],
        [[NAMES[a],f"{r['exposure']:.1f}%",f"{r['fees']:.2f}",f"{r['borrow']:.2f}",f"{r['top3']:.1f}%"]
         for a,r in s.items()],[44,225,332,449,565],17)
    p.text(44,734,"* Share of summed positive daily returns. Annualized estimates use only 22 marks.",8.3,GRAY)


def provenance(p,s,n,runs,reps):
    p.start("Replay checks and model provenance")
    p.h(111,"Native options replay   /   inconclusive")
    p.body(134,188,n["native"])
    p.body(196,238,n["missing"])
    p.h(251,"Checks and limitations")
    p.body(275,317,n["checks"])
    p.body(323,361,n["budget"])
    p.body(371,421,n["transfer"])
    p.body(430,486,n["export"])
    p.h(504,"Run links and SHA-256 prefixes")
    p.table(529,["Run","Checkpoint","Replay","Max |target beta|"],
        [[NAMES[a],reps[a]["checkpoint"][:16],digest(OUT/a/"replay.json")[:16],f"{s[a]['beta']:.2e}"]
         for a in ARMS],[44,265,425,565],21)
    for i,a in enumerate(ARMS):
        if runs:
            p.link(44+176*i,625,NAMES[a]+" / "+runs[a]["id"],runs[a]["url"])
    p.text(44,652,"Rust    "+REVISION,9,GRAY)
    p.text(44,669,"Binary    "+digest(BINARY),9,GRAY)
    p.text(44,686,"Design    "+digest(DESIGN),9,GRAY)
    p.link(44,714,"KiT source", "https://github.com/Luciferbobo/KiT/tree/"+read(GRAPH.with_suffix(".json"))["revision"])
    p.link(165,714,"Chart reference","https://github.com/Luciferbobo/KiT/blob/main/results/infer_for_pred/300368.SZ_1d_20260105.png")
    p.link(333,714,"Pinned Rust source","https://github.com/taltmann0818/DeepGreenAlgo/tree/"+REVISION)


def export(local=False):
    done,reps,frames,pairs = audit()
    s = {a:reps[a]["summary"] for a in ARMS}
    rid = done["KiT"]["run_id"]
    chart_url = None
    url,runs = None,None
    if not local:
        v = read(VERIFIED)
        assert any(e.get("sha256")==digest(VERIFIED) for e in events() if e["status"]=="verified_report")
        assert v["summary"]==s and v["pairs"]==pairs
        url,runs = v["report"],v["runs"]
        assert v["overlay"]==digest(OVERLAY)
        chart_url = v["chart"]
    stem = "kit-h3-exploratory-"+("local-" if local else "")+rid
    path = Path("Research")/(stem+".pdf")
    p = Study(path,url)
    n = notes(s,pairs)
    overview(p,s,pairs,n)
    example(p,chart_url)
    forecasts(p,s,pairs,n)
    equity(p,s,frames,n)
    provenance(p,s,n,runs,reps)
    p.c.save()
    pdf = PdfReader(path)
    assert len(pdf.pages)==6 and all("EXPLORATORY" in pg.extract_text() for pg in pdf.pages)
    for r in s.values():
        assert f"{r['net']:+.2f}" in pdf.pages[4].extract_text()
        assert f"{r['mae'][0]:.1f}" in pdf.pages[0].extract_text()
    print(path)


if __name__=="__main__":
    export("--local" in sys.argv)
