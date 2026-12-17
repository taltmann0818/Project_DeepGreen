"""Export the verified aggregate run data, decision and replay assumptions."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from pypdf import PdfReader

from .rank_publish import (ARMS, NEW, DESC, IDS, URL, TARGET, TITLE, table, curves, equity,
                           report_notes, location, gates, flag, entries, payloads, narrative, verify_blocks)
from .rank_data import OUT, DESIGN, digest
from .wide_pdf import Study
from .tft_report import GREEN, INK, RED, GRAY

COLORS = dict(V3="#495969", T217="#99421c", Rank="#976892", E17=GREEN,
              E29="#2853b2", E43="#ca821a", SPY="#889497")


class Print(Study):
    def start(self,title):
        if self.page:
            self.c.showPage()
        self.page+=1
        self.text(40,35,"DEEPGREEN    /    TEMPUS    /    SUPERVISED RANKING",8.8,GREEN,True)
        self.text(572,35,"EXPLORATORY    /    RECONSTRUCTED CLOCKS",8.5,RED,True,True)
        self.rule(40,47,572,47)
        self.text(40,81,title,19.5,INK,True)
        self.rule(40,739,572,739)
        self.link(40,760,"Verified W&B report",self.url)
        self.text(310,760,"16 DEC 2026    /    LOCKED DATES SEALED",8.4,GRAY,True)
        self.text(572,760,f"{self.page:02d}    /    04",9,GRAY,True,True)

    def plot_values(self,x,y,w,h,xdata,values,labels):
        all_v=np.concatenate(list(values.values()))
        lo,hi=all_v.min(),all_v.max()
        for num in np.linspace(lo,hi,4):
            yy=y+h*(hi-num)/(hi-lo)
            self.text(x+34,yy+3,f"{num:.2f}",8,GRAY,right=True)
            self.rule(x+39,yy,x+w,yy)
        for a,v in values.items():
            u=xdata[a]
            xs=x+39+(w-39)*(u-u.min())/(u.max()-u.min())
            ys=y+h*(hi-v)/(hi-lo)
            for i in range(1,len(xs)):
                self.rule(xs[i-1],ys[i-1],xs[i],ys[i],COLORS[a],1.15)
        for i,label in enumerate(labels):
            self.text(x+39+(w-39)*i/(len(labels)-1),y+h+13,label,8,GRAY,right=i==len(labels)-1)

    def legend_for(self,y,arms):
        for i,a in enumerate(arms):
            x=40+i*min(105,532/len(arms))
            self.rule(x,y-3,x+9,y-3,COLORS[a],2)
            self.text(x+12,y,DESC.get(a,a),8.7,COLORS[a],True)


def overview(p,s,d,n):
    p.start("Does training the full ranker improve forecasts?")
    p.body(110,n["decision"],163,10.8)
    p.body(181,n["sample"],221)
    p.heading(247,"Daily forecast quality on matched issuers")
    p.grid(270,["Model","RankIC","Gross bp","Net bp","Sign %","Loss bp","80% band","96% band"],
        [[DESC[a],f"{r.ic:+.5f}",f"{r.spread_bp:+.2f}",f"{r.net_bp:+.2f}",f"{100*r.direction:.1f}",
          f"{1e4*r.pinball:.2f}",f"{r.coverage80:.1%}",f"{r.coverage96:.1%}"]
         for a,r in s.loc[list(ARMS)].iterrows()],[40,166,231,292,351,419,494,571],18)
    p.body(405,"Loss is mean quantile pinball in log-return basis points. Band columns show empirical coverage. Sign accuracy excludes flat returns. "+n["forecast"],452,9.7)
    p.body(469,n["spread"],501,9.7)
    p.heading(529,"Average change across the three seeds")
    p.grid(551,["Control","RankIC change and interval","Net change and interval (bp)","Loss change"],
        [[DESC[b],f"{r.ic:+.5f}  [{r.ic_lo:+.5f}, {r.ic_hi:+.5f}]",
          f"{r.net_bp:+.2f}  [{r.net_bp_lo:+.2f}, {r.net_bp_hi:+.2f}]",f"{r.pinball_pct:+.2f}%"]
         for b in ARMS[:3] for r in [d.loc["Mean-"+b]]],[40,283,465,571])
    p.body(639,n["uncertainty"],680,9.7)
    for i,b in enumerate(ARMS[:2]):
        g=gates(d,b)
        m=min(d.loc[a+"-"+b,"ic"] for a in NEW)
        p.text(40,698+17*i,f"{DESC[b]}    Gain > 0  {flag(g['gain'])}     Lower limit > 0  {flag(g['bound'])}     "
               f"Worst seed {m:+.5f}  {flag(g['seeds'])}     Loss up at most 2%  {flag(g['loss'])}",9,INK,True)


def stock(p,s,n):
    p.start("What did the stock replay earn after costs?")
    p.body(109,n["stock"],152)
    p.grid(176,["Model","Sharpe","Alpha %","Max DD %","Net %","Gross %","Stress %","Cash slots"],
        [[DESC[a],f"{r.sharpe:+.2f}",f"{r.alpha_pct:+.2f}",f"{r.drawdown_pct:.2f}",f"{r.return_pct:+.2f}",
          f"{r.gross_pct:+.2f}",f"{r.stress_pct:+.2f}",f"{r.cash:.0f}"] for a,r in s.loc[list(ARMS)].iterrows()],
        [40,158,225,295,354,420,490,571],18)
    p.body(311,n["costs"]+" Each model had 85,397 slots before missing marks.",352,9.7)
    p.heading(379,"Daily closing NAV after costs")
    eq={a:equity(a) for a in ARMS}
    paths={a:np.r_[1,eq[a].nav.values] for a in ARMS}
    paths["SPY"]=np.r_[1,(1+eq["V3"].spy).cumprod().values]
    times=np.r_[0,(pd.to_datetime(eq["V3"].session)-pd.Timestamp("2023-07-18")).dt.days.values]
    p.plot_values(40,400,532,122,{a:times for a in paths},paths,["18 Jul","26 Aug","4 Oct","12 Nov","22 Dec 2023"])
    p.legend_for(557,paths)
    p.body(585,n["benchmark"],612)
    p.body(626,n["risk"],686,9.9)
    p.body(691,n["interpretation"],727,9.3)


def training(p,s,n):
    p.start("What changed inside the model?")
    p.body(110,n["fit"],149)
    p.body(166,n["objective"],209)
    p.body(225,n["split"],268)
    p.heading(295,"Loss across one pass through the training dates")
    p.legend_for(316,NEW)
    history={a:pd.DataFrame(curves(a)) for a in NEW}
    for x,key,label in [(40,"train_pinball_bp","Training pinball (bp)"),(315,"monitor_pinball_bp","Validation sample pinball (bp)")]:
        p.text(x,343,label,9.5,INK,True)
        p.plot_values(x,362,257,91,{a:v.step.values for a,v in history.items()},
                     {a:v[key].values for a,v in history.items()},["1","609","1,217 dates"])
    rows=[]
    for a in NEW:
        obj=json.loads((location(a)/"metrics.json").read_bytes())
        v=obj["validation"]
        loss=history[a].monitor_pinball_bp
        rows.append([DESC[a],f"{loss.iloc[0]:.2f}",f"{loss.iloc[-1]:.2f}",f"{v['pinball']*1e4:.2f}",
                     f"{v['coverage80']:.2%}",f"{v['coverage96']:.2%}",f"{obj['seconds']/60:.1f}"])
    p.grid(503,["Seed","First bp","Last bp","Full val bp","80% band","96% band","Fit min"],rows,
           [40,169,242,328,414,499,571])
    p.body(595,"First and last use the same 12 validation dates. Training points average dates since the previous check. "+n["caution"],650,9.8)
    p.body(665,n["limits"],726,9.8)


def provenance(p,s,n,runs):
    p.start("What did the Rust engine verify?")
    p.body(112,n["native"],157)
    p.body(176,n["missing"],222)
    p.heading(252,"Local training and export checks")
    info=[json.loads((location(a)/"evaluation.json").read_bytes()) for a in NEW]
    p.body(276,f"All trainable blocks changed in every seed. Each exported graph was checked on {info[0]['parity_rows']:,} rows. "
           f"Maximum absolute log-return error was {max(i['max_error'] for i in info):.2g}. No ordered pairs reversed above tolerance. "
           "Features and predictions agreed on the truncated first session (3,950 tickers).",325)
    p.body(340,n["budget"],382)
    p.heading(404,"Verified W&B runs and local provenance")
    p.grid(426,["Model","Run link","Checkpoint SHA-256","Replay SHA-256","Crossings"],
           [[DESC[a],"",meta["checkpoint"][:16],meta["replay"][:16],f"{s.loc[a,'crossed']:.0f}"]
            for a in ARMS for meta in [json.loads((location(a)/"evaluation.json").read_bytes())]],
           [40,193,341,478,572],19)
    for i,a in enumerate(ARMS):
        p.link(141,445+19*i,runs[a].id,runs[a].url)
    p.text(40,574,"Hashes above are prefixes. Crossings count forecasts with any out-of-order quantiles.",9,GRAY)
    for i,(k,v) in enumerate([("Design",DESIGN),("Evaluation",OUT/"evaluation.json"),("Rust app",OUT/"V3/replay.json")]):
        h=digest(v) if i<2 else json.loads(v.read_bytes())["binary"]
        p.text(40,595+i*15,k,8.4,GRAY,True)
        p.text(101,595+i*15,h,8.4,GRAY)
    p.heading(659,"Evidence for another review")
    p.body(683,n["followup"],725)


def export():
    from types import SimpleNamespace
    ids=json.loads(IDS.read_bytes())
    runs={a:SimpleNamespace(id=ids[a],url=next(e["url"] for e in entries() if
          e.get("status")=="uploaded" and e["run_id"]==ids[a])) for a in ARMS}
    payloads()
    record=next(e for e in reversed(entries()) if e["phase"]=="report" and e["status"]=="verified")
    assert ids==record["run_ids"] and URL.read_text().strip()==record["report_url"]
    checked_path=OUT/"verified-report.json"
    assert digest(checked_path)==record["report_sha256"]
    blocks=narrative(runs)
    sig=verify_blocks(SimpleNamespace(blocks=blocks,title=TITLE,
                      **TARGET),blocks)
    assert json.loads(json.dumps(sig))==json.loads(checked_path.read_bytes())
    path=Path("Research")/f"tempus-rank-e2e-exploratory-{ids['E17']}.pdf"
    p=Print(path)
    p.url=record["report_url"]
    p.c.setTitle(TITLE)
    s,d,n=table("scores"),table("contrasts"),report_notes()
    overview(p,s,d,n)
    stock(p,s,n)
    training(p,s,n)
    provenance(p,s,n,runs)
    p.c.save()
    pages=PdfReader(path).pages
    assert len(pages)==4
    for page in pages:
        assert "EXPLORATORY" in page.extract_text()
    assert len(pages[-1]["/Annots"])==7
    for a in ARMS:
        for k in ("sharpe","return_pct","alpha_pct","drawdown_pct"):
            assert f"{s.loc[a,k]:.2f}" in pages[1].extract_text()
    print(path,digest(path))


if __name__=="__main__":
    export()
