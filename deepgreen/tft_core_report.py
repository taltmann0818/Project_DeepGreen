"""Local comparison of the full-core refit with the frozen graph, separate from the screen."""
import json

import numpy as np
import pandas as pd
from reportlab.lib.colors import HexColor

from .build import digest
from .tft_data import CORE_OUT as OUT, FOLDS, MODEL
from .tft_report import Report, GREEN, INK, RED, GRAY
from .tft_train import SEEDS

PREVIEW = OUT/"core164.pdf"
COLORS = [GREEN, RED, "#5159a0"]


def chart(r, x, y, curves, key, title, last):
    """Place each epoch on the same horizontal axis, including early stops."""
    r.text(x, y, title, 10, INK, True)
    low, high = curves[key].min(), curves[key].max()
    width, height = 198, 91
    for v, pos in [(high,y+19),(low,y+19+height)]:
        r.text(x,pos+3,f"{v:.2f}",8,GRAY)
        r.rule(x+35,pos,x+width+35,pos)
    for epoch in (1, last//2, last):
        u = x+35+width*(epoch-1)/(last-1)
        r.text(u-3,y+height+33,str(epoch),8,GRAY)
    for seed, color in zip(SEEDS, COLORS):
        frame = curves[curves.seed==seed]
        xs = x+35+width*(frame.epoch.to_numpy()-1)/(last-1)
        ys = y+19+height*(high-frame[key].to_numpy())/max(1e-10,high-low)
        for i in range(1,len(xs)):
            r.rule(xs[i-1],ys[i-1],xs[i],ys[i],color,1.35)
        if key=="val_bp":
            peak = np.flatnonzero(frame.selected)[0]
            r.c.setFillColor(HexColor(color))
            r.c.circle(xs[peak],792-ys[peak],2.7,fill=1,stroke=0)


def overview(r, summary, delta, days, cov):
    r.start("Does T2 improve on frozen Tempus v3?")
    r.text(44,108,"FULL CORE LIST    /    164 SYMBOLS    /    30-EPOCH LIMIT",9,GREEN,True)
    inference = ("The interval includes zero, so the ranking advantage remains uncertain."
                 if delta.ic_lo<=0<=delta.ic_hi else
                 "The interval favors T2." if delta.ic_lo>0 else "The interval favors frozen Tempus v3.")
    r.para(136, f"T2 changed mean daily RankIC by {delta.ic:+.4f} and net residual spread by {delta.net_bp:+.2f} bp versus the frozen graph. The paired 95% interval for RankIC is [{delta.ic_lo:+.4f}, {delta.ic_hi:+.4f}]. {inference}",12)
    r.text(44,209,"Matched development tests",13,INK,True)
    r.para(232, f"April 27, 2018 to January 28, 2019. All 164 core symbols were screened. {(cov.forecasts>0).sum()} contributed at least one prediction. The comparison covers {days.matched.sum():,} issuer decisions across {len(days)} dates, with {days.matched.min()} to {days.matched.max()} matched names per date.")
    rows=[]
    for label,k,factor,precision in [
        ("RankIC","ic",1,4), ("Raw median RankIC","raw_ic",1,4),
        ("H3 direction (%)","direction",100,2), ("Gross spread (bp)","spread_bp",1,2),
        ("Turnover (units)","turnover",1,3), ("Net spread (bp)","net_bp",1,2),
        ("Pinball loss (bp)","pinball",1e4,2), ("80% coverage (%)","coverage80",100,2),
        ("96% coverage (%)","coverage96",100,2)]:
        fmt = f".{precision}f"
        interval = [format(delta[k+tail]*factor,"+"+fmt) for tail in ("_lo","_hi")]
        rows.append([label, *[format(summary.loc[a,k]*factor,fmt) for a in ("T0","T2")],
                     format(delta[k]*factor,"+"+fmt), f"[{interval[0]}, {interval[1]}]"])
    r.table(294,["Metric","T0 frozen","T2 refit","T2 minus T0","95% interval for change"],
            rows,[44,229,309,402,568],22)
    r.para(535, "RankIC measures how well risk-adjusted scores order three-session returns after removing market exposure. Direction uses the forecast median and omits flat moves. Loss and interval coverage use all three horizons. Percentage differences are in percentage points.")
    r.text(44,612,"How to read this follow-up",13,INK,True)
    r.para(635, "The earlier 32-symbol screen motivated this comparison on the same development dates. Both the universe and epoch limit changed. This is exploratory evidence. The refit uses reconstructed inputs and the graph's training cutoff is unknown. No locked outcome was opened.")
    r.link(44,717,"Original 32-symbol report",(OUT.parent/"exploratory/original-32.pdf").resolve().as_uri())
    r.link(248,717,"Paired estimates",(OUT/"contrasts.csv").resolve().as_uri())
    r.link(435,717,"Daily observations",(OUT/"daily.csv").resolve().as_uri())


def stability(r, fits, daily, delta):
    r.start("Do the results hold across dates and seeds?")
    r.para(112,"The same frozen T0 cross-section is paired with each independently fitted T2 seed. The table shows seed-averaged changes in each 63-date fold. Net spread includes the turnover charge.")
    means = daily.groupby(["fold","arm"]).mean(numeric_only=True)
    rows = []
    for i, f in enumerate(FOLDS,1):
        base, model = [means.loc[f,k] for k in ("T0","T2")]
        diff = model-base
        sub = daily[(daily.fold==f)&(daily.arm=="T0")]
        rows.append([f"{i}    {sub.day.min()} to {sub.day.max()}",f"{sub.matched.sum():,}",f"{base.ic:+.4f}",
                     f"{model.ic:+.4f}", f"{diff.ic:+.4f}", f"{diff.net_bp:+.2f}"])
    r.table(171,["Fold and test dates","Matched","T0 IC","T2 IC","IC change","Net change (bp)"],
            rows,[44,265,333,405,478,568],23)
    r.text(44,289,"Nine T2 checkpoints",13,INK,True)
    r.para(310,"Best is the first epoch with minimum validation loss. Last is the final epoch trained. The two right columns show changes versus the same fold's T0 predictions.")
    detail = daily.groupby(["fold","arm","seed"]).mean(numeric_only=True)
    rows = []
    for m in fits.itertuples():
        shift = detail.loc[m.fold,"T2",m.seed]-detail.loc[m.fold,"T0",0]
        rows.append([f"{m.fold[-1]}    /    {m.seed}", f"{m.last_train}",f"{int(m.epoch)}",
                     str(int(m.epochs_run)),f"{m.best_pinball*10000:.2f}",f"{shift.ic:+.4f}",f"{shift.net_bp:+.2f}"])
    r.table(365,["Fold / seed","Final train date","Best","Last","Val. loss (bp)","IC change","Net change (bp)"],
            rows,[44,213,263,310,398,477,568],21)
    r.text(44,611,"Paired uncertainty",13,INK,True)
    r.para(634,f"Seed differences were averaged within date before 10,000 five-session block resamples within each fold. Net spread improved for {int(delta.positive_net_seeds)} of 3 seeds overall but declined in fold 2. Restricting the comparison to fully labeled dates gives changes of {delta.complete_ic:+.4f} RankIC and {delta.complete_net_bp:+.2f} bp net. All seeds share the same market history.")
    r.link(44,718,"All fold metrics",(OUT/"folds.csv").resolve().as_uri())
    r.link(248,718,"Seed summaries",(OUT/"seeds.csv").resolve().as_uri())


def curves_page(r, fits, curves):
    r.start("When did validation loss stop improving?")
    r.para(111, f"Early stopping ended {int(fits.stopped_early.sum())} of 9 fits before epoch 30. After five epochs without a new validation minimum, the trainer restored the best checkpoint (dot). In fold 1, training loss fell while validation loss fluctuated.")
    for i,seed in enumerate(SEEDS):
        r.rule(44+108*i,169,63+108*i,169,COLORS[i],2)
        r.text(70+108*i,172,f"Seed {seed}",9,COLORS[i],True)
    for i,f in enumerate(FOLDS):
        sub = curves[curves.fold==f].copy()
        scale = fits[fits.fold==f].scale.unique()
        assert len(scale)==1
        sub["train_bp"] = 1e4*scale[0]*sub.train_loss
        sub["val_bp"] = 1e4*sub.pinball
        last = sub.epoch.max()
        chart(r,44,204+151*i,sub,"train_bp",f"Fold {i+1}    /    Training",last)
        chart(r,325,204+151*i,sub,"val_bp",f"Fold {i+1}    /    Validation",last)
    r.para(657, "Charts show pinball loss in log-return basis points by epoch. Training loss averages batches of up to eight dates, rescaled by the training target's standard deviation. Validation averages eligible issuer decisions. Vertical scales vary by panel.",10)
    r.link(44,721,"Epoch data",(OUT/"learning.csv").resolve().as_uri())
    r.link(248,721,"Fit details",(OUT/"fits.csv").resolve().as_uri())


def provenance(r, fits, cov, summary):
    r.start("Which observations entered the comparison?")
    r.para(112,"The core list reflects present-day membership. Historical ticker, issuer and share-class filters reduce coverage. A gap, zero volume or ambiguous identity invalidates the context. Each exclusion below counts once, in filter order.")
    stats = cov.drop(columns="ticker").sum()
    rows = [["All core symbol-dates",f"{len(cov)*189:,}"],["Insufficient consecutive positive-volume history",f"{stats.insufficient_bars:,}"],
            ["No usable issuer mapping at the decision",f"{stats.missing_mapping:,}"],
            ["Corporate action exclusion",f"{stats.action:,}"],["Identity discontinuity in the 128-bar context",f"{stats.identity_break:,}"],
            ["Forecasts per setting",f"{stats.forecasts:,}"],["Unavailable three-session outcomes",f"{stats.missing_labels:,}"],
            ["Matched decisions per setting",f"{stats.matched:,}"]]
    r.table(174,["Coverage","Count"],rows,[44,568],18)
    r.text(44,366,"Chronology and controls",13,INK,True)
    r.para(388,"Revised SIP history ends January 31, 2019 for this run. Decisions use reconstructed availability one minute after close. The three expanding folds purge three sessions, then leave a five-session gap. The 126 locked sessions from June 17 through December 15, 2026 stayed sealed.",10)
    r.para(449,"The pinned Rust runner scored the frozen Tempus v3 graph by date. T0 converts prices relative to the encoder log-price center. T2 estimates returns from the last close. Both use Unknown sector and zero event features. This comparison cannot separate retraining from the change in reference price.",10)
    r.para(520,"Residual returns subtract trailing 60-session beta times the forward SPY log return. Forecast medians are neutralized against beta and divided by predicted volatility. The matched top-minus-bottom quintile spread pays 5 bp per unit of half-L1 turnover, including exits. Turnover resets each fold. These are stock diagnostics without contract or portfolio simulation.",10)
    r.text(44,603,"Verification and files",13,INK,True)
    r.para(624,f"One frozen run and three T2 seeds ran locally across all folds, with no launch charges. T2 had {fits.crossed.sum():,} crossed forecasts across seeds. The largest candidate ONNX error was {fits.onnx_error.max():.2g} log units. All H3 median ranks matched outside ties. Frozen 96% coverage was {summary.loc['T0'].coverage96:.1%} versus {summary.loc['T2'].coverage96:.1%} for T2.",10)
    r.text(44,687,"Tempus v3 SHA-256    "+digest(MODEL),8.6,GRAY)
    for x,title,file in [(44,"Coverage","coverage.csv"),(154,"Ledger","ledger.jsonl"),(243,"Protocol","protocol.md"),
                         (344,"Predictions","predictions.parquet"),(462,"Data hashes","data.json")]:
        r.link(x,716,title,(OUT/file).resolve().as_uri())


def main():
    summary = pd.read_csv(OUT/"summary.csv",index_col=0)
    delta = pd.read_csv(OUT/"contrasts.csv",index_col=0).loc["T2-T0"]
    cov = pd.read_csv(OUT/"coverage.csv")
    fits = pd.read_csv(OUT/"fits.csv").query("arm == 'T2'").sort_values(["fold","seed"])
    curves = pd.read_csv(OUT/"learning.csv")
    daily = pd.read_csv(OUT/"daily.csv")
    r = Report(PREVIEW)
    r.c.setTitle("Exploratory | Tempus v3 and T2 across the full core list")
    overview(r,summary,delta,daily[daily.arm=="T0"],cov)
    stability(r,fits,daily,delta)
    curves_page(r,fits,curves)
    provenance(r,fits,cov,summary)
    r.c.save()


if __name__ == "__main__":
    main()
