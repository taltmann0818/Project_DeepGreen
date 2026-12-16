"""Render the exploratory comparison from verified local metrics only."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit

from .tft_data import OUT, MODEL
from .build import digest

PDF = Path("Research/tempus-v1-exploratory-local-053df3cc.pdf")
INK, GREEN, GRAY, RED, LINE = "#122d39", "#00675b", "#435d6a", "#ac4229", "#d9e6e6"
ARMS = ["Frozen ONNX", "Last close", "TFT refit", "Gated conv.", "Ranking loss",
        "Extra training", "Policy update"]


class Report:
    def __init__(self, pdf=PDF):
        self.c = Canvas(str(pdf), pagesize=(612, 792))
        self.c.setTitle("Exploratory | Tempus TFT on reconstructed SIP history")
        self.page = 0

    def text(self, x, y, s, size=10, color=INK, bold=False, right=False):
        self.c.setFillColor(HexColor(color))
        self.c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        fn = self.c.drawRightString if right else self.c.drawString
        fn(x, 792-y, str(s))

    def rule(self, x, y, x2, y2, color=LINE, width=.7):
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(width)
        self.c.line(x, 792-y, x2, 792-y2)

    def para(self, y, s, size=10.5):
        for ln in simpleSplit(s, "Helvetica", size, 524):
            self.text(44, y, ln, size)
            y += size*1.4
        return y

    def start(self, title):
        if self.page:
            self.c.showPage()
        self.page += 1
        self.text(44, 36, "DEEPGREEN    /    TEMPUS V1", 9, GREEN, True)
        self.text(568, 36, "EXPLORATORY    /    RECONSTRUCTED CLOCKS", 9, RED, True, True)
        self.rule(44, 49, 568, 49)
        self.text(44, 82, title, 21, INK, True)
        self.rule(44, 744, 568, 744)
        self.text(44, 762, "LOCAL CPU     /     16 DEC 2026     /     NO LOCKED EVALUATION", 8, GRAY, True)
        self.text(568, 762, f"{self.page:02d}    /    04", 9, GRAY, True, True)

    def table(self, y, cols, rows, xs, dy=21):
        for i, row in enumerate([cols]+rows):
            for k, (x, v) in enumerate(zip(xs, row)):
                self.text(x, y, v, 8.6 if i == 0 else 9.6, GREEN if i == 0 else INK,
                          not i or not k, bool(k))
            self.rule(44, y+6, 568, y+6)
            y += dy

    def plot(self, x, y, series, title, w=235, height=91):
        self.text(x, y, title, 10, INK, True)
        vals = np.concatenate([a for a in series.values()])
        low, high = vals.min(), vals.max()
        for v, pos in ((high, y+20), (low, y+20+height)):
            self.text(x, pos+3, f"{v:.4g}", 8, GRAY)
            self.rule(x+40, pos, x+w, pos)
        for i, (name, a) in enumerate(series.items()):
            color = [GREEN, RED, "#5159a0"][i]
            self.text(x+42+62*i, y+height+39, name, 8.5, color, True)
            xx = np.linspace(x+42, x+w, len(a))
            yy = y+20+height*(high-a)/max(high-low, 1e-9)
            for j in range(1, len(a)):
                self.rule(xx[j-1], yy[j-1], xx[j], yy[j], color, 1.7)
            self.c.setFillColor(HexColor(color))
            for u, v in zip(xx, yy):
                self.c.circle(u, 792-v, 1.7, fill=1, stroke=0)

    def link(self, x, y, label, url):
        self.text(x, y, label, 9.5, GREEN, True)
        width = self.c.stringWidth(label, "Helvetica-Bold", 9.5)
        self.rule(x, y+2, x+width, y+2, GREEN)
        self.c.linkURL(url, (x, 790-y, x+width, 803-y), relative=0)


def passed(r):
    return (r.ic >= .01 and r.direction >= .01 and r.net_bp >= 10 and r.ic_lo > 0 and
            r.net_bp_lo > 0 and r.coverage_error_pp <= 2 and r.pinball_pct <= 2 and
            r.positive_net_seeds >= 2)


def main():
    s = pd.read_csv(OUT/"summary.csv", index_col=0)
    p = pd.read_csv(OUT/"contrasts.csv", index_col=0)
    fits = pd.read_csv(OUT/"fits.csv")
    curves = pd.read_csv(OUT/"learning.csv")
    daily = pd.read_csv(OUT/"daily.csv")
    dates = daily[daily.arm=="T0"]
    r = Report()
    a, b, c = (p.loc[k] for k in ("T6-T4", "T6-T5", "T6-T0"))
    r.start("Did reinforcement learning improve the TFT?")
    verdict = "Both policy comparisons passed." if passed(a) and passed(b) else "The policy failed the retention criteria."
    r.para(114, f"{verdict} Relative to its supervised starting point, the policy changed mean daily RankIC by {a.ic:+.4f} and net residual spread by {a.net_bp:+.1f} bp. Against the frozen ONNX graph, the changes were {c.ic:+.4f} and {c.net_bp:+.1f} bp.", 12)
    r.text(44, 188, "Development test results", 13, INK, True)
    r.para(207, f"April 27, 2018 to January 28, 2019. Each arm uses {dates.matched.sum():,} matched issuer decisions across 189 dates. Metrics give each date equal weight and average the three seeds for trained arms.")
    rows = [[f"{k}   {ARMS[i]}", f"{v.ic:+.4f}", f"{100*v.direction:.1f}%", f"{v.spread_bp:+.1f}",
             f"{v.net_bp:+.1f}", f"{v.pinball*1e4:.1f}", f"{100*v.coverage80:.1f}%", f"{100*v.coverage96:.1f}%"]
            for i,(k,v) in enumerate(s.iterrows())]
    r.table(256, ["Model","RankIC","Dir.","Gross bp","Net bp","Loss bp","80% cov.","96% cov."],
            rows, [44,201,254,321,377,432,500,568], 23)
    r.para(449, "RankIC measures how well risk-adjusted scores order three-session residual returns. Direction uses the unadjusted H3 median and excludes flat moves. Loss is mean pinball loss in log-return basis points. Both coverage columns pool the three horizons.")
    r.text(44, 522, "What the baseline measures", 13, INK, True)
    r.para(545, f"T0 converts predicted prices relative to the encoder log-price center. T1 uses the identical graph outputs relative to the last close. That change alone shifts RankIC by {p.loc['T1-T0'].ic:+.4f}. The frozen graph's nominal 96% interval covers {s.loc['T0'].coverage96:.1%} under T0 and {s.loc['T1'].coverage96:.1%} under T1. Neither control has verified training cutoffs or the original fitted scalers.")
    r.text(44, 631, "Scope of the evidence", 13, INK, True)
    refit = p.loc["T2-T0"]
    r.para(654, f"T2 had the highest mean RankIC. Its lift over T0 was {refit.ic:+.4f} with a 95% interval of [{refit.ic_lo:+.4f}, {refit.ic_hi:+.4f}]. Revised split-adjusted prices, reconstructed clocks, overlapping outcomes and a small present-day universe limit the evidence. Net spread is a stock ranking diagnostic. No options, portfolio or locked evaluation was run.")
    r.start("How large were the paired changes?")
    r.para(111, "Each estimate subtracts the second model from the first. Brackets show paired 95% intervals from 10,000 five-session moving-block resamples within folds. The last column adjusts seven one-sided RankIC tests using Holm's method. T6 versus T1 is descriptive.")
    rows = [[k, f"{v.ic:+.4f}", f"[{v.ic_lo:+.4f}, {v.ic_hi:+.4f}]", f"{v.net_bp:+.1f}",
             f"[{v.net_bp_lo:+.1f}, {v.net_bp_hi:+.1f}]", f"{v.holm_ic:.3f}" if np.isfinite(v.holm_ic) else "-"]
            for k,v in p.iloc[:8].iterrows()]
    r.table(176, ["Contrast","RankIC","95% interval","Net bp","95% interval, bp","Holm p"], rows,
            [44,160,290,361,496,568], 21)
    r.text(44, 388, "Policy retention tests", 13, INK, True)
    gates = [("RankIC lift",">= 0.010","ic",.01,1), ("Direction lift",">= 1 pp","direction",.01,100),
             ("Net spread lift",">= 10 bp","net_bp",10,1), ("Lower IC bound","> 0","ic_lo",0,1),
             ("Lower spread bound","> 0 bp","net_bp_lo",0,1), ("Added coverage error","<= 2 pp","coverage_error_pp",2,1),
             ("Loss change","<= 2%","pinball_pct",2,1), ("Seeds with net lift",">= 2 of 3","positive_net_seeds",2,1)]
    rows = []
    for label, rule, key, threshold, factor in gates:
        row = [label, rule]
        for t in (a,b):
            v = t[key]
            ok = v <= threshold if rule.startswith("<") else v > threshold if rule.startswith("> ") else v >= threshold
            fmt = ".4f" if key.startswith("ic") else ".3f" if key=="coverage_error_pp" else ".2f"
            value = str(int(v)) if key=="positive_net_seeds" else format(v*factor, fmt)
            row += [value, "pass" if ok else "fail"]
        rows.append(row)
    r.table(416, ["Metric","Threshold","T6 vs T4","Result","T6 vs T5","Result"], rows,
            [44,263,355,410,513,568], 19)
    arch = p.loc["T3-T2"]
    ranking = p.loc["T4-T3"]
    r.para(608, f"T3 versus T2 needed at least +0.005 RankIC and no loss increase. Its {arch.ic:+.4f} RankIC change and {arch.pinball_pct:+.2f}% loss change {'pass' if arch.ic>=.005 and arch.pinball_pct<=0 else 'fail'} that test. T4 needed positive incremental RankIC. The observed {ranking.ic:+.4f} change {'passes' if ranking.ic>0 else 'fails'}.")
    r.para(675, f"Coverage error uses the worse change in absolute error for the two intervals. Removing all three dates with incomplete outcomes gives T6 versus T4 changes of {a.complete_ic:+.4f} RankIC and {a.complete_net_bp:+.1f} bp net. Seed averaging does not create additional independent test dates.")
    r.start("Training and policy stability")
    def lines(arms, key):
        return {arm:curves[curves.arm==arm].groupby("epoch")[key].mean().to_numpy() for arm in arms}
    r.para(112, "Lines average available fits at each epoch. The supervised objective includes a ranking term for T4. Validation loss is unscaled mean pinball loss in log-return units. Continuation diagnostics use the eight sampled cross-sections per training date.")
    r.plot(44, 173, lines(["T2","T3","T4"],"train_loss"), "Training objective")
    r.plot(322, 173, lines(["T2","T3","T4"],"pinball"), "Validation pinball")
    r.plot(44, 333, lines(["T6"],"reward"), "Mean policy reward")
    r.plot(322, 333, lines(["T6"],"reward_sd"), "Within-date reward dispersion")
    r.plot(44, 493, lines(["T6"],"kl"), "Policy KL to T4, nats")
    r.plot(322, 493, lines(["T5","T6"],"pinball"), "Continuation validation pinball")
    rl = curves[curves.arm=="T6"]
    r.para(657, f"The largest train KL was {rl.kl.max():.4f} nats, versus the 0.05 limit. Mean rollout components across epochs were {rl.ic.mean():+.4f} IC, {rl.spread_bp.mean():+.1f} bp gross spread, {rl.turnover.mean():.2f} turnover and {rl.relative_pinball.mean():.3f} times reference pinball. The policy skipped {int(rl.skipped.sum())} date groups. Reward uses the clipped net spread and a pinball penalty.")
    r.start("Fold and seed checks")
    r.para(111, "The three 63-date blocks start April 27, July 27 and October 25, 2018. Each row compares the policy with the matching checkpoint. The final three columns show selected epochs. Selection used validation pinball after safety checks.")
    piv = daily.groupby(["fold","seed","arm"])[["ic","net_bp"]].mean()
    ep = fits.set_index(["fold","seed","arm"]).epoch
    rows = []
    for f in ("tft_1","tft_2","tft_3"):
        for seed in (17,29,43):
            t = piv.loc[(f,seed,"T6")]
            u,v = (t-piv.loc[(f,seed,k)] for k in ("T4","T5"))
            rows.append([f"{f[-1]}   /   {seed}", f"{u.ic:+.4f}", f"{u.net_bp:+.1f}", f"{v.ic:+.4f}", f"{v.net_bp:+.1f}",
                         *[int(ep.loc[(f,seed,k)]) for k in ("T4","T5","T6")]])
    r.table(177, ["Fold / seed","IC vs T4","bp vs T4","IC vs T5","bp vs T5","T4","T5","T6"], rows,
            [44,168,245,322,400,460,515,568], 19)
    r.text(44, 393, "Data and calculation", 13, INK, True)
    r.para(417, "Before filtering, 32 of 164 core symbols were chosen by ticker hash. Dated issuer and action checks, consecutive 128-bar histories and positive volume left 28 issuers. The fitted folds had 376, 439 and 502 training dates. The last 126 sessions stayed sealed. No event data was imputed. Sentiment columns are zero and sector is Unknown.")
    r.para(495, "Subtract 60-session beta times SPY's forward return from each stock return. Neutralize medians against beta and divide by forecast volatility before ranking. The equal-weight top-minus-bottom quintile spread pays 5 bp per unit of half-L1 turnover, including exits. Three of 5,239 test decisions lack labels. The comparison retains matched peers and resets positions at fold boundaries.")
    r.text(44, 586, "Local run provenance", 13, INK, True)
    r.para(608, f"17 settings, 51 fold records, 45 fitted checkpoints and no paid launches. The pinned Rust runner scored Tempus v3 one date at a time after a Python runtime discrepancy. T2 had {int(fits[fits.arm=='T2'].crossed.sum())} crossed rows. Ordered heads had {int(fits[fits.arm.isin(['T3','T4','T5','T6'])].crossed.sum())}. Maximum candidate export error was {fits.onnx_error.max():.2g} log units.")
    r.text(44, 680, "ONNX SHA-256   "+digest(MODEL), 8.5, GRAY)
    r.link(44, 710, "Design", Path("Research/tft_architecture_rl_experiment.md").resolve().as_uri())
    r.link(135, 710, "Ledger", (OUT/"ledger.jsonl").resolve().as_uri())
    r.link(225, 710, "Epoch metrics", (OUT/"learning.csv").resolve().as_uri())
    r.link(363, 710, "Paired tests", (OUT/"contrasts.csv").resolve().as_uri())
    r.link(495, 710, "All fits", (OUT/"fits.csv").resolve().as_uri())
    r.c.save()


if __name__ == "__main__":
    main()
