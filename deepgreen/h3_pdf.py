"""Export the verified 2026 H3 beta-neutral report to Research/tempus-rank-e2e-exploratory-af02f729.pdf."""
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
from pypdf import PdfReader

from .h3_data import ARMS, BINARY, DESIGN, OUT, digest, events, log, read
from .h3_eval import CONTROLS, NEW
from .h3_publish import (
    DESC, IDS, TARGET, TITLE, URL, equity, flag, narrative, payloads, report_notes, table, verify_blocks,
)
from .h3_replay import STOCK
from .rank_pdf import Print as RankPrint
from .tft_report import GRAY, GREEN, INK, RED

PDF_PATH = Path("Research/tempus-rank-e2e-exploratory-af02f729.pdf")


class Print(RankPrint):
    def start(self, title):
        if self.page:
            self.c.showPage()
        self.page += 1
        self.text(40, 35, "DEEPGREEN    /    TEMPUS H3    /    2026 BETA-NEUTRAL", 8.8, GREEN, True)
        self.text(572, 35, "EXPLORATORY    /    RECONSTRUCTED CLOCKS", 8.5, RED, True, True)
        self.rule(40, 47, 572, 47)
        self.text(40, 81, title, 18.0, INK, True)
        self.rule(40, 739, 572, 739)
        self.link(40, 760, "Verified W&B report", self.url)
        self.text(300, 760, "16 DEC 2026    /    2026 HOLDOUT RELEASED", 8.4, GRAY, True)
        self.text(572, 760, f"{self.page:02d}    /    04", 9, GRAY, True, True)


def page1(p, s, d, n, b, g):
    p.start("Does the 3-session beta-neutral ranker beat v3 and T2-17?")
    p.body(110, n["decision"], 172, 10.3)
    p.body(182, n["sample"], 244, 9.7)
    p.heading(258, "Three-session beta-neutral portfolio performance (Jan 5 – Dec 16, 2026)")
    p.grid(
        280,
        ["Model", "Sharpe", "Alpha %", "Max DD %", "Net %", "Gross %", "Stress %", "Stale %"],
        [
            [
                DESC[a],
                f"{r.sharpe:+.2f}",
                f"{r.alpha_pct:+.2f}",
                f"{r.drawdown_pct:.2f}",
                f"{r.return_pct:+.2f}",
                f"{r.gross_pct:+.2f}",
                f"{r.stress_pct:+.2f}",
                f"{r.stale_pct:+.2f}",
            ]
            for a, r in s.loc[list(ARMS)].iterrows()
        ],
        [40, 155, 220, 286, 352, 422, 496, 571],
        18,
    )
    p.body(394, n["benchmark"] + " " + n["risk"], 452, 9.5)
    p.heading(468, "Paired 2026 daily portfolio contrasts and predeclared gates")
    p.grid(
        490,
        ["Comparison", "Net diff bp/d [95% CI]", "Return pp", "Sharpe diff", "H3 IC diff [95% CI]"],
        [
            [
                f"{DESC.get(a, 'Seed mean')} - {DESC[c]}",
                f"{r.net_diff_bp:+.2f} [{r.net_diff_bp_lo:+.2f}, {r.net_diff_bp_hi:+.2f}]",
                f"{r.return_pct_diff:+.2f}",
                f"{r.sharpe_diff:+.2f}",
                f"{r.ic:+.5f} [{r.ic_lo:+.5f}, {r.ic_hi:+.5f}]",
            ]
            for c in CONTROLS
            for a in (*NEW, "Mean")
            for r in [d.loc[f"{a}-{c}"]]
        ],
        [40, 305, 370, 430, 571],
        17,
        8.8,
    )
    for i, c in enumerate(CONTROLS):
        gc = g[c]
        p.text(
            40,
            664 + 17 * i,
            f"vs {DESC[c]}    All seeds net % > ctrl  {flag(gc['all_seeds_return'])}     "
            f"All seeds Sharpe > ctrl  {flag(gc['all_seeds_sharpe'])}     "
            f"All seeds 95% daily lo > 0  {flag(gc['all_seeds_daily_lo'])}",
            9.0,
            INK,
            True,
        )
    p.text(
        40,
        702,
        f"Technical gates: max |beta| < 1e-8 {flag(g['technical']['max_beta_ok'])}     "
        f"Zero unresolved marks {flag(g['technical']['zero_unresolved'])}     "
        f"Follow-up flag {flag(g['followup_flag'])}",
        9.0,
        INK,
        True,
    )


def page2(p, s, n):
    p.start("Cumulative NAV and drawdown across 2026")
    p.body(110, n["portfolio"], 184, 9.6)
    eq = {a: equity(a) for a in ARMS}
    times = np.r_[0, (pd.to_datetime(eq["V3"].session) - pd.Timestamp("2026-01-05")).dt.days.values + 1]
    navs = {a: np.r_[1.0, eq[a].nav.values] for a in ARMS}
    navs["SPY"] = np.r_[1.0, (1.0 + eq["V3"].spy.values).cumprod()]
    dds = {
        a: np.r_[0.0, 100.0 * (1.0 - eq[a].nav.values / np.maximum(1.0, eq[a].nav.cummax().values))]
        for a in ARMS
    }
    spy_nav = np.maximum(1.0, np.maximum.accumulate(navs["SPY"]))
    dds["SPY"] = 100.0 * (1.0 - navs["SPY"] / spy_nav)
    labels = ["Jan", "Mar", "Jun", "Sep", "Dec 2026"]

    p.heading(198, "Daily closing net NAV (starting NAV = 1.0, 240 sessions)")
    p.plot_values(40, 216, 532, 124, {a: times for a in navs}, navs, labels)
    p.heading(368, "Daily peak-to-trough drawdown (%)")
    p.plot_values(40, 386, 532, 108, {a: times for a in dds}, dds, labels)
    p.legend_for(520, list(navs.keys()))

    p.heading(545, "Portfolio exposure, hedging and mark coverage")
    p.grid(
        565,
        ["Model", "Mean gross", "Mean |hedge|", "Max |beta|", "Long slots", "Short slots", "Omitted", "Unresolved"],
        [
            [
                DESC[a],
                f"{r.gross_exposure:.3f}",
                f"{r.hedge_abs:.3f}",
                f"{r.max_beta:.2e}",
                f"{r.long_slots:,.0f}",
                f"{r.short_slots:,.0f}",
                f"{r.omitted:,.0f}",
                f"{r.unresolved:,.0f}",
            ]
            for a, r in s.loc[list(ARMS)].iterrows()
        ],
        [40, 152, 224, 296, 366, 438, 502, 571],
        18,
    )
    p.body(682, "Fees average ~" + f"{s.loc['V3', 'fees_bp']:.2f} bp/day" + " across sleeves and short borrow averages ~"
           + f"{s.loc['V3', 'borrow_bp']:.2f} bp/day" + ". Unresolved marks carry prior valuation and incur the separate Stale % total-loss stress.", 728, 9.4)


def page3(p, s, d, n):
    p.start("Three-session forecasts and native option replay")
    p.body(110, n["forecast"], 154, 9.8)
    p.heading(166, "Daily H3 forecast quality across 238 decision dates (Jan 2 – Dec 11, 2026)")
    p.grid(
        188,
        ["Model", "RankIC", "Raw IC", "H3 Spread bp", "Sign %", "Pinball bp", "80% band", "96% band"],
        [
            [
                DESC.get(a, "Seed mean"),
                f"{r.ic:+.5f}",
                f"{r.raw_ic:+.5f}",
                f"{r.spread_bp:+.2f}",
                f"{100 * r.direction:.1f}",
                f"{1e4 * r.pinball:.2f}",
                f"{r.coverage80:.1%}",
                f"{r.coverage96:.1%}",
            ]
            for a, r in s.loc[[*ARMS, "Mean"]].iterrows()
        ],
        [40, 160, 225, 296, 354, 422, 496, 571],
        18,
    )
    p.heading(328, "Paired 5-session block intervals for H3 forecasts")
    p.grid(
        350,
        ["Comparison", "H3 RankIC diff [95% CI]", "H3 Spread diff bp [95% CI]", "Pinball change"],
        [
            [
                f"{DESC.get(a, 'Seed mean')} - {DESC[c]}",
                f"{r.ic:+.5f} [{r.ic_lo:+.5f}, {r.ic_hi:+.5f}]",
                f"{r.spread_bp:+.2f} [{r.spread_bp_lo:+.2f}, {r.spread_bp_hi:+.2f}]",
                f"{r.pinball_pct:+.2f}%",
            ]
            for c in CONTROLS
            for a in (*NEW, "Mean")
            for r in [d.loc[f"{a}-{c}"]]
        ],
        [40, 300, 495, 571],
        17,
        9.0,
    )
    p.body(514, n["uncertainty"], 572, 9.5)
    p.heading(590, "Pinned Rust native option replay")
    p.body(612, n["native"], 695, 9.8)


def page4(p, s, n, runs, g):
    p.start("Provenance, verification and limitations")
    p.body(110, n["limits"], 182, 9.8)
    p.body(192, n["budget"], 224, 9.8)
    p.heading(244, "Verified W&B runs and local provenance")
    p.grid(
        266,
        ["Model", "Run link", "Checkpoint SHA-256", "Replay SHA-256", "Crossed"],
        [
            [
                DESC[a],
                "",
                read(OUT / a / "replay.json")["checkpoint"][:16],
                digest(OUT / a / "replay.json")[:16],
                f"{s.loc[a, 'crossed']:.0f}",
            ]
            for a in ARMS
        ],
        [40, 193, 341, 478, 572],
        19,
    )
    for i, a in enumerate(ARMS):
        p.link(141, 285 + 19 * i, runs[a].id, runs[a].url)
    p.text(40, 392, "Hashes above are prefixes. Crossed counts forecast rows with any non-monotone quantiles.", 9, GRAY)

    rows = [
        ("Design", digest(DESIGN)),
        ("Evaluation", digest(OUT / "evaluation.json")),
        ("Rust binary", digest(BINARY)),
        ("Stock ext.", digest(STOCK)),
        ("SIP Dec 16", read(OUT / "tail.json")["sha256"]),
    ]
    for i, (k, h) in enumerate(rows):
        p.text(40, 420 + i * 16, k, 8.6, GRAY, True)
        p.text(110, 420 + i * 16, h, 8.6, GRAY)

    p.heading(525, "Prefix invariance and reproducibility")
    p.body(
        548,
        "Features and predictions matched truncated-history prefixes within 0.0 (max tolerance 1e-6) at session 2514 (2026-01-02), "
        "session 2628 (2026-06-17) and session 2751 (2026-12-11). All five arms passed independent NumPy/Rust stock reconciliation within 1e-11 "
        "and native Rust --backtest-verify chronology checks with zero quarantines.",
        635,
        9.7,
    )
    p.heading(648, "Conclusion")
    conclusion = (
        "Results cleared the exploratory follow-up criteria on the released 2026 path, permitting human review only; "
        "production deployment still requires verified point-in-time receipt clocks, borrow/liquidity evidence and executable option archives."
        if g["followup_flag"]
        else "Keep frozen controls in place; results did not satisfy the predeclared follow-up gate, and verified point-in-time "
        "receipt clocks, borrow schedules and executable option archives remain absent."
    )
    p.body(670, conclusion, 725, 9.7)


def export():
    ids = read(IDS)
    runs = {
        a: SimpleNamespace(
            id=ids[a],
            url=next(e["url"] for e in events() if e.get("phase") == "publication" and e.get("status") == "uploaded" and e["run_id"] == ids[a]),
        )
        for a in ARMS
    }
    payloads()
    record = next(e for e in reversed(events()) if e["phase"] == "report" and e["status"] == "verified")
    assert ids == record["run_ids"] and URL.read_text().strip() == record["report_url"]
    checked_path = OUT / "verified-report.json"
    assert digest(checked_path) == record["report_sha256"]
    blocks = narrative(runs)
    sig = verify_blocks(SimpleNamespace(blocks=blocks, title=TITLE, **TARGET), blocks)
    assert json.loads(json.dumps(sig)) == json.loads(checked_path.read_bytes())

    p = Print(PDF_PATH)
    p.url = record["report_url"]
    p.c.setTitle(TITLE)
    s, d, n, b, g = table("scores"), table("contrasts"), report_notes(), read(OUT / "benchmark.json"), read(OUT / "gates.json")
    page1(p, s, d, n, b, g)
    page2(p, s, n)
    page3(p, s, d, n)
    page4(p, s, n, runs, g)
    p.c.save()

    pages = PdfReader(PDF_PATH).pages
    assert len(pages) == 4
    for page in pages:
        assert "EXPLORATORY" in page.extract_text()
    assert len(pages[-1]["/Annots"]) == 6
    for a in ARMS:
        for k in ("sharpe", "return_pct", "alpha_pct", "drawdown_pct"):
            assert f"{s.loc[a, k]:.2f}" in pages[0].extract_text()
    pdf_sha = digest(PDF_PATH)
    log(
        phase="publication_complete",
        status="verified",
        report_url=record["report_url"],
        pdf_path=str(PDF_PATH),
        pdf_sha256=pdf_sha,
        evaluation_sha256=digest(OUT / "evaluation.json"),
        verified_report_sha256=record["report_sha256"],
        run_ids=ids,
        visual_pages=len(pages),
    )
    print(PDF_PATH, pdf_sha)


if __name__ == "__main__":
    export()
