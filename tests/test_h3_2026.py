"""Unit tests for the 2026 H3 3-session beta-neutral replay and gate checks."""
import importlib.util
import subprocess
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from deepgreen.h3_eval import gate_status
from deepgreen.h3_replay import STOCK, cohort, read_stock, reconcile

EXTRAS = importlib.util.find_spec("torch") is not None


class TestH3Replay(unittest.TestCase):
    def test_cohort_beta_neutral_and_missing_marks(self):
        rng = np.random.default_rng(7)
        n = 20
        s = rng.normal(size=n)
        b = np.column_stack([rng.uniform(0.5, 1.5, n), rng.uniform(0.5, 1.5, n), rng.uniform(0.5, 1.5, n)])
        marks = np.full((n, 3, 2), 100.0)
        marks[:, :, 1] = 101.0
        # Force one top-quintile missing open and one bottom-quintile missing day-2 mark.
        order = s.argsort(kind="stable")
        marks[order[-1], 0, :] = np.nan
        marks[order[0], 2, :] = np.nan
        b[order[0], 2] = np.nan
        spy = np.array([[500.0, 502.0], [503.0, 501.0], [501.0, 504.0]])

        counts, leg = cohort(s, b, marks, spy)
        self.assertEqual(counts[0], 4)  # k = 20 // 5
        self.assertEqual(counts[1], 3)  # one long omitted at open
        self.assertEqual(counts[2], 4)  # all shorts opened
        self.assertEqual(counts[4], 1)  # one unresolved day-2 expiry
        self.assertAlmostEqual(leg[0, 4], 1.0, places=10)  # initial gross including SPY hedge = 1
        self.assertGreater(leg[2, 3], 0.0)  # stale capital flagged on day 2

    def test_rust_stock_extension_reconciles(self):
        if not STOCK.exists():
            self.skipTest("Compiled stock binary not present")
        rng = np.random.default_rng(11)
        n = 15
        parts, ref = [], []
        lines = []
        spy_path = np.array([[500.0, 503.0], [502.0, 496.0], [497.0, 504.0], [503.0, 495.0], [496.0, 505.0], [504.0, 499.0], [500.0, 506.0]])
        for t in range(5):
            s = rng.normal(size=n)
            b = rng.uniform(0.6, 1.4, size=(n, 3))
            marks = 50.0 + rng.uniform(-1.0, 1.0, size=(n, 3, 2))
            spy = spy_path[t : t + 3]
            cnt, leg = cohort(s, b, marks, spy)
            ref.append([t + 1, *cnt])
            parts.append(leg)
            at = 1000 + t * 100
            hdr = [t + 1, at, at, n]
            for u in range(3):
                hdr.extend([at + 10 + u * 30, at + 20 + u * 30, spy[u, 0], spy[u, 1]])
            lines.append(" ".join(map(str, hdr)))
            vals = np.column_stack((s, np.concatenate((b[:, :, None], marks), axis=2).reshape(n, -1)))
            for row in vals:
                lines.append(" ".join(f"{v:.17g}" for v in row))
        out = subprocess.check_output([STOCK], input=("\n".join(lines) + "\n").encode(), env={})
        counts, frame, stats = read_stock(out)
        np.testing.assert_array_equal(counts.values, ref)
        reconcile(frame, stats, parts)

    def test_gate_status(self):
        scores = pd.DataFrame(
            {
                "return_pct": [1.0, 2.0, 5.0, 4.0, 3.0],
                "sharpe": [0.2, 0.4, 0.8, 0.7, 0.6],
                "max_beta": [1e-12] * 5,
                "unresolved": [0] * 5,
            },
            index=["V3", "T217", "E17", "E29", "E43"],
        )
        idx = [f"{a}-{b}" for a in ("E17", "E29", "E43", "Mean") for b in ("V3", "T217")]
        contrasts = pd.DataFrame({"net_diff_bp_lo": [0.5] * len(idx)}, index=idx)
        self.assertTrue(gate_status(scores, contrasts)["followup_flag"])

        contrasts.loc["E43-T217", "net_diff_bp_lo"] = -0.1
        self.assertFalse(gate_status(scores, contrasts)["followup_flag"])

        contrasts.loc["E43-T217", "net_diff_bp_lo"] = 0.2
        scores.loc["V3", "unresolved"] = 1
        self.assertFalse(gate_status(scores, contrasts)["followup_flag"])


if __name__ == "__main__":
    unittest.main()
