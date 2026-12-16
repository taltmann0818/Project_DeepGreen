import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from deepgreen.point_in_time import Panel, blocked, midnight, resolve
from deepgreen.splits import Example, assignments, fold, schedules, series, train_mask
from deepgreen.demo import fit

DAY = 86400
T = 100*DAY


def mapping(ticker="ABC", start=T, end=T+20*DAY, issuer="I", known=T):
    return dict(issuer_id=issuer, ticker=ticker, effective_from=start, effective_to=end,
                known_at=known, security_id="S", mapping_source="fixture", proxy_at=start)


def action(kind="split", effective=T, known=T, key="ABC"):
    return dict(kind=kind, issuer_or_ticker=key, effective_at=effective,
                known_at=known, proxy_at=effective, note="fixture")


class ClockTests(unittest.TestCase):
    def test_issuer_rename_reuse_and_overlap(self):
        rows = [mapping(end=T+50), mapping("DEF", start=T+50), mapping(start=T+50, issuer="J")]
        self.assertIsNone(resolve(rows, "ABC", T-1))
        self.assertEqual(resolve(rows, "I", T+49)["ticker"], "ABC")
        self.assertEqual(resolve(rows, "I", T+50)["ticker"], "DEF")
        self.assertEqual(resolve(rows, "ABC", T+50)["issuer_id"], "J")
        self.assertIsNone(resolve(rows+[mapping()], "ABC", T))

    def test_strict_never_substitutes_proxy(self):
        ref = dict(issuer_map=[mapping(known=T+3)], corporate_actions=[])
        self.assertIsNone(Panel(ref).lookup("ABC", T))
        self.assertIsNotNone(Panel(ref, reconstructed=True).lookup("ABC", T))
        self.assertIsNotNone(Panel(ref).lookup("ABC", T+3))

    def test_rust_action_window(self):
        for kind in ("adjusted_option", "delisting", "merger", "split"):
            for effective in (T-DAY, T, T+3*DAY):
                self.assertTrue(blocked([action(kind, effective, T, "I")], "I", "ABC", T, T+3*DAY))
        for row in (action(known=T+1), action(effective=T-DAY-1), action(effective=T+3*DAY+1),
                    action(kind="rename"), action(key="XYZ")):
            self.assertFalse(blocked([row], "I", "ABC", T, T+3*DAY))

    def test_stale_mapping_expires_on_known_break(self):
        p = Panel(dict(issuer_map=[mapping()], corporate_actions=[action("rename", T+1, T+2)]))
        self.assertIsNotNone(p.lookup("ABC", T+1))
        self.assertIsNone(p.lookup("ABC", T+2))

    def test_local_daylight_saving(self):
        self.assertEqual(midnight("2024-03-10", 1)-midnight("2024-03-10"), 23*3600)


class PartitionTests(unittest.TestCase):
    def test_embargo_and_seal(self):
        days = list(pd.bdate_range("2016-01-04", "2026-12-15").strftime("%Y-%m-%d"))
        s = schedules(days)
        table = assignments(days, s)
        self.assertFalse(table.duplicated(["fold", "session"]).any())
        self.assertTrue((table[table.session_index >= len(days)-126].role == "locked").all())
        self.assertEqual(s["locked"]["first"] - s["folds"]["rl"]["blocks"]["test"]["last"], 16)
        for name, spec in s["folds"].items():
            blocks = spec["blocks"]
            for left, right in [("train","validation"), ("validation","test")]:
                self.assertLess(blocks[left]["last"]+spec["horizon"], blocks[right]["first"])
                self.assertEqual(blocks[right]["first"]-blocks[left]["last"]-1,
                                 spec["purge"]+spec["embargo"])
            if name.startswith("rl_dev"):
                self.assertLess(blocks["test"]["end"], "2024-01-01")
            if name.startswith(("credit", "tft")):
                self.assertEqual(blocks["test"]["last"]-blocks["test"]["first"]+1, 63)
        self.assertLess(s["folds"]["pretrain"]["blocks"]["test"]["last"]+3,
                        s["folds"]["rl"]["blocks"]["train"]["first"])

    def test_label_and_matter_purging(self):
        self.assertTrue(train_mask(1, 4, ["a"], {"b"}, 5))
        self.assertFalse(train_mask(1, 5, [], set(), 5))
        self.assertFalse(train_mask(1, 4, ["b"], {"b"}, 5))
        with self.assertRaises(ValueError):
            fold(list(range(10)), "bad", 0, 3, 6, 10)

    def evaluate(self, *, acts=(), role="validation", receipt=T, missing=False):
        panel = Panel(dict(issuer_map=[mapping()], corporate_actions=acts))
        frame = pd.DataFrame(dict(open=1, high=1, low=1, close=1, volume=1,
                                  session_index=np.arange(10), received_at=receipt))
        if missing:
            frame = frame.drop(5)
        return list(series(frame, panel, "ABC", T+DAY*np.arange(10), 3, 3, 2, 2,
                           role, T+9*DAY, {}, set()))

    def test_future_action_or_gap_never_changes_decision(self):
        fixed = self.evaluate()[0]
        self.assertIsNotNone(fixed.log_returns)
        for changed in [self.evaluate(acts=[action("split", T+4*DAY, T+4*DAY)]),
                        self.evaluate(missing=True)]:
            self.assertEqual(changed[0].at, fixed.at)
            np.testing.assert_array_equal(changed[0].bars, fixed.bars)
            self.assertIsNone(changed[0].log_returns)
        self.assertFalse(self.evaluate(role="train", missing=True))
        self.assertFalse(self.evaluate(acts=[action("split", T+4*DAY, T)]))
        self.assertFalse(self.evaluate(receipt=T+3*DAY))

    def test_design_contract(self):
        headings = ["Question and hypothesis", "Data and timing", "Arms and budget",
                    "Training and splits", "Replay and tracking", "Decision criteria",
                    "Risks and limitations", "Results and provenance"]
        for path in Path("Research").glob("*experiment*.md"):
            self.assertEqual([s[3:] for s in path.read_text().splitlines() if s.startswith("## ")], headings)

    def test_validation_labels_do_not_change_fit_or_predictions(self):
        rng = np.random.default_rng(17)
        rows = [Example("ABC", "I", t, rng.uniform(10, 11, size=(128, 5)),
                        t+3, rng.normal(0, 0.01, 3)) for t in range(20)]
        changed = [Example(r.ticker, r.issuer, r.at, r.bars, r.label_known, -r.log_returns)
                   for r in rows[15:]]
        first, _, predictions = fit(rows[:15], rows[15:])
        second, _, recomputed = fit(rows[:15], changed)
        self.assertEqual(first, second)
        np.testing.assert_array_equal(predictions, recomputed)


if __name__ == "__main__":
    unittest.main()
