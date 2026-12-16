import csv
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import Mock

import pyarrow as pa
import pyarrow.parquet as pq

from deepgreen.build import build, calendar, normalize, window_starts
from deepgreen.dataset import study, verify, windows
from deepgreen.download import BadSymbol, FIELDS, batches, collect, pages, ticker
from deepgreen.track import summary

QUERY = dict(start="2024-01-01", end="2024-12-31", feed="sip",
             adjustment="split", timeframe="1Day", asof="-")


class CollectorTests(unittest.TestCase):
    def test_tickers(self):
        self.assertEqual(ticker("XYZ_DELISTED"), "XYZ")
        self.assertEqual(ticker("BRK.B"), "BRK.B")
        self.assertIsNone(ticker("0029900E0"))

    def test_pages(self):
        client = Mock()
        client.get.side_effect = [BadSymbol("BAD"), {"bars": {"B": []}, "next_page_token": "p"},
                                  {"bars": {"C": []}, "next_page_token": None}]
        bad = []
        self.assertEqual(list(pages(client, QUERY, ["BAD", "B", "C"], bad)), [{"B": []}, {"C": []}])
        self.assertEqual(bad, ["BAD"])
        self.assertEqual(client.get.call_args.kwargs["page_token"], "p")
        self.assertEqual(client.get.call_args.kwargs["symbols"], "B,C")

    def test_interrupted_batch(self):
        client = Mock()
        client.get.return_value = {"bars": {}, "next_page_token": "loop"}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "part.parquet"
            with self.assertRaisesRegex(ValueError, "Repeated"):
                collect(client, QUERY, ["A"], path)
            self.assertFalse(path.exists())


class SnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sessions = calendar(QUERY)
        cls.rows = [dict(t=str(t.isoformat()), o=100, h=110, l=90, c=102, v=5, vw=101)
                    for t in cls.sessions.index[:132]]

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.snapshot = self.folder / "snapshot"
        info = dict(query=QUERY, assets=[dict(symbol=s) for s in ["A", "B", "SPY", "NONE"]])
        (self.folder / "universe.json").write_text(json.dumps(info))
        key, self.symbols = next(batches(info))
        self.path = self.folder / "batches" / f"{key}.parquet"
        self.path.parent.mkdir()

    def publish(self):
        client = Mock()
        client.get.return_value = dict(bars={"A": self.rows, "B": self.rows[:-1],
                                             "SPY": self.rows}, next_page_token=None)
        collect(client, QUERY, self.symbols, self.path)
        collect(client, QUERY, self.symbols, self.path)
        client.get.assert_called_once()
        return build(self.folder)

    def test_closed_sessions(self):
        self.publish()
        when = int(self.sessions.close_at.iloc[128])
        result = study(self.snapshot, decision_at=when, sectors={"A": "Other", "B": "Other"})
        json.dumps(result, allow_nan=False)
        self.assertEqual(len(result["benchmark_bars"]), 128)
        self.assertEqual(result["tickers"][0]["bars"][-1]["at"], self.sessions["at"].iloc[127])
        self.assertEqual(result["tickers"][0]["bars"][-1]["amount"], 505)
        self.assertEqual(self.sessions.loc["2024-11-29"].close_at.item(), 1732903200)

    def test_snapshot(self):
        m = self.publish()
        self.assertEqual(m, verify(self.snapshot))
        self.assertEqual(m["windows_128_3"], 5)
        self.assertEqual(m["no_bars"], 1)
        self.assertEqual(m["rows"], pq.read_metadata(self.snapshot / "ohlcv.parquet").num_rows)
        with (self.snapshot / "sessions.csv").open() as src:
            counts = list(csv.DictReader(src))
        self.assertEqual(len(counts), m["sessions"])
        self.assertEqual(sum(int(row["symbols"]) for row in counts), m["rows"])
        params, metrics = summary(m)
        self.assertEqual(params["dataset_sha256"], m["files"]["ohlcv.parquet"])
        self.assertNotIn("core_missing", params)
        self.assertTrue(all(type(n) is int for n in metrics.values()))
        with self.assertRaises(FileExistsError):
            build(self.folder)
        (self.snapshot / "coverage.csv").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "checksum"):
            verify(self.snapshot)

    def test_training_boundary(self):
        self.publish()
        train = list(windows(self.snapshot, start=date(2024, 1, 1),
                             end=self.sessions.session.iloc[130], symbols=["A"]))
        self.assertEqual(len(train), 1)
        self.assertEqual(train[0][1], self.sessions.session.iloc[127])
        self.assertEqual(train[0][2].shape, (128, 5))
        self.assertEqual(train[0][3].tolist(), [0, 0, 0])

    def test_reject_gaps_and_zero_volume(self):
        self.rows = [dict(r) for r in self.rows]
        self.rows[45]["v"] = 0
        self.rows[120]["h"] = 1
        m = self.publish()
        self.assertEqual(m["invalid"], 3)
        self.assertEqual(m["zero_volume"], 3)
        self.assertEqual(m["windows_128_3"], 0)
        self.assertEqual(list(windows(self.snapshot, start=date(2024, 1, 1), end=date(2024, 12, 31))), [])

    def test_no_partial_publish(self):
        with self.assertRaises(FileNotFoundError):
            build(self.folder)
        self.assertFalse(self.snapshot.exists())

    def test_missing_session_cannot_shorten_horizon(self):
        import numpy as np
        days = np.array([1, 2, 3, 5, 6, 7, 8])
        self.assertEqual(window_starts(days, np.ones(7), 4).tolist(), [3])

    def test_supplements_are_required_and_disjoint(self):
        collect(Mock(get=Mock(return_value=dict(bars={}, next_page_token=None))),
                QUERY, self.symbols, self.path)
        with self.assertRaises(FileNotFoundError):
            build(self.folder, supplement=True)
        for directory, sym in [("delistings", "OLD"), ("renames", "NEW")]:
            folder = self.folder / directory
            (folder / "batches").mkdir(parents=True)
            data = dict(query=QUERY, assets=[dict(symbol=sym)])
            (folder / "universe.json").write_text(json.dumps(data))
            key, symbols = next(batches(data))
            client = Mock()
            client.get.return_value = dict(bars={sym: self.rows}, next_page_token=None)
            collect(client, QUERY, symbols, folder / "batches" / f"{key}.parquet")
        m = build(self.folder, supplement=True)
        self.assertEqual(m["symbols"], 2)
        self.assertEqual(m["requested"], 6)
        self.assertEqual(m["no_bars"], 4)

    def test_duplicate_fails(self):
        table = pa.Table.from_pylist([dict(symbol="A", **self.rows[0])]*2, schema=pa.schema(FIELDS))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            normalize(table, self.sessions, "2026-01-01T00:00:00+00:00")


if __name__ == "__main__":
    unittest.main()
