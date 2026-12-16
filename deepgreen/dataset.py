"""Exploratory readers for the revised, split-adjusted snapshot."""
from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .build import calendar, digest, window_starts

OHLCV = ["open", "high", "low", "close", "volume"]


def verify(snapshot):
    folder = Path(snapshot)
    manifest = json.loads((folder / "manifest.json").read_bytes())
    for root, key in ((folder, "files"), (folder.parent, "directories")):
        for name, expected in manifest[key].items():
            if digest(root / name) != expected:
                raise ValueError(f"Snapshot checksum mismatch for {name}")
    return manifest


def windows(snapshot, *, start: date, end: date, symbols=None, context=128, horizon=3):
    """Iterate symbol, origin date, OHLCV context, and future log returns within a fold.

    Both endpoints are inclusive. No input or label may cross either boundary.
    Only one Parquet row group needs to be held at a time.
    """
    if start > end or context < 1 or horizon < 1:
        raise ValueError("Invalid fold or window lengths")
    snapshot = Path(snapshot)
    coverage = pd.read_csv(snapshot / "coverage.csv", keep_default_na=False)
    allowed = set(coverage.loc[coverage.directory_entries == 1, "symbol"])
    if symbols is not None:
        allowed.intersection_update(symbols)
    width = context + horizon
    with pq.ParquetFile(snapshot / "ohlcv.parquet") as parquet:
        for i in range(parquet.num_row_groups):
            cols = ["symbol", "session", "session_index", *OHLCV]
            frame = parquet.read_row_group(i, columns=cols).to_pandas()
            keep = frame.symbol.isin(allowed) & frame.session.between(start, end)
            for symbol, bars in frame[keep].groupby("symbol", sort=False):
                x = bars[OHLCV].to_numpy()
                x.flags.writeable = False
                days = bars.session.to_numpy()
                ix = bars.session_index.to_numpy()
                for j in window_starts(ix, x[:, 4], width):
                    t = j + context
                    yield symbol, days[t-1], x[j:t], np.log(x[t:t+horizon, 3] / x[t-1, 3])


def study(snapshot, *, decision_at: int, sectors: dict[str, str], benchmark="SPY"):
    """Construct the Rust SignalStudyInput shape. No fabricated events or options."""
    snapshot = Path(snapshot)
    info = json.loads((snapshot / "manifest.json").read_bytes())
    schedule = calendar(info["query"])
    completed = schedule[schedule.close_at < decision_at]
    if len(completed) < 128 or len(sectors) < 2:
        raise ValueError("Need 128 closed sessions and at least two tickers")
    first, last = completed.session.iloc[[-128, -1]]
    names = sorted(set(sectors) | {benchmark})
    table = pq.read_table(snapshot / "ohlcv.parquet",
                          filters=[("symbol", "in", names), ("session", ">=", first),
                                   ("session", "<=", last), ("close_at", "<", decision_at)])
    grouped = table.to_pandas().groupby("symbol")
    result = {}
    for name in names:
        if name not in grouped.groups:
            raise ValueError(f"Missing bars for {name}")
        bars = grouped.get_group(name).sort_values("session")
        if len(bars) != 128 or (bars.volume <= 0).any():
            raise ValueError(f"Incomplete or zero-volume history for {name}")
        result[name] = bars[["at", *OHLCV, "amount"]].astype(object).where(
            lambda x: x.notna(), None).to_dict("records")
    return dict(as_of=decision_at, benchmark_bars=result[benchmark],
                tickers=[dict(ticker=s, sector=sector, bars=result[s]) for s, sector in sectors.items()])
