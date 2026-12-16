"""Validate all frozen batches and publish one symbol-indexed Parquet snapshot."""
import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import exchange_calendars as xc
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .download import batches, ticker

SCHEMA = pa.schema([
    ("symbol", pa.string()), ("session", pa.date32()), ("session_index", pa.int32()),
    ("at", pa.int64()), ("close_at", pa.int64()), ("received_at", pa.int64()),
    *[(c, pa.float64()) for c in ("open", "high", "low", "close", "volume", "vwap", "amount")],
])
NAMES = dict(o="open", h="high", l="low", c="close", v="volume", vw="vwap")
CORE = Path(__file__).with_name("core.txt")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def calendar(query):
    start, end = pd.Timestamp(query["start"]), pd.Timestamp(query["end"])
    cal = xc.get_calendar("XNYS", start=start-pd.Timedelta(days=7), end=end+pd.Timedelta(days=7))
    closes = cal.closes.loc[start:end]
    if closes.empty:
        raise ValueError("No trading sessions")
    # Alpaca labels daily bars at midnight ET. A label is never a release timestamp.
    index = closes.index.tz_localize("America/New_York").tz_convert("UTC")
    return pd.DataFrame(dict(session=closes.index.date, session_index=np.arange(len(index)),
                             at=index.as_unit("s").asi8,
                             close_at=closes.array.as_unit("s").asi8), index=index)


def normalize(table, sessions, received):
    df = table.to_pandas().rename(columns=NAMES)
    times = pd.to_datetime(df.pop("t"), utc=True, errors="raise")
    df = df.join(sessions, on=times, validate="many_to_one")
    df["received_at"] = int(datetime.fromisoformat(received).timestamp())
    if df.symbol.isna().any() or df[df.session.notna()].duplicated(["symbol", "session"]).any():
        raise ValueError("Null symbol or duplicate symbol/session")
    values = df[["open", "high", "low", "close", "volume"]]
    valid = (df.session.notna() & np.isfinite(values).all(axis=1) & (df.low > 0)
             & (df.volume >= 0) & (df.low <= df.open) & (df.low <= df.close)
             & (df.high >= df.open) & (df.high >= df.close))
    df["vwap"] = df.vwap.where(np.isfinite(df.vwap) & (df.vwap >= 0))
    df["amount"] = df.vwap * df.volume
    rejected = df.loc[~valid, ["symbol"]].assign(timestamp=times[~valid])
    good = df.loc[valid, SCHEMA.names].sort_values(["symbol", "session_index"])
    return good, rejected


def window_starts(indices, volume, width):
    """Start offsets with a consecutive positive-volume bar on every session."""
    if len(indices) < width:
        return np.empty(0, dtype=np.int64)
    nontrading = np.r_[0, np.cumsum(volume == 0)]
    count = len(indices) - width + 1
    return np.flatnonzero((indices[width-1:] - indices[:count] == width-1)
                          & (nontrading[width:] == nontrading[:-width]))


def coverage(df, symbols, bad, rejected, identities):
    counts = Counter(bad.symbol)
    for sym in symbols:
        group = df.get(sym)
        n = 0 if group is None else len(group)
        row = dict(symbol=sym, rows=n, invalid=counts[sym], directory_entries=identities[sym],
                   status="ok" if n else "rejected" if sym in rejected else "no_valid_bars",
                   first=None, last=None, gaps=0, zero_volume=0, windows_128_3=0)
        if n:
            indices = group.session_index.to_numpy()
            volume = group.volume.to_numpy()
            # Full positive-volume context and three targets, no missing sessions.
            row.update(first=str(group.session.iloc[0]), last=str(group.session.iloc[-1]),
                       gaps=int(indices[-1]-indices[0]+1-n), zero_volume=int((volume == 0).sum()),
                       windows_128_3=len(window_starts(indices, volume, 131)))
        yield row


def sources(folder, supplement):
    directories = [folder]
    if supplement:
        directories.extend([folder / "delistings", folder / "renames"])
    seen = set()
    jobs, hashes, excluded = [], {}, []
    identities = Counter()
    for directory in directories:
        source = directory / "universe.json"
        info = json.loads(source.read_bytes())
        hashes[str(source.relative_to(folder))] = digest(source)
        if directory == folder:
            query = info["query"]
        if query != info["query"]:
            raise ValueError("Cannot mix feeds or query ranges")
        for item in info["assets"]:
            sym = ticker(item["symbol"])
            if not sym:
                excluded.append(item["symbol"])
            else:
                identities[sym] += 1
        for key, syms in batches(info):
            if seen.intersection(syms):
                raise ValueError("Overlapping source directories")
            seen.update(syms)
            path = directory / "batches" / f"{key}.parquet"
            if not path.is_file():
                raise FileNotFoundError(f"Incomplete download. Resume {directory} before publishing.")
            jobs.append((path, syms))
    return query, jobs, hashes, identities, excluded


def build(folder, supplement=False):
    query, jobs, hashes, identities, excluded = sources(folder, supplement)
    sessions = calendar(query)
    core = set(CORE.read_text().split())
    rows, invalid = [], []
    daily = sessions[["session", "session_index", "close_at"]].copy()
    counts = np.zeros(len(sessions), dtype=np.int64)
    positive = np.zeros_like(counts)
    schema = SCHEMA.with_metadata({"source": "Alpaca", "query": json.dumps(query, sort_keys=True),
                                   "calendar": "XNYS", "schema_version": "1"})
    output = folder / "snapshot"
    if output.exists():
        raise FileExistsError("Snapshot frozen. Use a new directory for a new version.")
    with TemporaryDirectory(dir=folder) as tmp:
        dest = Path(tmp) / "snapshot"
        dest.mkdir()
        target = dest / "ohlcv.parquet"
        with pq.ParquetWriter(target, schema, compression="zstd", use_dictionary=["symbol", "session"]) as out:
            for path, syms in jobs:
                table = pq.read_table(path)
                meta = table.schema.metadata
                rejected = json.loads(meta[b"rejected"])
                if len(table):
                    df, bad = normalize(table, sessions, meta[b"received"].decode())
                    if not set(table["symbol"].unique().to_pylist()) <= set(syms):
                        raise ValueError(f"Unexpected symbol in {path}")
                    if len(bad):
                        invalid.append(bad)
                    if len(df):
                        ix = df.session_index.to_numpy(dtype=np.int32)
                        counts += np.bincount(ix, minlength=len(sessions))
                        positive += np.bincount(ix[df.volume.to_numpy() > 0], minlength=len(sessions))
                        out.write_table(pa.Table.from_pandas(df, schema=schema, preserve_index=False))
                    groups = {sym: g for sym, g in df.groupby("symbol", sort=False)}
                else:
                    groups, bad = {}, pd.DataFrame(columns=["symbol"])
                rows.extend(coverage(groups, syms, bad, rejected, identities))
        stats = pd.DataFrame(rows)
        included = stats[stats.rows > 0]
        if included.empty or pq.read_metadata(target).num_rows != stats.rows.sum():
            raise ValueError("No valid rows or incorrect row count")
        stats.to_csv(dest / "coverage.csv", index=False)
        daily.assign(symbols=counts, positive_volume=positive).to_csv(dest / "sessions.csv", index=False)
        (dest / "excluded.json").write_text(json.dumps(excluded, indent=2))
        if invalid:
            pd.concat(invalid).to_csv(dest / "invalid.csv", index=False)
        manifest = dict(
            version=1, source="Alpaca", query=query, calendar="XNYS", sessions=len(sessions),
            created_at=datetime.now(timezone.utc).isoformat(), directories=hashes,
            files={f.name: digest(f) for f in sorted(dest.iterdir())},
            start=min(included["first"]), end=max(included["last"]),
            requested=len(stats), symbols=len(included), rows=int(stats.rows.sum()),
            no_bars=int((stats.status == "no_valid_bars").sum()),
            rejected=int((stats.status == "rejected").sum()), excluded_ids=len(excluded),
            invalid=int(stats.invalid.sum()), zero_volume=int(stats.zero_volume.sum()),
            multiple_entries=int((included.directory_entries > 1).sum()),
            windows_128_3=int(stats.windows_128_3.sum()),
            symbols_128_3=int((stats.windows_128_3 > 0).sum()),
            single_entry_windows=int(stats.loc[stats.directory_entries == 1, "windows_128_3"].sum()),
            core_symbols=len(core), core_missing=sorted(core-set(included.symbol)),
            point_in_time_verified=False,
        )
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True)+"\n")
        dest.rename(output)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--supplement", action="store_true")
    args = parser.parse_args()
    print(json.dumps(build(args.folder, args.supplement), indent=2))
