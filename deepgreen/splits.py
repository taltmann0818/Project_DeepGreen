"""Session-based outer folds. Rust's internal calendar-day diagnostics remain unchanged."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .build import digest
from .dataset import OHLCV, verify
from .point_in_time import Panel, blocked
from .track import REVISION


def fold(days, name, start, validation, test, stop, purge=5, embargo=10, horizon=3):
    """Partition by origin. Reserve the tail of the left block and head of the right."""
    if min(purge, embargo) < 0 or horizon < 1 or not 0 <= start < validation < test < stop <= len(days):
        raise ValueError("Invalid boundaries")
    blocks = {}
    for role, lo, hi in (("train", start, validation), ("validation", validation, test),
                         ("test", test, stop)):
        first = lo + (embargo if role != "train" else 0)
        last = hi - 1 - max(purge, horizon)
        if first > last:
            raise ValueError("Insufficient sessions after purging")
        blocks[role] = dict(first=first, last=last, start=days[first], end=days[last],
                            label_deadline=days[hi-1], stop=hi)
    return dict(name=name, blocks=blocks, purge=purge, embargo=embargo, horizon=horizon)


def schedules(days):
    if days != sorted(set(days)):
        raise ValueError("Expected unique, sorted exchange sessions")
    # Fixed outer partitions for the 2016–2026 SIP research snapshot.
    def year(y):
        return next(i for i, d in enumerate(days) if d.startswith(str(y)+"-"))
    boundary = year(2021)
    lock = len(days)-126
    folds = [fold(days, "pretrain", 0, year(2019), year(2020), boundary),
             fold(days, "rl", boundary+10, year(2024), year(2025), lock-10)]
    # Development checkpoints must never see the 2024 validation or 2025+ test.
    for i, test in enumerate(range(year(2024)-3*126, year(2024), 126)):
        folds.append(fold(days, f"rl_dev_{i+1}", boundary+10, test-126, test, test+126))
    # Study-specific expanding development folds. No evaluation reaches the vault.
    for study, train, gap in (("tft", 504, 5), ("credit", 252, 3)):
        for i in range(3):
            split = train + i*63
            # Keep 63 eligible validation and test origins after gaps and label purge.
            folds.append(fold(days, f"{study}_{i+1}", 0, split+3, split+69+gap,
                              split+135+2*gap, purge=3, embargo=gap))
    if any(f["blocks"]["test"]["stop"] > lock for f in folds):
        raise ValueError("Fold overlaps final vault")
    return dict(folds={f["name"]: f for f in folds},
                locked=dict(start=days[lock], end=days[-1], sessions=126, first=lock))


def assignments(days, schedule):
    """Materialize origin assignments once per date, shared by all securities."""
    rows = []
    for name, f in schedule["folds"].items():
        b = f["blocks"]
        for i, day in enumerate(days):
            if i >= schedule["locked"]["first"]:
                role = "locked"
            elif name == "rl" and (b["test"]["stop"] <= i or
                                   b["train"]["first"]-f["embargo"] <= i < b["train"]["first"]):
                role = "embargo"
            elif i < b["train"]["first"] or i >= b["test"]["stop"]:
                role = "outside"
            else:
                key = next(k for k in ("train", "validation", "test") if i < b[k]["stop"])
                role = "embargo" if i < b[key]["first"] else "purge" if i > b[key]["last"] else key
            rows.append((name, day, i, role))
    return pd.DataFrame(rows, columns=["fold", "session", "session_index", "role"])


def train_mask(at, label_known, matter_ids, reserved, cutoff):
    """Extra purge for delayed labels and matters shared with evaluation dates."""
    return label_known is not None and at < label_known < cutoff and set(matter_ids).isdisjoint(reserved)


@dataclass(frozen=True)
class Example:
    ticker: str
    issuer: str
    at: int
    bars: np.ndarray
    label_known: int | None
    log_returns: np.ndarray | None


def load(folder, *, reconstructed=False):
    folder = Path(folder)
    data = verify(folder/"snapshot")
    path = folder/"panel"
    manifest = json.loads((path/"manifest.json").read_bytes())
    if manifest["dataset_sha256"] != data["files"]["ohlcv.parquet"] or manifest["rust_revision"] != REVISION:
        raise ValueError("Wrong snapshot or Rust revision")
    for f, sha in manifest["files"].items():
        if digest(path/f) != sha:
            raise ValueError(f"Changed panel file {f}")
    return (Panel(json.loads((path/"reference.json").read_bytes()), reconstructed=reconstructed),
            json.loads((path/"splits.json").read_bytes()))


def examples(folder, panel, schedule, fold_name, role, *, symbols=None, context=128,
             matters=None, reserved=(), release_test=False):
    """Generate features at t. Unavailable outcomes stay missing on evaluation dates.

    This daily worker decides one minute after the scheduled close. Validation
    and test may read past context, but never fit on it. Only train returns labels
    filtered by matter overlap. Pass date-keyed matter IDs and the held-out union.
    """
    f = schedule["folds"][fold_name]
    block = f["blocks"][role]
    horizon = f["horizon"]
    if context < 1 or block["stop"] > schedule["locked"]["first"]:
        raise ValueError("Invalid context or vault access")
    if role == "test" and fold_name in {"pretrain", "rl"} and not release_test:
        raise ValueError("Outer test sealed. Require an approved release before release_test=True")
    path = Path(folder)/"snapshot"
    sessions = pd.read_csv(path/"sessions.csv")
    closes = sessions.close_at.to_numpy()
    cutoff = int(closes[block["stop"]-1])+61
    first, last = block["first"], block["last"]
    allowed = set(panel.maps)
    if symbols is not None:
        allowed.intersection_update(symbols)
    if not allowed:
        return
    filters = [("session_index", ">=", max(f["blocks"]["train"]["first"], first-context+1)),
               ("session_index", "<=", min(last+horizon, block["stop"]-1))]
    if symbols is not None:
        filters.append(("symbol", "in", sorted(allowed)))
    import pyarrow.dataset as ds
    dataset = ds.dataset(path/"ohlcv.parquet", format="parquet")
    # The snapshot writer keeps a symbol in a single row group. Read whole
    # groups to avoid dropping windows at arbitrary Arrow batch boundaries.
    predicate = pq.filters_to_expression(filters)
    for fragment in dataset.get_fragments():
        for rg in fragment.split_by_row_group(filter=predicate):
            frame = rg.to_table(filter=predicate).to_pandas()
            for ticker, bars in frame[frame.symbol.isin(allowed)].groupby("symbol", sort=False):
                yield from series(bars, panel, ticker, closes, context, horizon, first, last,
                                  role, cutoff, matters or {}, reserved)


def series(bars, panel, ticker, closes, context, horizon, first, last, role, cutoff, matters, reserved):
    x = bars[OHLCV].to_numpy()
    indices = bars.session_index.to_numpy()
    receipts = bars.received_at.to_numpy()
    x.flags.writeable = False
    bad = np.r_[0, np.cumsum(x[:, 4] <= 0)]
    for i in range(context-1, len(x)):
        day = int(indices[i])
        if day < first or day > last or day+horizon >= len(closes):
            continue
        j = i-context+1
        if day-indices[j] != context-1 or bad[i+1] != bad[j]:
            continue
        at, exit_at = int(closes[day])+60, int(closes[day+horizon])
        if not panel.reconstructed and receipts[j:i+1].max() > at:
            continue
        m = panel.lookup(ticker, at)
        if m is None:
            continue
        issuer = m["issuer_id"]
        actions = panel.events[ticker] + panel.events[issuer]
        if blocked(actions, issuer, ticker, at, exit_at):
            continue
        # Require continuous identified security coverage over the context.
        cursor = int(closes[indices[j]])+60
        while cursor <= at:
            prev = panel.lookup(ticker, cursor)
            if not prev or (prev["issuer_id"], prev["security_id"]) != (issuer, m["security_id"]):
                break
            cursor = prev["effective_to"] or at+1
        if cursor <= at or any(int(closes[indices[j]]) <= a["effective_at"] <= at
                               and a["known_at"] <= at for a in actions):
            continue
        y = known = None
        k = i+horizon
        if k < len(x) and indices[k]-day == horizon and bad[k+1] == bad[i+1]:
            available = exit_at+60 if panel.reconstructed else max(exit_at, int(receipts[i+1:k+1].max()))
            final = panel.lookup(ticker, exit_at+60)
            if (available < cutoff and final and final["issuer_id"] == issuer
                    and final["security_id"] == m["security_id"]
                    and not any(at < a["effective_at"] <= exit_at and a["known_at"] < cutoff
                                for a in actions)):
                known = available
                y = np.log(x[i+1:k+1, 3] / x[i, 3])
        if role == "train" and not train_mask(at, known, matters.get((issuer, at), ()), reserved, cutoff):
            continue
        yield Example(ticker, issuer, at, x[j:i+1], known, y)
