"""Dated issuer evidence and Rust-compatible action records.

Strict clocks use actual archive receipt. Reconstructed clocks are explicitly
opt-in and cannot establish historical availability.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import pandas as pd

from .build import digest
from .dataset import verify
from .download import NY
from .evidence import dates, annual
from .track import REVISION

BLOCK = {"split", "delisting", "adjusted_option", "merger"}


def midnight(day, offset=0):
    dt = datetime.fromisoformat(day[:10]).replace(tzinfo=NY)
    return int((dt + timedelta(days=offset)).timestamp())


def valid(symbol):
    return isinstance(symbol, str) and bool(re.fullmatch(r"[A-Z][A-Z.-]{0,11}", symbol))


def resolve(rows, key, at):
    """Same half-open clock as resolve_issuer_at, rejecting ambiguous identities."""
    matches = [m for m in rows if key in (m["ticker"], m["issuer_id"])
               and m["known_at"] <= at and m["effective_from"] <= at
               and (m["effective_to"] is None or at < m["effective_to"])]
    return matches[0] if len(matches) == 1 else None


def blocked(actions, issuer, ticker, at, target):
    return any(a["issuer_or_ticker"] in (issuer, ticker) and a["kind"] in BLOCK
               and (a["known_at"] if a.get("known_at") is not None else a["effective_at"]) <= at
               and at - 86400 <= a["effective_at"] <= target for a in actions)


def complete_pages(directory, cursor):
    files = sorted(directory.glob("page-*.json" if cursor == "cursor" else "[0-9]*.json"))
    if not files:
        raise ValueError(f"No evidence in {directory}")
    for i, path in enumerate(files):
        page = json.loads(path.read_bytes())
        if int(path.stem.split("-")[-1]) != i or bool(page[cursor]) != (i < len(files)-1):
            raise ValueError(f"Incomplete reference evidence in {directory}")
        yield page


def mapping_rows(cache, days, issues):
    starts = annual(days)
    bounds = [midnight(d, 1) for d in starts] + [midnight(days[-1], 1)]
    for i, day in enumerate(starts):
        entries = [(a, page["received_at"]) for page in complete_pages(cache/day, "cursor")
                   for a in page["assets"]]
        tickers = Counter(a["ticker"] for a, _ in entries)
        issuers = Counter(a["cik"] for a, _ in entries)
        for a, receipt in entries:
            s, cik, figi = a["ticker"], a["cik"], a["composite_figi"]
            if not valid(s) or not cik or not cik.isdigit() or not figi:
                issues["missing_id_or_invalid_ticker"] += 1
                continue
            if tickers[s] != 1 or issuers[cik] != 1:
                # Rust resolves issuer IDs by first match. Never pick a share class by order.
                issues["ambiguous_listing"] += 1
                continue
            updated = a.get("last_updated_utc")
            revised = int(datetime.fromisoformat(updated).timestamp()) if updated else 0
            yield dict(issuer_id="CIK-"+cik.zfill(10), cik=cik.zfill(10), ticker=s,
                       security_id=figi, effective_from=bounds[i], effective_to=bounds[i+1],
                       known_at=max(receipt, revised), mapping_source=f"Massive CS {day}",
                       proxy_at=bounds[i], received_at=receipt, revised_at=revised or None)


def actions(folder, issues):
    for page in complete_pages(folder/"evidence"/"actions", "next_page_token"):
        for family, records in page["corporate_actions"].items():
            for a in records:
                factor = None
                if family == "name_changes":
                    kind, names = "rename", [a["old_symbol"], a["new_symbol"]]
                elif family.endswith("_mergers"):
                    kind, names = "merger", [a["acquiree_symbol"]]
                elif family == "unit_splits":
                    kind, names = "split", [a["old_symbol"]]
                elif family in ("forward_splits", "reverse_splits"):
                    kind, names = "split", [a["symbol"]]
                    if a.get("old_rate") and a.get("new_rate"):
                        factor = a["new_rate"]/a["old_rate"]
                elif family == "worthless_removals":
                    # Removal processing is evidence of a break, not a listing date.
                    kind, names = "removal", [a["symbol"]]
                else:
                    raise ValueError(f"Unrecognized corporate action {family}")
                day = a.get("ex_date") or a.get("effective_date") or a["process_date"]
                for name in sorted(set(names)):
                    if not valid(name):
                        issues["unsupported_action_symbol"] += 1
                        continue
                    yield dict(issuer_or_ticker=name, kind=kind, factor=factor,
                               effective_at=midnight(day), known_at=page["received_at"],
                               proxy_at=midnight(a["process_date"], 1), note=family+" "+a["id"])
    # Read all listing pages, including symbols also present in Alpaca's directory.
    fallback = int(datetime.fromisoformat(_delisting_receipt(folder)).timestamp())
    for page in complete_pages(folder/"delistings", "cursor"):
        for a in page["assets"]:
            when = a["delisted_utc"]
            if when and valid(a["ticker"]):
                at = int(datetime.fromisoformat(when).timestamp())
                yield dict(issuer_or_ticker=a["ticker"], kind="delisting", effective_at=at,
                           known_at=page.get("received_at", fallback),
                           proxy_at=midnight(when, 1), note="Massive inactive directory")


def _delisting_receipt(folder):
    return json.loads((folder/"delistings"/"universe.json").read_bytes())["fetched_at"]


def rust_rows(rows, reconstructed=False):
    for row in rows:
        fields = {k: v for k, v in row.items() if k not in {"proxy_at", "received_at", "revised_at"}}
        if reconstructed:
            fields["known_at"] = row["proxy_at"]
            key = "mapping_source" if "ticker" in fields else "note"
            fields[key] = "EXPLORATORY " + fields[key]
        yield fields


class Panel:
    def __init__(self, reference, *, reconstructed=False):
        self.reconstructed = reconstructed
        self.maps = defaultdict(list)
        self.events = defaultdict(list)
        for m in rust_rows(reference["issuer_map"], reconstructed):
            self.maps[m["ticker"]].append(m)
        for a in rust_rows(reference["corporate_actions"], reconstructed):
            self.events[a["issuer_or_ticker"]].append(a)

    def lookup(self, ticker, at):
        m = resolve(self.maps[ticker], ticker, at)
        if not m:
            return None
        # Terminate a stale annual observation once a break becomes known.
        for a in self.events[ticker]:
            if a["kind"] in {"rename", "merger", "removal", "delisting"} and (
                m["effective_from"] <= a["effective_at"] <= at and a["known_at"] <= at
            ):
                return None
        return m

    def rust(self, symbols):
        maps = [row for s in sorted(symbols) for row in self.maps[s]]
        keys = set(symbols) | {m["issuer_id"] for m in maps}
        acts = [a for key in sorted(keys) for a in self.events[key] if a["kind"] in BLOCK]
        return dict(issuer_map=maps, corporate_actions=acts)


def build(folder):
    from .splits import schedules, assignments
    snapshot = folder/"snapshot"
    manifest = verify(snapshot)
    days = dates(snapshot)
    issues = Counter()
    maps = list(mapping_rows(folder/"evidence", days, issues))
    acts = list(actions(folder, issues))
    acts = [a for a in acts if midnight(days[0]) <= a["effective_at"] < midnight(days[-1], 1)]
    if not maps or not acts:
        raise ValueError("Empty reference panel")
    result = folder/"panel"
    with TemporaryDirectory(dir=folder) as temp:
        path = Path(temp)/"panel"
        path.mkdir()
        schedule = schedules(days)
        assignments(days, schedule).to_parquet(path/"assignments.parquet", index=False)
        coverage = pd.read_csv(snapshot/"coverage.csv", keep_default_na=False)
        history = set(coverage.loc[coverage.rows > 0, "symbol"])
        frame = pd.DataFrame(maps)
        frame["observed_any_bar"] = frame.ticker.isin(history)
        frame["known_before_expiry"] = frame.known_at < frame.effective_to
        frame.groupby("mapping_source").agg(
            mapped=("ticker", "size"), symbols_with_any_history=("observed_any_bar", "sum"),
            strict_candidates=("known_before_expiry", "sum")
        ).to_csv(path/"coverage.csv")
        for filename, obj in [("reference", dict(issuer_map=maps, corporate_actions=acts)),
                              ("splits", schedule)]:
            (path/f"{filename}.json").write_text(json.dumps(obj, sort_keys=True,
                                                            indent=2 if filename=="splits" else None))
        summary = dict(rust_revision=REVISION, dataset_sha256=manifest["files"]["ohlcv.parquet"],
                       issuer_intervals=len(maps), issuers=len({m["issuer_id"] for m in maps}),
                       actions=Counter(a["kind"] for a in acts), exclusions=issues,
                       point_in_time_verified=False, files={p.name:digest(p) for p in path.iterdir()})
        (path/"manifest.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
        path.rename(result)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    build(parser.parse_args().folder)
