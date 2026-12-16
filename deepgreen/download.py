"""Read-only Alpaca collector. Each completed batch is an atomic checkpoint."""
import argparse
import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.parquet as pq
import requests
from dotenv import dotenv_values

NY = ZoneInfo("America/New_York")
BARS = "https://data.alpaca.markets/v2/stocks/bars"
ASSETS = "https://paper-api.alpaca.markets/v2/assets"
FIELDS = {"symbol": pa.string(), "t": pa.string(), **{
    k: pa.float64() for k in ("o", "h", "l", "c", "v", "vw")
}}
BATCH = 64


def credentials():
    values = dotenv_values(".env", interpolate=False)
    for kind in ("DATA", "PAPER"):
        prefix = f"DG_ALPACA_{kind}_"
        key, secret = [os.environ.get(prefix+k) or values.get(prefix+k) for k in ("KEY", "SECRET")]
        if key and secret:
            return {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
    raise ValueError("Missing Alpaca data credentials")


class Client:
    def __init__(self):
        self.headers = credentials()
        self.local = threading.local()
        self.lock = threading.Lock()
        self.next_call = 0.0

    def get(self, url, **params):
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
        for retry in range(8):
            with self.lock:
                time.sleep(max(0, self.next_call - time.monotonic()))
                self.next_call = time.monotonic() + 0.32
            try:
                r = self.local.session.get(url, params=params, headers=self.headers,
                                           timeout=(10, 90), allow_redirects=False)
                if r.status_code == 200:
                    return r.json()
                if r.status_code == 400 and url == BARS:
                    msg = r.json().get("message", "")
                    if not msg.startswith("invalid symbol: "):
                        raise RuntimeError("Invalid Alpaca request")
                    raise BadSymbol(msg.split(": ", 1)[1])
                if r.status_code < 500 and r.status_code != 429:
                    raise RuntimeError(f"Alpaca HTTP {r.status_code}")
                if r.status_code == 429:
                    time.sleep(30)
            except requests.RequestException:
                pass
            time.sleep(min(30, 2**retry))
        raise RuntimeError("Alpaca retries exhausted")


class BadSymbol(Exception):
    pass


def snapshot(client, folder, start, end, feed):
    path = folder / "universe.json"
    params = dict(start=str(start), end=str(end), feed=feed, adjustment="split",
                  timeframe="1Day", asof="-")
    if path.exists():
        info = json.loads(path.read_bytes())
        if params != info["query"]:
            raise ValueError("Use a new directory for a different snapshot")
        return info
    assets = []
    for status in ("active", "inactive"):
        records = client.get(ASSETS, asset_class="us_equity", status=status)
        if not records:
            raise ValueError(f"Empty {status} asset directory")
        assets.extend({k: item[k] for k in ("id", "symbol", "exchange", "status")} for item in records)
    info = dict(query=params, assets=assets, fetched_at=datetime.now(timezone.utc).isoformat())
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(info, sort_keys=True))
    tmp.replace(path)
    return info


def ticker(name):
    symbol = name.removesuffix("_DELISTED")
    return symbol if re.fullmatch(r"[A-Z][A-Z.\-]*", symbol) else None


def batches(info):
    syms = sorted({ticker(x["symbol"]) for x in info["assets"]} - {None})
    for i in range(0, len(syms), BATCH):
        symbols = syms[i:i+BATCH]
        name = hashlib.sha256(json.dumps([info["query"], symbols], sort_keys=True).encode()).hexdigest()
        yield name, symbols


def pages(client, params, symbols, rejected):
    token = None
    seen = set()
    while True:
        try:
            page = client.get(BARS, symbols=",".join(symbols), **params, sort="asc",
                              limit=10000, page_token=token)
        except BadSymbol as exc:
            invalid = str(exc)
            if token or invalid not in symbols:
                raise
            rejected.append(invalid)
            symbols = [s for s in symbols if s != invalid]
            if not symbols:
                return
            continue
        bars = page["bars"]
        if not isinstance(bars, dict) or not bars.keys() <= set(symbols):
            raise ValueError("Unexpected bars response")
        yield bars
        token = page["next_page_token"]
        if not token:
            return
        if token in seen:
            raise ValueError("Repeated Alpaca page token")
        seen.add(token)


def collect(client, params, symbols, path):
    if path.exists():
        return pq.read_metadata(path).num_rows
    rejected = []
    data = {k: [] for k in FIELDS}
    for page in pages(client, params, symbols, rejected):
        for sym, rows in page.items():
            data["symbol"].extend([sym]*len(rows))
            for k in list(FIELDS)[1:]:
                data[k].extend(row.get(k) for row in rows)
    if len(rejected) == len(symbols):
        raise ValueError("Whole batch rejected by provider")
    table = pa.table(data, schema=pa.schema(FIELDS)).replace_schema_metadata({
        "rejected": json.dumps(rejected), "received": datetime.now(timezone.utc).isoformat()
    })
    tmp = path.with_suffix(".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(path)
    return len(table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2016, 1, 1))
    today = datetime.now(NY).date()
    parser.add_argument("--end", type=date.fromisoformat)
    parser.add_argument("--feed", choices=["sip", "iex"], default="sip")
    parser.add_argument("--supplement", action="store_true", help="Include Massive delistings and Alpaca name changes")
    args = parser.parse_args()
    path = args.folder / "universe.json"
    end = args.end or (date.fromisoformat(json.loads(path.read_bytes())["query"]["end"])
                       if path.exists() else today - timedelta(days=1))
    if not args.start <= end < today:
        parser.error("Choose a date range ending before today in New York")
    client = Client()
    args.folder.mkdir(exist_ok=True, parents=True)
    info = snapshot(client, args.folder, args.start, end, args.feed)
    download(client, args.folder, info)
    if args.supplement:
        from . import delistings, renames
        for module, name in [(delistings, "delistings"), (renames, "renames")]:
            module.discover(args.folder)
            folder = args.folder / name
            extra = json.loads((folder / "universe.json").read_bytes())
            if extra["query"] != info["query"]:
                raise ValueError("Mismatched supplement query")
            download(client, folder, extra)


def download(client, folder, info):
    cache = folder / "batches"
    cache.mkdir(exist_ok=True)
    print(info["query"], len(info["assets"]), "assets", flush=True)
    rows = errors = 0
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = {pool.submit(collect, client, info["query"], syms, cache/f"{key}.parquet"): key
                for key, syms in batches(info)}
        for i, job in enumerate(as_completed(jobs), 1):
            try:
                rows += job.result()
            except Exception as exc:
                print("Failed batch", jobs[job], type(exc).__name__, str(exc)[:100], flush=True)
                errors += 1
            if i % 10 == 0 or i == len(jobs):
                print(datetime.now(NY).strftime("%H:%M:%S"), i, "/", len(jobs), rows, "rows", flush=True)
    if errors:
        raise SystemExit(f"{errors} missing batches. Rerun to resume.")


if __name__ == "__main__":
    main()
