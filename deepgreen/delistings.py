"""Supplement the Alpaca asset directory with US stock symbols from Massive."""
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import requests
from dotenv import dotenv_values

from .download import ticker

URL = "https://api.massive.com/v3/reference/tickers"


def fetch(folder, *, asof=None):
    token = os.getenv("DG_MASSIVE_API_KEY") or dotenv_values(".env", interpolate=False).get("DG_MASSIVE_API_KEY")
    if not token:
        raise ValueError("Missing DG_MASSIVE_API_KEY")
    params = {"active": "false", "market": "stocks", "limit": 1000}
    fields = ("ticker", "delisted_utc", "primary_exchange", "composite_figi")
    if asof:
        params.update(active="true", date=asof, type="CS")
        fields += ("cik", "share_class_figi", "last_updated_utc")
    seen = set()
    while True:
        path = folder / f"page-{len(seen):04}.json"
        if path.exists():
            page = json.loads(path.read_bytes())
        else:
            for retry in range(6):
                try:
                    resp = requests.get(URL, params=params, timeout=45, allow_redirects=False,
                                        headers={"Authorization": "Bearer " + token})
                    if resp.status_code == 200:
                        break
                    if resp.status_code < 500 and resp.status_code != 429:
                        raise RuntimeError(f"Massive HTTP {resp.status_code}")
                except requests.RequestException:
                    pass
                time.sleep(61)
            else:
                raise RuntimeError("Massive retries exhausted")
            obj = resp.json()
            cursor = None
            if obj.get("next_url"):
                cursor = parse_qs(urlsplit(obj["next_url"]).query)["cursor"][0]
            page = dict(cursor=cursor, received_at=int(time.time()), assets=[
                {k: item.get(k) for k in fields}
                for item in obj["results"] if item["locale"] == "us"
            ])
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(page))
            tmp.replace(path)
            print(path.name, len(page["assets"]), flush=True)
        yield from page["assets"]
        cursor = page["cursor"]
        if not cursor:
            return
        if cursor in seen:
            raise ValueError("Repeated Massive cursor")
        seen.add(cursor)
        params = {"cursor": cursor}


def discover(folder):
    info = json.loads((folder / "universe.json").read_bytes())
    known = {ticker(x["symbol"]) for x in info["assets"]}
    cache = folder / "delistings"
    cache.mkdir(exist_ok=True)
    target = cache / "universe.json"
    if target.exists():
        return
    extra = []
    for item in fetch(cache):
        if item["delisted_utc"] and item["delisted_utc"][:10] < info["query"]["start"]:
            continue
        if item["ticker"] not in known:
            extra.append(dict(symbol=item["ticker"], **item))
    core = set(Path(__file__).with_name("core.txt").read_text().split())
    for symbol in sorted(core - known - {x["symbol"] for x in extra}):
        extra.append(dict(symbol=symbol, source="DeepGreen core"))
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(query=info["query"], assets=extra,
                                   fetched_at=datetime.now(timezone.utc).isoformat())))
    tmp.replace(target)
    print(len(extra), "additional listings")
