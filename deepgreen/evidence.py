"""Cache the historical reference evidence separately from the frozen bar file."""
import argparse
import csv
import json
from pathlib import Path
import time

from .delistings import fetch
from .download import Client
from .renames import ACTIONS

TYPES = ("forward_split,reverse_split,unit_split,cash_merger,stock_merger,"
         "stock_and_cash_merger,worthless_removal,name_change")


def dates(snapshot):
    with (snapshot / "sessions.csv").open() as src:
        days = [r["session"] for r in csv.DictReader(src)]
    return days


def annual(days):
    return [d for i, d in enumerate(days) if not i or days[i-1][:4] != d[:4]]


def collect(folder, source):
    days = dates(folder / "snapshot")
    cache = folder / "evidence"
    if source == "issuers":
        for day in annual(days):
            directory = cache / day
            directory.mkdir(parents=True, exist_ok=True)
            count = sum(1 for _ in fetch(directory, asof=day))
            if not count:
                raise ValueError(f"Empty directory for {day}")
            print(day, count, flush=True)
        return
    path = cache / "actions"
    path.mkdir(parents=True, exist_ok=True)
    client = Client()
    seen = set()
    token = None
    while True:
        file = path / f"{len(seen):04}.json"
        if not file.exists():
            page = client.get(ACTIONS, types=TYPES, start=days[0], end=days[-1],
                              page_token=token, limit=1000)
            page["received_at"] = int(time.time())
            tmp = file.with_suffix(".tmp")
            tmp.write_text(json.dumps(page))
            tmp.replace(file)
        page = json.loads(file.read_bytes())
        token = page["next_page_token"]
        if not token:
            print(len(seen)+1, "pages")
            return
        if token in seen:
            raise ValueError("Repeated action cursor")
        seen.add(token)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("source", choices=["issuers", "actions"])
    args = parser.parse_args()
    collect(args.folder, args.source)
