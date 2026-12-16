"""Discover historical trading symbols without splicing price histories."""
from datetime import datetime, timezone
import json

from .download import Client, ticker

ACTIONS = "https://data.alpaca.markets/v1/corporate-actions"


def names(client, query):
    token = None
    seen = set()
    while True:
        page = client.get(ACTIONS, types="name_change", start=query["start"], end=query["end"],
                          limit=1000, page_token=token)
        for event in page["corporate_actions"].get("name_changes", []):
            yield {k: event[k] for k in ("old_symbol", "new_symbol", "process_date")}
        token = page["next_page_token"]
        if not token:
            return
        if token in seen:
            raise ValueError("Repeated name-change cursor")
        seen.add(token)


def discover(folder):
    target = folder / "renames" / "universe.json"
    if target.exists():
        return
    known = set()
    for directory in (folder, folder / "delistings"):
        info = json.loads((directory / "universe.json").read_bytes())
        known.update(ticker(x["symbol"]) for x in info["assets"])
    events = list(names(Client(), info["query"]))
    candidates = {event[key] for event in events for key in ("old_symbol", "new_symbol")}
    extra = [dict(symbol=s) for s in sorted(candidates) if ticker(s) not in known]
    target.parent.mkdir(exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(query=info["query"], assets=extra, name_changes=events,
                                   fetched_at=datetime.now(timezone.utc).isoformat())))
    tmp.replace(target)
    print(len(events), "name changes,", len(extra), "additional symbols")
