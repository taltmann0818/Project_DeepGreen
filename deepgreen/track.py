"""Record one dataset version in W&B without uploading any provider records."""
import argparse
import os
from pathlib import Path

from Research.wandb_backtest import configure_wandb
from .dataset import verify

REVISION = "dc529b2818ca656d7f9eb5f88dfd3a44aa847e1b"


def summary(manifest):
    params = {
        "rust_revision": REVISION, "dataset_sha256": manifest["files"]["ohlcv.parquet"],
        "schema_version": manifest["version"], "feed": manifest["query"]["feed"],
        "adjustment": manifest["query"]["adjustment"], "calendar": manifest["calendar"],
        "start": manifest["start"], "end": manifest["end"],
        "point_in_time_verified": manifest["point_in_time_verified"],
    }
    keys = ("rows", "symbols", "sessions", "requested", "no_bars", "rejected", "invalid",
            "excluded_ids", "zero_volume", "multiple_entries", "symbols_128_3", "windows_128_3",
            "single_entry_windows")
    metrics = {f"dataset/{k}": int(manifest[k]) for k in keys}
    metrics["dataset/core_missing_count"] = len(manifest["core_missing"])
    return params, metrics


def track(folder, online):
    params, metrics = summary(verify(folder))
    if not online:
        os.environ["WANDB_MODE"] = "offline"
    target = configure_wandb(".env")
    import wandb
    with wandb.init(**target, job_type="data-audit", group="ohlcv",
                    name=f'{params["feed"]}-{params["end"]}-{params["dataset_sha256"][:8]}',
                    config=params, save_code=False,
                    settings=wandb.Settings(disable_git=True, console="off")) as run:
        run.log(metrics)
        print(run.url or run.id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--online", action="store_true")
    args = parser.parse_args()
    track(args.snapshot, args.online)
