"""Frozen TFT controls and the local wide-study trial ledger."""
from contextlib import contextmanager
import json
from pathlib import Path
import time
import numpy as np
import onnxruntime as ort

from .wide_data import BASE, MODEL, OUT, ARMS, log, BINARY, digest
from .tft_data import baseline, prices
from .tft_verify import rust_date


def entries():
    return [json.loads(s) for s in (OUT/"ledger.jsonl").read_text().splitlines()]


def checked(file,sha):
    if digest(file)!=sha:
        raise ValueError(f"Changed {file}")


@contextmanager
def trial(arm,worker,extra=None):
    before = [e for e in entries() if e.get("phase")=="trial" and e["status"]=="started"]
    if len(before)>=12 or arm not in ARMS:
        raise ValueError("Study cap")
    if any(e.get("arm")==arm and e.get("status")=="finished" for e in entries()):
        raise FileExistsError("Arm complete")
    attempts=sum(r["arm"]==arm for r in before)
    folder=OUT/(arm if not attempts else f"{arm}-retry{attempts}")
    folder.mkdir(exist_ok=False)
    files = [Path(worker),Path(__file__),OUT/"inputs.json",Path("deepgreen/tft_train.py"),
             Path("deepgreen/tft_model.py"),*(extra or [])]
    hashes={p.name:digest(p) for p in files}
    settings=dict(phase="trial",arm=arm,seed=None if arm.startswith("V3") else 17,
                  run_id=folder.name,trial_count=len(before)+1,remaining=11-len(before),hashes=hashes)
    log(**settings,status="started")
    started=time.monotonic()
    info=dict(curves=[],epoch=None)
    try:
        yield folder,info
        info["seconds"]=time.monotonic()-started
        (folder/"metrics.json").write_text(json.dumps(info,allow_nan=False,indent=2))
        hashes.update({p.name:digest(p) for p in folder.iterdir() if p.is_file()})
        log(**settings,status="finished",failure=None,epoch=info["epoch"],seconds=info["seconds"])
        print(arm,info["epoch"],round(info["seconds"],1),"seconds",flush=True)
    except BaseException as exc:
        log(**settings,status="failed",failure=repr(exc),seconds=time.monotonic()-started)
        raise


def location(arm):
    e=next(e for e in entries() if e.get("phase")=="trial" and e["arm"]==arm and e["status"]=="finished")
    path=OUT/e["run_id"]
    for file in path.iterdir():
        if file.name in e["hashes"]:
            checked(file,e["hashes"][file.name])
    return path


def read_test(path):
    with np.load(path) as a:
        keep=a["day"]>=1896
        return dict(x=a["test_x"],**{k:a[k][keep] for k in ["day","ticker","scale","close"]})


