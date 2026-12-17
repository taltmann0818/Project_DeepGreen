"""Seed 29 inference correction. Keep the original checkpoint, evaluation and ledgers intact."""
import json
from pathlib import Path
import secrets
import shutil
import time

import numpy as np
import torch

from . import ng_replay as replay
from .build import digest
from .h3_data import read, OUT as H3
from .ng_audit import check_model
from .ng_data import DESIGN, OUT, events, fetch_cftc, log, verify_inputs
from .ng_models import CombinedNextGenNet
from .ng_train import export_and_predict, load_day, load_stats, model_args, val_score_from_preds
from .wide_control import checked

ROOT = OUT / "ordered-v1"
ARM = "NextGen"
SOURCE = OUT / ARM
DEST = ROOT / ARM
ORIGINAL = "dad3ce6115174d9dcb35a267b4902734f8c624df18030f2fba5fca4e9b25d0ef"


def ordered(q):
    """Project outwards from the median at each horizon. Preserve valid bands."""
    lo2, lo1, lo, mid, hi, hi1, hi2 = q.unbind(-1)
    lo, hi = torch.minimum(lo, mid), torch.maximum(hi, mid)
    lo1, hi1 = torch.minimum(lo1, lo), torch.maximum(hi1, hi)
    return torch.stack((torch.minimum(lo2, lo1), lo1, lo, mid, hi, hi1, torch.maximum(hi2, hi1)), -1)


class OrderedNextGen(CombinedNextGenNet):
    def forward_with_aux(self, x, static, sigma20, regime, cftc):
        q, balance = super().forward_with_aux(x, static, sigma20, regime, cftc)
        return ordered(q), balance


def corrected_model(arm):
    assert arm == ARM
    return OrderedNextGen(**read(OUT/"nextgen_spec.json")["flags"])


def write(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def preflight():
    checked(OUT/"evaluation.json", ORIGINAL)
    for name, h in read(OUT/"evaluation.json").items():
        checked(Path(name), h)
    old = next(e for e in events() if e["phase"]=="publication_complete" and e["evaluation"]==ORIGINAL)
    checked(ROOT/"original.pdf",old["pdf_sha256"])
    checked(ROOT/"original-report.json",old["report_sha256"])
    info = read(OUT/"inputs.json")
    checked(DESIGN,info["design"])
    checked(OUT/"nextgen_spec.json",next(e["spec"] for e in events() if e["phase"]=="audit"))
    checked(OUT/"cftc_043602.json",info["cftc_json"])
    checked(OUT/"cftc_features.npy",info["cftc_features"])
    h3 = verify_inputs()
    for t,h in h3["cache"].items():
        checked(H3/"cache"/f"{t}.npz",h)
    meta = read(SOURCE/"metrics.json")
    assert meta["seed"] == 29 and meta["best_epoch"] == 3
    checked(SOURCE/"best.pt",meta["checkpoint"])
    assert len(info["val_days"]) == 118 and len(info["test_days"]) == 238
    return info, meta


def compare(raw, fixed):
    assert np.isfinite(fixed).all() and (np.diff(fixed,axis=-1)>=0).all()
    crossed = (np.diff(raw,axis=-1)<0).any((1,2))
    np.testing.assert_array_equal(raw[~crossed],fixed[~crossed])
    np.testing.assert_array_equal(raw[:,:,3],fixed[:,:,3])
    np.testing.assert_array_equal(ordered(torch.from_numpy(raw)).numpy(),fixed)
    return int(crossed.sum())


@torch.no_grad()
def validate(model,info,stats):
    days, predictions = [], []
    count = 0
    for t in info["val_days"]:
        day = load_day(t,info,stats,arcsinh=True)
        args = model_args(ARM,day)
        raw,_ = CombinedNextGenNet.forward_with_aux(model,*args)
        fixed = ordered(raw)
        count += compare(raw.numpy(),fixed.numpy())
        days.append(day)
        predictions.append(fixed)
    result = dict(total=sum(map(len,predictions)),crossed=0,corrected=count)
    assert result["total"] == 427018 and count == 51
    return result,val_score_from_preds(predictions,days)


def run(info,meta,rec):
    torch.set_num_threads(2)
    start = time.monotonic()
    stats = load_stats(info)
    for file in ("best.pt","curves.jsonl"):
        shutil.copyfile(SOURCE/file,DEST/file)
    model = corrected_model(ARM)
    model.load_state_dict(torch.load(DEST/"best.pt",weights_only=True))
    model.eval()
    val,best = validate(model,info,stats)
    assert best["pinball"] <= 1.05*meta["start_val"]["pinball"]
    print("Validation",val,best,flush=True)
    meta["best_val"].update(best)
    spec = read(OUT/"nextgen_spec.json")["flags"]
    meta.update(export_and_predict(ARM,DEST,model,info,stats,spec))
    old = read(SOURCE/"predictions.json")
    count = total = 0
    for t in info["test_days"]:
        p = SOURCE/f"{t}.npy"
        checked(p,old[str(t)])
        fixed = np.load(DEST/p.name)
        count += compare(np.load(p),fixed)
        total += len(fixed)
    assert count == 127 and total == 828199
    meta.update(validation=val,corrected=count,correction="median-anchored outward min/max")
    write(DEST/"metrics.json",meta)
    audit = check_model(ARM,info,stats,fetch_cftc()[1],root=ROOT,factory=corrected_model)
    assert all(x["flips"] == x["prefix"] == 0 and max(x.values())<=1e-5 for x in audit.values())
    for name,item in [("four-date-audit",audit),("validation-audit",val)]:
        data = read(OUT/(name+".json"))
        data[ARM] = item
        write(ROOT/(name+".json"),data)
    print("Ordered predictions",total,"corrected",count,flush=True)
    # Use the frozen worker in this dedicated process. Only its output root and log sink change.
    replay.OUT = ROOT
    replay.log = lambda **kw: log(correction=ROOT.name,**{**kw,"phase":"ordered_"+kw["phase"]})
    summary = replay.replay_arm(ARM)
    assert summary["crossed"] == 0 and summary["forecasts"] == total
    for i in range(15):
        native = read(DEST/f"native-{i}.json")
        assert native["walk_forward"]["adaptive_windows"] and not native["quarantined_events"]
    # Copy only the files consumed by summarize, never the training caches.
    shutil.copyfile(OUT/"inputs.json",ROOT/"inputs.json")
    for a in replay.CANDIDATES:
        if a == ARM:
            continue
        (ROOT/a).mkdir()
        for name in ("metrics.json","predictions.json","replay.json","summary.json","daily.csv",
                     "equity.csv","counts.csv","stock.txt","stock.out","curves.jsonl"):
            if (OUT/a/name).exists():
                shutil.copyfile(OUT/a/name,ROOT/a/name)
    replay.summarize()
    files = [ROOT/x for x in ("evaluation.json","four-date-audit.json","validation-audit.json","protocol.txt")]
    files += [DEST/x for x in ("best.pt","candidate.onnx","curves.jsonl","metrics.json")]
    write(ROOT/"manifest.json",{str(x):digest(x) for x in files})
    log(**rec,status="finished",failure=None,seconds=time.monotonic()-start,onnx=meta["onnx"],
        predictions=meta["predictions"],replay=digest(DEST/"replay.json"),manifest=digest(ROOT/"manifest.json"),
        evaluation=digest(ROOT/"evaluation.json"),validation_crossed=0,crossed=0)


if __name__ == "__main__":
    info,meta = preflight()
    starts = [e for e in events() if e["phase"]=="trial" and e["status"]=="started"]
    assert len(starts)==10 and not DEST.exists()
    rec = dict(phase="trial",arm=ARM,run_id=secrets.token_hex(4),seed=29,fold="2024-2025-to-2026",
               trial_count=11,remaining=1,correction=ROOT.name,checkpoint=meta["checkpoint"],
               protocol=digest(ROOT/"protocol.txt"),worker=digest(Path(__file__)),source_evaluation=ORIGINAL,
               training_cutoff="2025-05-30",validation_last_session="2025-12-09")
    DEST.mkdir()
    log(**rec,status="started",failure=None)
    try:
        run(info,meta,rec)
    except BaseException as exc:
        log(**rec,status="failed",failure=type(exc).__name__)
        raise
