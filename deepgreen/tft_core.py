"""Serial local follow-up. Refit T2 on the full core list and rescore frozen T0."""
import json
from pathlib import Path
import numpy as np
import torch

from .build import digest
from .tft_data import CORE_OUT as OUT, MODEL, CONFIG, NAMES, FOLDS, core_symbols, prepare
from .tft_train import groups, data, run, SEEDS
from .tft_verify import rust_date
from .track import REVISION

ARMS = [(0, 0)]+[(2, seed) for seed in SEEDS]
BINARY = Path("artifacts/rust")/REVISION/"DeepGreen"


def frozen(d, test, folder):
    days = groups(d, test)
    prices = np.concatenate([rust_date(d, j, BINARY) for j in days])
    if prices.shape != (len(test), 3, 7) or not np.isfinite(prices).all() or (prices<=0).any():
        raise ValueError("Invalid Tempus prices")
    first = days[0]
    # Score the same date with all later rows physically removed.
    prefix = {k:d[k][:first[-1]+1] for k in ("x","day","scale","ticker")}
    prefix["at"] = d["at"][:d["day"][first[0]]+1]
    np.testing.assert_array_equal(rust_date(prefix, first, BINARY), prices[:len(first)])
    np.save(folder/"prices.npy", prices)
    q = np.log(prices)-d["scale"][test, 0, None, None]
    hashes = {p.name:digest(p) for p in [BINARY, BINARY.parent/"libonnxruntime.dylib",
              MODEL, Path(__file__), Path("deepgreen/tft_verify.py"), folder/"prices.npy"]}
    return torch.from_numpy(q), dict(epoch=None, prefix_error=0., runtime=REVISION), hashes


def checked_data():
    meta = json.loads((OUT/"data.json").read_text())
    if meta["symbols"] != core_symbols() or not meta["reconstructed"]:
        raise ValueError("Expected the full reconstructed core panel")
    if digest(MODEL) != "288a4a15d7bdafbca75f724331db0a82ca4ba6d8111996d9add0902e16ca56c0":
        raise ValueError("Unexpected baseline")
    if json.loads(CONFIG.read_bytes())["x_reals"]["value"] != NAMES:
        raise ValueError("Unexpected feature order")
    checks = json.loads((OUT.parent/"offline-checks-053df3cc.json").read_bytes())["hashes"]
    for p in [BINARY, BINARY.parent/"libonnxruntime.dylib", Path("data/sip-20261215/snapshot/ohlcv.parquet"),
              Path("data/sip-20261215/panel/splits.json"), Path("data/sip-20261215/panel/reference.json")]:
        if digest(p) != checks[str(p)]:
            raise ValueError(f"Changed pinned file {p}")
    return data(OUT)


def main():
    torch.set_num_threads(1)
    if not (OUT/"data.json").exists():
        prepare(full_core=True)
    d = checked_data()
    if (OUT/"ledger.jsonl").exists():
        raise FileExistsError("Preserve existing core evaluation")
    for arm, seed in ARMS:
        for fold in FOLDS:
            run(d, arm, seed, fold, out=OUT, arms=ARMS, max_epochs=30, frozen=frozen)


if __name__ == "__main__":
    main()
