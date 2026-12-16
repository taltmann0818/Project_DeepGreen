"""Compare pinned Rust inference and candidate ONNX exports against local predictions."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from .tft_data import NAMES, MODEL, OUT, FOLDS
from .tft_model import TFT, translate
from .tft_train import ARMS, data, groups, split
from .track import REVISION
from .build import digest


def rust_date(d, j, binary):
    at = int(d["at"][d["day"][j[0]]])
    batch = dict(as_of=at, synthetic=False, preprocessing_id="exploratory-sip-reconstructed",
                 feature_names=NAMES, rows=[dict(ticker=d["ticker"][i], last_input_at=at,
                 sector="Unknown", target_scale=d["scale"][i].tolist(),
                 enc_cont=d["x"][i, :30].tolist(), dec_cont=d["x"][i, 30:].tolist()) for i in j])
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp)/"inputs.json", Path(tmp)/"result.json"
        src.write_text(json.dumps(batch, allow_nan=False))
        subprocess.run([binary, "--no-env", "--tft-run", MODEL.parent, src, dst],
                       check=True, env={}, stdout=subprocess.DEVNULL)
        raw = json.loads(dst.read_bytes())
    assert raw["sha256"] == digest(MODEL)
    assert [r["ticker"] for r in raw["rows"]] == d["ticker"][j].tolist()
    return np.array([r["raw_by_horizon"] for r in raw["rows"]])


def check_rust(d):
    binary = Path("artifacts/rust")/REVISION/"DeepGreen"
    from .tft_train import record
    for fold in FOLDS:
        ix = split(d, fold)["test"]
        path = OUT/"rust"/fold
        path.mkdir(parents=True, exist_ok=False)
        cross = groups(d, ix)
        price = np.concatenate([rust_date(d, j, binary) for j in cross])
        assert np.isfinite(price).all() and (price>0).all()
        repeat = rust_date(d, cross[0], binary)
        np.testing.assert_array_equal(repeat, price[:len(repeat)])
        err = float(np.max(abs(np.log(price/d["price"][ix]))))
        metrics = dict(fold=fold, rows=len(ix), max_log_error_vs_python=err,
                       max_log_error_repeat=0., crossed=int((np.diff(price, axis=-1)<0).any((1,2)).sum()))
        dst = path/"predictions.npz"
        np.savez_compressed(dst, index=ix, price=price,
                            T0=np.log(price)-d["scale"][ix, 0, None, None],
                            T1=np.log(price)-np.log(d["close"][ix, None, None]))
        hashes = dict(binary=digest(binary), graph=digest(MODEL), predictions=digest(dst),
                      worker=digest(Path(__file__)), runtime=digest(binary.parent/"libonnxruntime.dylib"))
        (path/"verified.json").write_text(json.dumps(dict(**metrics, **hashes), indent=2))
        record(phase="baseline_runtime_correction", arm="T0/T1", seed=None, run_id="rust-"+fold,
               failure=None, launch_cost_cents=0, hashes=hashes, **metrics)
        print(metrics, flush=True)




class Export(torch.nn.Module):
    def __init__(self, arm, seed, fold, out=OUT):
        super().__init__()
        folder = out/f"T{arm}-{seed}"/fold
        self.model = TFT(arm>=3)
        self.model.load_state_dict(torch.load(folder/"best.pt", weights_only=True))
        self.scale = json.loads((folder/"metrics.json").read_bytes())["scale"]
        self.reference = None
        if arm >= 5:
            self.reference = TFT(True)
            self.reference.load_state_dict(torch.load(out/f"T4-{seed}"/fold/"best.pt", weights_only=True))

    def forward(self, x):
        if self.reference is None:
            return self.model(x)*self.scale
        h = self.model.encode(x)[0]
        return translate(self.reference.decode(h)*self.scale,
                         self.model.median(self.model.final(h)).squeeze(-1)*self.scale)


def verify(d, arm, seed, fold, *, out=OUT):
    name = f"T{arm}-{seed}"
    folder = out/name/fold
    with np.load(folder/"predictions.npz") as a:
        ix, q = a["index"], a["q"]
    net = Export(arm, seed, fold, out).eval()
    path = folder/"candidate.onnx"
    if not path.exists():
        torch.onnx.export(net, torch.from_numpy(d["x"][ix[:1]]), str(path), dynamo=False,
                          input_names=["x"], output_names=["log_return"], opset_version=17,
                          dynamic_axes={"x":{0:"n"}, "log_return":{0:"n"}})
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    graph = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    per_date = groups(d, ix)
    actual = np.concatenate([graph.run(None, {"x":d["x"][j]})[0] for j in per_date])
    error = abs(actual-q).max().item()
    flips = 0
    start = 0
    for day in per_date:
        s = slice(start, start+len(day))
        a, b = q[s, 2, 3], actual[s, 2, 3]
        order = np.argsort(a)
        flips += int(np.sum((np.diff(a[order])>1e-7) & (np.diff(b[order])<=0)))
        start += len(day)
    result = dict(run_id=name, fold=fold, rows=len(ix), max_log_error=error, rank_flips=flips,
                  tie_tolerance=1e-7, checkpoint=digest(folder/"best.pt"), onnx=digest(path))
    (folder/"verification.json").write_text(json.dumps(result, indent=2))
    print(name, fold, error, flips, flush=True)
    if not error <= 1e-5 or flips:
        raise ValueError("Candidate failed ONNX parity")


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1:] == ["core164"]:
        from .tft_core import checked_data, SEEDS, OUT as core_out
        core = checked_data()
        for seed in SEEDS:
            for fold in FOLDS:
                verify(core, 2, seed, fold, out=core_out)
        sys.exit(0)
    d = data()
    if "rust" in sys.argv:
        check_rust(d)
    for arm, seed in ARMS:
        if arm >= 2 and str(arm) in sys.argv[1:]:
            for fold in FOLDS:
                verify(d, arm, seed, fold)
