"""Export the KiT EMA velocity field. Euler integration stays outside the graph."""
import gc
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import ml_dtypes
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
import onnxruntime as ort
import torch

from .build import digest

SOURCE = Path("artifacts/kit-source")
REV = "78c77f9bb44b7829162644966a2828c95c982d00"
PT = Path("Models/KiT_step_market_284M.pt")
GRAPH = Path("Models/KiT_step_market_284M_fp8.onnx")
KEYS = "clock sess dow event month yday market sector inst scale".split()
H = 3


def upstream():
    git = ["git", "-C", str(SOURCE)]
    if subprocess.check_output(git+["rev-parse", "HEAD"]).decode().strip() != REV or subprocess.check_output(
            git+["status", "--porcelain", "--", "kit_v1"]):
        raise RuntimeError("Expected a clean KiT checkout at " + REV)
    sys.path.insert(0, str(SOURCE.resolve()))


class Velocity(torch.nn.Module):
    def __init__(self):
        super().__init__()
        upstream()
        from kit_v1.config import Config
        from kit_v1.model import KlineDiT
        ckpt = torch.load(PT, map_location="cpu", weights_only=True, mmap=True)
        cfg = Config.from_dict(ckpt["config"])
        cfg.model.attn_backend = "math"
        self.net = KlineDiT(cfg.model)
        ema = ckpt["ema"]
        self.net.load_state_dict(ema.get("shadow", ema), strict=True, assign=True)
        self.eval()

    def forward(self, z, t, *conditions):
        return self.net(z, t, dict(zip(KEYS, conditions)), H)


def quantize(model):
    # Scale each row in storage order. Cast+Mul folds to FP32 at CPU session creation.
    prefix = []
    count = 0
    for w in model.graph.initializer:
        if w.data_type != TensorProto.FLOAT or len(w.dims) != 2 or min(w.dims) < 128:
            continue
        x = numpy_helper.to_array(w)
        scale = np.maximum(np.abs(x).max(axis=1, keepdims=True) / 448, 1e-12).astype('f')
        q = (x / scale).clip(-448, 448).astype(ml_dtypes.float8_e4m3fn)
        name = w.name
        w.CopyFrom(numpy_helper.from_array(q, name+".fp8"))
        model.graph.initializer.append(numpy_helper.from_array(scale, name+".scale"))
        prefix.extend([helper.make_node("Cast", [w.name], [name+".float"], to=TensorProto.FLOAT),
                       helper.make_node("Mul", [name+".float", name+".scale"], [name])])
        count += q.size
    for node in reversed(prefix):
        model.graph.node.insert(0, node)
    return count


def session(path=GRAPH):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 5
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def example(b, length):
    f = lambda d: torch.zeros(b, length, d)
    i = lambda: torch.zeros(b, length, dtype=torch.long)
    return (torch.randn(b,length,5), torch.rand(b), f(16), f(2), i(), i(), i(), f(8),
            *(torch.full((b,),v) for v in (3,0,0,7)))


@torch.no_grad()
def export():
    if GRAPH.exists():
        raise FileExistsError(GRAPH)
    torch.set_num_threads(4)
    torch.manual_seed(29)
    mod = Velocity()
    names = ["z","t",*KEYS]
    axes = {n: {0:"batch", **({1:"length"} if n in ["z",*KEYS[:6]] else {})} for n in names}
    tests = [example(1,131), example(2,67)]
    refs = [mod(*test).numpy() for test in tests]
    # Windows are gap-free with no padding. Avoid boolean EyeLike unsupported by ORT.
    for block in mod.net.blocks:
        block.attn.register_forward_pre_hook(
            lambda m, args, kw: (args, dict(kw, pad_mask=None)), with_kwargs=True)
    with tempfile.TemporaryDirectory(dir="artifacts") as tmp:
        raw, fp8 = [Path(tmp)/s for s in ("raw.onnx","fp8.onnx")]
        torch.onnx.export(mod, tests[0], str(raw), input_names=names, output_names=["velocity"],
                          dynamic_axes=axes, opset_version=19, dynamo=False)
        del mod
        gc.collect()
        errors = []
        for path in (raw, fp8):
            if path == fp8:
                graph = onnx.load(raw)
                count = quantize(graph)
                assert count > 250_000_000
                helper.set_model_props(graph, dict(revision=REV, source_sha256=digest(PT),
                    precision="Weight-only E4M3FN, FP32 compute", horizon=str(H)))
                onnx.save(graph, path)
                del graph
                gc.collect()
            onnx.checker.check_model(str(path))
            runtime = session(path)
            for test, ref in zip(tests,refs):
                start = time.monotonic()
                pred = runtime.run(None, dict(zip(names,[a.numpy() for a in test])))[0]
                err = dict(graph=path.name, shape=list(test[0].shape), seconds=time.monotonic()-start,
                           max_abs=float(abs(pred-ref).max()), rmse=float(np.sqrt(np.mean((pred-ref)**2))))
                print(err,flush=True)
                assert np.isfinite(pred).all()
                if path == raw:
                    assert err["max_abs"] < 1e-3
                errors.append(err)
            del runtime
        fp8.rename(GRAPH)
    GRAPH.with_suffix(".json").write_text(json.dumps(dict(source=digest(PT), revision=REV,
        sha256=digest(GRAPH), fp8_elements=count, velocity_checks=errors), indent=2))


if __name__ == "__main__":
    export()
