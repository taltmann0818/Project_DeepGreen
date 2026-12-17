"""Unit tests for NextGen TFT architectures, ONNX opset 17 exports, CFTC alignment and ACI-GLCP."""
from datetime import date
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch

from deepgreen.ng_data import START_CKPT, cftc_series, raw_tensors
from deepgreen.ng_models import (
    BaseTFT,
    CFTCNet,
    CombinedNextGenNet,
    CSMGANet,
    DiffScaleNet,
    SpectralSSMNet,
    aci_glcp_apply,
    differentiable_listnet_and_portfolio,
    load_e29_shared,
    tail_pinball,
)
from deepgreen.tft_data import tensors


class TestNextGen(unittest.TestCase):
    def test_ordered_nextgen_preserves_medians_and_valid_bands(self):
        from deepgreen.ng_ordered import ordered
        x = torch.tensor([[[-3.,-2.,-1.,0.,1.,2.,3.],
                           [6.,4.,3.,1.,-3.,-1.,0.],
                           [-2.,-4.,-3.,0.,3.,1.,2.]]])
        y = ordered(x)
        torch.testing.assert_close(y[:,0], x[:,0])
        torch.testing.assert_close(y[...,3], x[...,3])
        torch.testing.assert_close(y[:,2], torch.tensor([[-4.,-4.,-3.,0.,3.,3.,3.]]))
        torch.testing.assert_close(ordered(y), y)
        self.assertTrue((y.diff(dim=-1)>=0).all())

    def test_raw_tensors_matches_tft_data(self):
        rng = np.random.default_rng(5)
        bars = rng.uniform(20.0, 25.0, size=(8, 128, 5))
        bars[:, :, 1] = np.maximum(bars[:, :, 1], bars[:, :, 3]) + 0.2
        bars[:, :, 2] = np.minimum(bars[:, :, 2], bars[:, :, 3]) - 0.2
        wd = np.tile(np.arange(33) % 5, (8, 1))
        z, x, scale, static_raw, sigma20, reg_raw = raw_tensors(bars, wd)
        x_ref, s_ref = tensors(bars, wd)
        np.testing.assert_allclose(x, x_ref, atol=1e-6)
        np.testing.assert_allclose(scale, s_ref, atol=1e-6)
        self.assertEqual(static_raw.shape, (8, 3))
        self.assertTrue((sigma20 >= 0.005).all() and np.isfinite(z).all())
        self.assertEqual(reg_raw.shape, (8, 4))

    def test_cftc_alignment_is_causal_and_expires(self):
        days = pd.DataFrame(
            {
                "session": ["2026-12-07", "2026-12-11", "2026-12-29"],
                "close_at": [1796677200, 1797022800, 1798578000],
            }
        )
        # 2026-12-08 Tuesday -> known Monday 2026-12-14 09:30 ET; 2026-12-01 Tuesday -> known Mon 2026-12-07 09:30 ET.
        parsed = [
            dict(date=date(2026, 12, 1), known_at=1796653800, ratio=-0.40),
            dict(date=date(2026, 12, 8), known_at=1797258600, ratio=-0.42),
        ]
        out = cftc_series(days, parsed)
        self.assertAlmostEqual(float(out[0, 0]), -0.40, places=6)
        self.assertAlmostEqual(float(out[1, 0]), -0.40, places=6)  # Dec 11 close is BEFORE Mon Dec 14!
        self.assertAlmostEqual(float(out[2, 3]), 1.0, places=6)    # Dec 29 is > 14 days after Dec 8 -> missing!

    def test_all_models_warmstart_onnx_export_and_parity(self):
        from deepgreen.ng_ordered import OrderedNextGen
        torch.manual_seed(29)
        n = 16
        x = torch.randn(n, 33, 27)
        x[:, :, 0] = 30.0
        x[:, :30, 2:9] = 0.0
        x[:, 30:, 2:] = 0.0
        static = torch.randn(n, 3)
        sigma20 = torch.full((n, 1), 0.025)
        regime = torch.randn(n, 4)
        cftc = torch.randn(n, 30, 4)

        specs = [
            ("BaseTFT", BaseTFT.from_e29(START_CKPT) if START_CKPT.exists() else BaseTFT(), (x,), ["x"], dict(x={0: "n"})),
            ("CFTCNet", load_e29_shared(CFTCNet(), START_CKPT) if START_CKPT.exists() else CFTCNet(), (x, cftc), ["x", "cftc"], dict(x={0: "n"}, cftc={0: "n"})),
            ("DiffScaleNet", load_e29_shared(DiffScaleNet(), START_CKPT) if START_CKPT.exists() else DiffScaleNet(), (x, static, sigma20), ["x", "static", "sigma20"], dict(x={0: "n"}, static={0: "n"}, sigma20={0: "n"})),
            ("SpectralSSMNet", load_e29_shared(SpectralSSMNet(), START_CKPT) if START_CKPT.exists() else SpectralSSMNet(), (x,), ["x"], dict(x={0: "n"})),
            ("CSMGANet", load_e29_shared(CSMGANet(), START_CKPT) if START_CKPT.exists() else CSMGANet(), (x, regime, cftc), ["x", "regime", "cftc"], dict(x={0: "n"}, regime={0: "n"}, cftc={0: "n"})),
            ("CombinedNextGenNet", load_e29_shared(CombinedNextGenNet(use_ssm=True), START_CKPT) if START_CKPT.exists() else CombinedNextGenNet(use_ssm=True), (x, static, sigma20, regime, cftc), ["x", "static", "sigma20", "regime", "cftc"], dict(x={0: "n"}, static={0: "n"}, sigma20={0: "n"}, regime={0: "n"}, cftc={0: "n"})),
            ("T7T8+T11", OrderedNextGen(use_ssm=False), (x, static, sigma20, regime, cftc), ["x", "static", "sigma20", "regime", "cftc"], dict(x={0: "n"}, static={0: "n"}, sigma20={0: "n"}, regime={0: "n"}, cftc={0: "n"})),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            for name, net, args, names, dyn in specs:
                net.eval()
                with torch.no_grad():
                    ref = net(*args).numpy()
                self.assertEqual(ref.shape, (n, 3, 7), name)
                self.assertTrue(np.isfinite(ref).all(), name)
                path = Path(tmp) / f"{name}.onnx"
                dyn["log_return"] = {0: "n"}
                torch.onnx.export(net, args, str(path), opset_version=17, dynamo=False, input_names=names, output_names=["log_return"], dynamic_axes=dyn)
                onnx.checker.check_model(str(path), full_check=True)
                sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
                # Test with different batch size (n=24) to verify dynamic cross-sectional export.
                args2 = tuple(torch.cat([a, a[:8]], dim=0) for a in args)
                with torch.no_grad():
                    ref2 = net(*args2).numpy()
                got2 = sess.run(None, {k: v.numpy() for k, v in zip(names, args2)})[0]
                if isinstance(net, OrderedNextGen):
                    self.assertTrue((np.diff(got2,axis=-1) >= 0).all())
                self.assertLess(float(np.max(np.abs(ref2 - got2))), 1e-5, name)

        # Verify CS-MGA permutation equivariance.
        for index in (4, 6):
            _, net, inputs, *_ = specs[index]
            perm = torch.randperm(n)
            with torch.no_grad():
                o1 = net(*inputs).numpy()
                o2 = net(*(v[perm] for v in inputs)).numpy()
            self.assertLess(float(np.max(np.abs(o1[perm.numpy()] - o2))), 1e-5)

    def test_t12_losses_and_t13_aci_glcp(self):
        q = torch.randn(40, 3, 7, requires_grad=True)
        y = torch.randn(40, 3) * 0.02
        beta = torch.linspace(0.5, 1.5, 40)
        r = torch.randn(40) * 0.02
        l_pb = tail_pinball(q, y)
        l_list, day_ret = differentiable_listnet_and_portfolio(q, beta, r)
        (l_pb + 0.1 * l_list - day_ret).backward()
        self.assertTrue(torch.isfinite(q.grad).all())

        rng = np.random.default_rng(13)
        q_days = [np.sort(rng.normal(0, 0.01, size=(60, 3, 7)), axis=-1).astype(np.float32) for _ in range(12)]
        y_days = [(rng.normal(0, 0.03, size=(60, 3))).astype(np.float32) for _ in range(12)]
        cal_days, c_cal = aci_glcp_apply(q_days, y_days, gamma=0.01)
        self.assertGreater(c_cal, 0.5)
        self.assertEqual(len(cal_days), 12)
        for qc in cal_days:
            self.assertTrue((np.diff(qc, axis=-1) >= -1e-7).all())


if __name__ == "__main__":
    unittest.main()
