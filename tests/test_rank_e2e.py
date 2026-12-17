"""Local checks for the unfrozen TFT and the Rust stock comparison."""
import importlib.util
import unittest

import numpy as np

EXTRAS = all(importlib.util.find_spec(k) for k in ("torch", "onnxruntime"))
if EXTRAS:
    import torch
    from deepgreen.tft_model import TFT
    from deepgreen.rank_train import hashes, step
    from deepgreen.rank_replay import statistics, scores


@unittest.skipUnless(EXTRAS, "Install the TFT dependencies")
class TestRank(unittest.TestCase):
    def test_training_reaches_encoder_and_all_heads(self):
        torch.manual_seed(17)
        model = TFT(False)
        initial = hashes(model)
        params = torch.optim.AdamW(model.parameters(), lr=1e-5)
        batch = (torch.randn(521, 33, 27), torch.randn(521, 3)*.01, torch.randn(521))
        self.assertTrue(np.isfinite(step(model, params, batch)).all())
        self.assertTrue(all(p.grad is not None for p in model.parameters()))
        self.assertTrue(all(initial[k] != v for k, v in hashes(model).items()))

    def test_decisions_ignore_future_labels(self):
        q = np.sort(np.random.default_rng(1).normal(size=(16, 3, 7)), axis=2)
        data = dict(beta=np.arange(16), residual=np.arange(16, dtype=float))
        before = scores(data, q, np.arange(16))
        data["residual"][:] = np.nan
        np.testing.assert_array_equal(before, scores(data, q, np.arange(16)))

    def test_sharpe_and_alpha(self):
        market = np.array([-.01, .01, 0., -.02, .02])
        r = .001 + 1.5*market
        sharpe, alpha, _, total = statistics(r, market)
        self.assertAlmostEqual(sharpe, .001*np.sqrt(252)/(.015*np.sqrt(2.5)))
        self.assertAlmostEqual(alpha, 25.2)
        self.assertAlmostEqual(total, 100*(np.prod(1+r)-1))

    def test_drawdown_includes_initial_nav(self):
        r = [-.1, -.1, .15, .18, -.05]
        _, alpha, drawdown, _ = statistics(r, np.zeros(5))
        self.assertAlmostEqual(drawdown, 19.)
        self.assertIsNone(alpha)
        self.assertIsNone(statistics(np.zeros(5), r)[0])
        with self.assertRaises(ValueError):
            statistics([0., 0., np.nan, 0., 0.], r)
