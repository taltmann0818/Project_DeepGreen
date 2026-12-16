"""Offline, synthetic safety checks for the optional local TFT environment."""
import importlib.util
import unittest

import numpy as np

EXTRAS = all(importlib.util.find_spec(name) for name in ("torch", "onnxruntime"))
if EXTRAS:
    import torch
    from deepgreen.tft_data import tensors
    from deepgreen.tft_model import (TFT, pair_loss, sigma, translate, ranks, weights,
                                     risk_score, rollout, policy_loss, pinball)
    from deepgreen.tft_post import preceding
    from deepgreen.tft_train import split


@unittest.skipUnless(EXTRAS, "Install requirements-tft.txt")
class LocalTFT(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)

    def test_causal_scaling_and_decoder(self):
        bars = np.ones((2, 128, 5))
        bars[:, :, :4] = np.arange(1, 129)[None, :, None]
        days = np.tile(np.arange(33)%5, (2, 1))
        x, scale = tensors(bars, days)
        self.assertEqual(x.shape, (2, 33, 27))
        self.assertTrue((x[:, 30:, 2:] == 0).all())
        self.assertTrue((x[:, :, 2:9] == 0).all())
        self.assertTrue((x[:, :, 0] == 30).all())
        self.assertAlmostEqual(scale[0, 0], np.log(np.arange(99, 129)).mean(), places=5)
        np.testing.assert_allclose(x[:, :30, 1].std(1), 1., atol=1e-6)
        with self.assertRaises(ValueError):
            tensors(bars[:, :127], days)

    def test_order_and_future_decoder_mask(self):
        net = TFT(True).eval()
        x = torch.randn(7, 33, 27)
        q = net(x)
        self.assertTrue((q.diff(dim=-1)>0).all())
        x[:, -1] += 100
        torch.testing.assert_close(net(x)[:, :2], q[:, :2])
        self.assertTrue(torch.isfinite(q.exp()).all())

    def test_daily_pairs_and_signed_ranks(self):
        r = torch.tensor([1., 2., -10., -10.])
        p = torch.tensor([1., 2., 99., 0.])
        torch.testing.assert_close(pair_loss(p, r, [2, 2]), torch.nn.functional.softplus(torch.tensor(-1.)))
        torch.testing.assert_close(ranks(torch.tensor([2., 1., 1.])), torch.tensor([1., -.5, -.5]))
        q = torch.ones(1, 3, 7)
        self.assertTrue((pinball(q, torch.ones(1, 3)) == 0).all())

    def test_label_deadlines_and_lock(self):
        day = np.arange(772)
        day_dates = np.arange(775)
        d = dict(dates=day_dates, day=np.repeat(day, 10), at=np.arange(775)+100, known=np.repeat(day+103, 10))
        d["known"][0] = 700
        a = split(d, "tft_1")
        self.assertNotIn(0, a["train"])
        self.assertEqual(len(a["train"]), 5030)
        self.assertLess(d["day"][a["test"]].max()+3, 775)
        with self.assertRaises(ValueError):
            split(d, "locked")

    def test_policy_and_exits(self):
        ref = torch.randn(20, 3, 7).sort(-1).values
        y = torch.randn(20, 3)
        beta = torch.randn(20)
        old = ref[:, 2, 3]
        m = (old+.01).requires_grad_()
        d = {"issuer": np.arange(20)}
        prev, exits = preceding(d, ref, [np.arange(10), np.arange(10, 20)], beta)
        self.assertEqual(exits[10], 2.)
        self.assertEqual(prev.abs().sum(), 0.)
        latent, adv, keep, stats = rollout(old, ref, y, y[:, 2], beta, prev, exits, [10, 10], .3)
        self.assertEqual(latent.shape, (8, 20))
        self.assertTrue(torch.isfinite(stats).all())
        self.assertFalse(latent.requires_grad)
        loss = policy_loss(m, old, .25*sigma(ref[:, 2]), latent, adv, keep, [10, 10])
        loss.backward()
        self.assertTrue(torch.isfinite(m.grad).all())
        self.assertGreater(m.grad.abs().sum(), 0.)
        q = translate(ref, ref[:, :, 3]+200)
        torch.testing.assert_close(q[:, 2, 3]-old, sigma(ref[:, 2]))
        torch.testing.assert_close(q[:, 2].diff(dim=-1), ref[:, 2].diff(dim=-1))
        score = risk_score(old, beta, sigma(ref[:, 2]))
        self.assertAlmostEqual(weights(ranks(score)).sum().item(), 0.)

    def test_paired_continuation_frozen_reference(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from deepgreen.tft_post import continuation
        from deepgreen.tft_train import groups
        rng = np.random.default_rng(11)
        tr, val, test = np.arange(20), np.arange(20, 30), np.arange(30, 40)
        d = dict(issuer=np.tile(np.arange(10), 4), day=np.repeat(np.arange(4), 10),
                 beta=rng.normal(size=40))
        x, y, r = torch.randn(40, 33, 27), torch.randn(40, 3), torch.randn(40)*.01
        part = dict(train=tr, validation=val, test=test)
        with tempfile.TemporaryDirectory() as tmp, patch("deepgreen.tft_post.OUT", Path(tmp)):
            src = Path(tmp)/"T4-17"/"tft_1"
            src.mkdir(parents=True)
            base = TFT(True).eval()
            torch.save(base.state_dict(), src/"best.pt")
            steps = []
            for arm in (6, 5):
                folder = Path(tmp)/f"T{arm}-17"/"tft_1"
                folder.mkdir(parents=True)
                q, info = continuation(d, part, arm, 17, "tft_1", folder, TFT(True), x, y, r,
                                       .02, groups(d, tr))
                (folder/"metrics.json").write_text(json.dumps(info))
                steps.append(sum(e["updates"] for e in info["curves"]))
                with torch.no_grad():
                    target = base(x[test])*.02
                    torch.testing.assert_close(q.diff(dim=-1), target.diff(dim=-1))
                    self.assertTrue(((q[:, 2, 3]-target[:, 2, 3]).abs() <= sigma(target[:, 2])+1e-7).all())
                saved = torch.load(folder/"best.pt", weights_only=True)
                for key, value in base.state_dict().items():
                    if not key.startswith(("final.", "median.")):
                        torch.testing.assert_close(value, saved[key], rtol=0, atol=0)
            self.assertEqual(*steps)

    def test_block_bootstrap_keeps_fold_counts(self):
        from deepgreen.tft_evaluate import bootstrap
        blocks = bootstrap()
        self.assertEqual(blocks.shape, (10000, 189))
        np.testing.assert_allclose(blocks.reshape(10000, 3, 63).sum(-1), 1/3)

    def test_full_core_is_not_subsampled(self):
        from deepgreen.tft_data import core_symbols
        names = core_symbols()
        self.assertEqual(len(set(names)), 164)
        self.assertNotIn("SPY", names)

    def test_core_first_minimum_patience_and_cap(self):
        from deepgreen.tft_evaluate import check_stopping

        def epochs(values):
            return [dict(epoch=k, pinball=value) for k, value in enumerate(values, 1)]

        check_stopping(epochs([3., 2., 2., 3., 4., 5., 6.]), 2)
        check_stopping(epochs(range(30, 0, -1)), 30)
        for values, winner in [([1.]*5, 1), ([1.]*7, 1), ([1.]*6, 2),
                               ([1.]*6+[.5], 7), (range(31, 0, -1), 31)]:
            with self.assertRaises(ValueError):
                check_stopping(epochs(values), winner)
