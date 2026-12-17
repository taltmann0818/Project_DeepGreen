"""Synthetic checks for the full-market one-step post-training comparison."""
import importlib.util
import unittest
import numpy as np

EXTRAS = all(importlib.util.find_spec(k) for k in ("torch","onnxruntime"))
if EXTRAS:
    import torch
    from deepgreen.wide_policy import ranks, advantage, entropy_weights, surrogate, draw, divergence
    from deepgreen.tft_model import ranks as brute, sigma
    from deepgreen.wide_data import read_bars
    from deepgreen.wide_fit import split_days


@unittest.skipUnless(EXTRAS,"Install the TFT dependencies")
class TestPolicy(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_interval_guard(self):
        for bounds in [(1005,1007),(1006,1269),(2011,2013),(2628,2754),(0,2754)]:
            with self.assertRaises(ValueError):
                read_bars(["AAPL"],*bounds)

    def test_rank_midranks(self):
        for x in (torch.randint(-5,6,(8,156)).float(), torch.randn(150),torch.zeros(5)):
            torch.testing.assert_close(ranks(x),brute(x))

    def test_group_baselines(self):
        r=torch.tensor([-1.,0.,2.,4.,1.,-.2,1.,5.])
        g=advantage("GRPO",r)
        self.assertAlmostEqual(g.std(unbiased=False).item(),1.,places=6)
        self.assertAlmostEqual(g.mean().item(),0.,places=6)
        for i,a in enumerate(advantage("RLOO",r)):
            self.assertAlmostEqual(a.item(),float(r[i]-torch.cat((r[:i],r[i+1:])).mean()),places=6)
        w=entropy_weights(r)
        self.assertAlmostEqual(w.sum().item(),1.,places=6)
        self.assertAlmostEqual((w*(8*w).log()).sum().item(),.5,places=5)
        self.assertEqual(w.argmax(),r.argmax())
        torch.testing.assert_close(entropy_weights(torch.ones(8)),torch.full((8,),.125))

    def test_all_methods_move_toward_high_reward_draws(self):
        latent=torch.linspace(-1,1,8)[:,None].expand(8,12)
        for name in ["GRPO","RLOO","REPS"]:
            adv=advantage(name,latent[:,0])
            old=torch.zeros(12)
            mu=old.clone().requires_grad_()
            loss=surrogate(name,mu,old,torch.ones(12),latent,adv)
            loss.backward()
            self.assertTrue((mu.grad<0).all())

    def test_gaussian_and_joint_action(self):
        ref=torch.arange(-3,4,dtype=torch.float32).expand(32,3,7)*.012
        std=sigma(ref[:,2])*.25
        torch.testing.assert_close(divergence(std,ref),torch.full((32,),.5))
        beta,r,y=torch.randn(3,32)
        args=(torch.zeros(32),ref[:,2],beta,r*.01,y*.01,torch.zeros(32),0.,.01)
        for name in ("GRPO","RLOO","REPS"):
            latent,adv,stats=draw(name,*args)
            self.assertEqual(latent.shape,(8,32))
            self.assertEqual(adv.shape,(8,))
            self.assertTrue(np.isfinite(list(stats.values())).all())
            self.assertFalse(latent.requires_grad)
            self.assertIsNone(draw(name,*args[:3],torch.zeros(32),*args[4:]))

    def test_dates_and_missing_labels(self):
        d=dict(day=np.repeat([5,6],12),residual=np.arange(24,dtype=float))
        d["residual"][3]=np.nan
        self.assertEqual([len(g) for g in split_days(d,np.ones(24,bool))],[11,12])

    def test_wide_evaluator_matches_core_on_ties_and_missing_issuers(self):
        from deepgreen.wide_eval import daily,blocks
        from deepgreen.tft_evaluate import evaluate,KEYS
        rng=np.random.default_rng(17)
        d=dict(day=np.repeat([0,1,2],20),issuer=np.tile(np.arange(20),3),
               beta=rng.normal(size=60),y=rng.normal(size=(60,3)),dates=np.arange(3),
               residual=rng.integers(-7,8,size=60).astype(float))
        d["residual"][21]=np.nan
        q=np.sort(rng.normal(size=(60,3,7)),axis=2)
        ix=np.arange(60)
        for a,b in zip(daily(d,q,ix),evaluate(d,ix,q),strict=True):
            for key in KEYS:
                self.assertAlmostEqual(a[key],b[key],places=8)
        np.testing.assert_allclose(blocks(111).sum(1),1.)

    def test_rank_parity_ignores_only_genuine_ties(self):
        from deepgreen.wide_export import reversals
        a=np.array([.01,.01+.9e-7,.01+1.1e-7,.01])
        days=np.array([1,1,1,2])
        self.assertEqual(reversals(a,a,days),0)
        self.assertEqual(reversals(a,np.array([.02,.01,.03,.1]),days),0)
        self.assertEqual(reversals(a,np.array([.02,.01,.015,.1]),days),1)

    def test_unordered_bands_do_not_change_the_reference_translation(self):
        from deepgreen.tft_model import translate
        ref=torch.randn(90,3,7)
        mu=ref[:,:,3]+.7
        q=translate(ref,mu)
        torch.testing.assert_close(q.diff(dim=-1),ref.diff(dim=-1))
        self.assertTrue(((q[:,2,3]-ref[:,2,3]).abs()<=sigma(ref[:,2])+1e-6).all())
