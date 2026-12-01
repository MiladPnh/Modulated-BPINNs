"""Checks of the shipped checkpoints, the networks and the loss terms (CPU, a few seconds)."""
import math
import unittest

import numpy as np
import torch

from codebpinn.config import REPO_ROOT, load_config
from codebpinn.data import Scaling, load_breakthrough
from codebpinn.losses import Prior, TrainingProblem
from codebpinn.models import ParameterNetwork, Solver, load_trained

CHECKPOINTS = ("adopted_prior", "prior_sd_x2", "prior_clay_dispersivity_sd1", "prior_unconverted_capacity",
               "prior_unconverted_capacity_sd_x2")


class TestCheckpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_breakthrough()
        cls.sc = Scaling.from_data(cls.df)

    def test_load_all(self):
        for name in CHECKPOINTS:
            solver, pnet, meta = load_trained(REPO_ROOT / "checkpoints" / name)
            self.assertEqual(meta["history"]["iteration"][-1], 60000)
            lam = torch.tensor(self.sc.normalize([0.371, 1.989437, 100.0])[None], dtype=torch.float32)
            c = solver.sample(torch.tensor([[1.0, 0.5]]), lam)
            self.assertTrue(0.0 <= float(c) <= 1.0)

    def test_adopted_prior_medians(self):
        """Posterior medians exp(mu) of the final network (Table 2 of the paper, experiments 1 and 9)."""
        _, pnet, _ = load_trained(REPO_ROOT / "checkpoints" / "adopted_prior")
        lam = torch.tensor(self.sc.normalize([[0.371, 1.989437, 100.0], [0.399, 1.989437, 100.0]]), dtype=torch.float32)
        mu, cov = pnet.moments(lam)
        np.testing.assert_allclose(np.exp(mu[0]), [2.0945, 4.0859, 2.0394e-3, 3.7830], rtol=2e-4)
        np.testing.assert_allclose(np.exp(mu[1]), [2.2634, 5.0471, 1.8688e-3, 0.88073], rtol=2e-4)
        rho = cov[0, 2, 3] / np.sqrt(cov[0, 2, 2] * cov[0, 3, 3])
        self.assertAlmostEqual(rho, -0.9627, places=3)


class TestLosses(unittest.TestCase):
    def test_prior_kl_and_initialisation(self):
        cfg = load_config(REPO_ROOT / "configs" / "paper.yaml")
        prior = Prior(cfg.prior, torch.tensor([0.371, 1.99, 100.0]), torch.tensor([0.053, 10.44, 200.0]), "cpu")
        lam = torch.zeros(2, 3)
        mu = prior.mean(lam)
        self.assertAlmostEqual(float(torch.exp(mu[0, 3])), 2.0587, places=3)       # beta centre at porosity 0.371
        L = torch.diag_embed(prior.sd.expand(2, 4))
        self.assertLess(abs(float(prior.kl(mu, L, lam))), 1e-5)
        pnet = ParameterNetwork()
        prior.initialise(pnet)
        np.testing.assert_allclose(pnet(lam)[0][0].detach().numpy(), mu[0].numpy(), rtol=1e-6)

    def test_all_terms_finite(self):
        """One evaluation of every loss term (stage 3) for the adopted prior, on the CPU."""
        cfg = load_config(REPO_ROOT / "configs" / "paper.yaml")
        torch.manual_seed(0)
        prob = TrainingProblem(load_breakthrough(cfg.data_dir), cfg.prior, cfg.train, "cpu")
        recon, kl, terms = prob.losses(Solver(), ParameterNetwork(), stage=3)
        for k in ("data", "pde", "ic", "bc_in", "bc_out", "int", "kl_weights", "kl_params"):
            self.assertTrue(math.isfinite(float(terms[k])), k)
        self.assertTrue(math.isfinite(float(recon)) and math.isfinite(float(kl)))


class TestConfigs(unittest.TestCase):
    def test_variants(self):
        c = {p.stem: load_config(p) for p in (REPO_ROOT / "configs").glob("*.yaml")}
        self.assertEqual(c["paper"].prior.name, "adopted")
        self.assertEqual(c["prior_sd_x2"].prior.sd_scale, 2.0)
        self.assertEqual(c["prior_clay_dispersivity_sd1"].prior.sd_a_Lc, 1.0)
        self.assertEqual(c["prior_unconverted_capacity_sd_x2"].prior.name, "unconverted_capacity")
        self.assertEqual(c["mcmc_adopted_long"].mcmc.steps, 42000)
        self.assertEqual(c["mcmc_adopted_long"].mcmc.prior.name, "adopted")
        self.assertEqual(c["mcmc_batch_affinity"].mcmc.prior.name, "batch_affinity")
        for name, cfg in c.items():
            self.assertEqual(cfg.train, c["paper"].train, name)


if __name__ == "__main__":
    unittest.main()
