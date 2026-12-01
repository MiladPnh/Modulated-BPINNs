"""Checks of the released data, the input scaling and the model-free mass balance."""
import unittest

import numpy as np

from codebpinn.data import Scaling, load_breakthrough, load_experiments
from codebpinn.massbalance import sorbed_from_breakthrough
from codebpinn.mcmc import to_u, to_z


class TestData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_breakthrough()
        cls.exp = load_experiments()

    def test_table(self):
        self.assertEqual(len(self.exp), 9)
        self.assertEqual(len(self.df), 329)
        self.assertFalse(self.df.isna().any().any())
        for _, d in self.df.groupby("experiment_id"):
            self.assertTrue(np.all(np.diff(d.t_min) > 0))

    def test_concentrations(self):
        """C_over_C0 (values used in the computations) agrees with C_mg_L / C0 to 1e-7."""
        np.testing.assert_allclose(self.df.C_over_C0, self.df.C_mg_L / self.df.C0, atol=1e-7)
        np.testing.assert_allclose(self.exp.q_darcy, self.exp.q_darcy_mm_min, atol=1e-4)

    def test_scaling(self):
        s = Scaling.from_data(self.df)
        np.testing.assert_allclose(s.p_min, [0.371, 1.989437, 100.0], rtol=1e-6)
        np.testing.assert_allclose(s.p_min + s.p_range, [0.424, 12.43398, 300.0], rtol=1e-6)
        self.assertEqual(s.t_max, 436.0)

    def test_sorbed_from_breakthrough(self):
        """Experiment 1: S at the end of the record from the measured curve (value of the paper, 0.582 mg/g)."""
        d = self.df[self.df.experiment_id == 1]
        S = sorbed_from_breakthrough(d.t_min.to_numpy(float), d.C_over_C0.to_numpy(float), 0.371,
                                     float(d.q_darcy.iloc[0]), 100.0)
        self.assertAlmostEqual(S, 0.58164, places=5)

    def test_sampler_coordinates(self):
        z = np.log([2.0, 5.0, 3e-3, 40.0])
        np.testing.assert_allclose(to_z(to_u(z, 150.0), 150.0), z, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
