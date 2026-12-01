"""Checks of the finite-volume reference solver."""
import unittest

import numpy as np

from codebpinn import fdm
from codebpinn.config import darcy_flux
from codebpinn.massbalance import fdm_mass_balance

Q_LOW, Q_HIGH = darcy_flux(0.4), darcy_flux(2.5)

# (porosity, q, C0, theta, t_end)
CASES = [
    (0.371, Q_LOW, 100.0, (2.0, 5.0, 3e-4, 20.0), 436.0),
    (0.371, Q_HIGH, 100.0, (1.5, 12.0, 1e-3, 30.0), 56.0),
    (0.399, Q_LOW, 300.0, (0.5, 20.0, 2e-2, 2.0), 166.0),
    (0.424, Q_LOW, 100.0, (3.0, 3.0, 0.0, 0.0), 30.0),
]


class TestFDM(unittest.TestCase):
    def test_mass_conservation(self):
        """Stored solute (pore water + sorbed) equals net inflow within 0.1 %."""
        for nx in (100, 400):
            for eps_c, q, C0, theta, t_end in CASES:
                mb = fdm_mass_balance(eps_c, q, C0, theta, t_end, nx=nx)
                with self.subTest(nx=nx, eps=eps_c, q=q, C0=C0, theta=theta):
                    self.assertLess(abs(mb.relative_error), 1e-3)

    def test_breakthrough_is_bounded(self):
        eps_c, q, C0, theta, t_end = CASES[0]
        c = fdm.outlet(eps_c, q, C0, theta, np.linspace(0, t_end, 200))
        self.assertGreater(c.min(), -1e-6)
        self.assertLess(c.max(), 1 + 1e-6)
        self.assertGreater(c[-1], 0.5)

    def test_grid_refinement(self):
        """Outlet curves on 100 and 400 nodes agree to 0.02 in C/C0."""
        eps_c, q, C0, theta, t_end = CASES[1]
        t = np.linspace(0, t_end, 100)
        coarse = fdm.outlet(eps_c, q, C0, theta, t, nx=100)
        fine = fdm.outlet(eps_c, q, C0, theta, t, nx=400)
        self.assertLess(np.abs(coarse - fine).max(), 0.02)


if __name__ == "__main__":
    unittest.main()
