"""Solute mass balance: sorbed amount from the measured curves and FDM mass check."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.integrate import trapezoid

from . import fdm
from .config import AREA, BULK_DENSITY, MIDDLE_LAYER, MM3_PER_L, POROSITY_SAND, SAND_LENGTH, load_config
from .data import load_breakthrough


@dataclass(frozen=True)
class MassBalance:
    stored: float          # pore water + sorbed at t_end [mg]
    net_inflow: float      # inflow - outflow over [0, t_end] [mg]
    sorbed: float          # sorbed at t_end [mg per g of reactive-layer solid]

    @property
    def relative_error(self) -> float:
        return (self.stored - self.net_inflow) / self.net_inflow


def fdm_mass_balance(eps_c: float, q: float, C0: float, theta: Sequence[float], t_end: float, nx: int = fdm.NX,
                     n_t: int = 4000) -> MassBalance:
    """Stored solute at ``t_end`` versus net inflow for one FDM run (tight tolerances)."""
    t = np.linspace(0.0, t_end, n_t)
    sol = fdm.solve(eps_c, q, C0, theta, t, nx=nx, rtol=1e-7, atol=1e-9)
    c0 = C0 * (1 / MM3_PER_L)
    c_end = sol.c[:, -1]
    pore = AREA * trapezoid(sol.eps * c_end * c0, sol.x)
    sorbed = BULK_DENSITY * AREA * trapezoid(sol.beta * sol.alpha * C0 * c_end / (1 + sol.alpha * C0 * c_end), sol.x)
    net = q * AREA * c0 * t_end - q * AREA * c0 * trapezoid(sol.outlet, t)
    return MassBalance(stored=pore + sorbed, net_inflow=net, sorbed=sorbed / (BULK_DENSITY * AREA * MIDDLE_LAYER))


def sorbed_from_breakthrough(t: np.ndarray, c: np.ndarray, eps_c: float, q: float, C0: float,
                             n_t: int = 4000) -> float:
    """Sorbed amount at the end of a measured breakthrough curve [mg/g], without a transport model."""
    tf = np.linspace(0.0, float(np.max(t)), n_t)
    cf = np.interp(tf, t, c)
    c0 = C0 * (1 / MM3_PER_L)
    net = q * AREA * c0 * trapezoid(1 - cf, tf)
    pore = AREA * c0 * c[-1] * (SAND_LENGTH * POROSITY_SAND + MIDDLE_LAYER * eps_c)
    return float((net - pore) / (BULK_DENSITY * AREA * MIDDLE_LAYER))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Model-free sorbed amount at the end of each breakthrough curve.")
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    df = load_breakthrough(load_config(args.config).data_dir)
    print("exp  porosity  q [mm/min]  C0 [mg/L]  t_end [min]  S_end [mg/g]")
    for k, d in df.groupby("experiment_id"):
        eps_c, q, C0 = d[["porosity", "q_darcy", "C0"]].iloc[0]
        S = sorbed_from_breakthrough(d.t_min.to_numpy(float), d.C_over_C0.to_numpy(float), eps_c, q, C0)
        print(f"{k:>3}  {eps_c:8.3f}  {q:10.3f}  {C0:9.0f}  {d.t_min.max():11.0f}  {S:12.3f}")


if __name__ == "__main__":
    main()
