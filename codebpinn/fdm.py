"""Finite-volume reference solver (FDM) for the three-layer column."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import diags

from .config import (BULK_DENSITY, DIFFUSION_COEF, LENGTH, MM3_PER_L, POROSITY_SAND, X_INTERFACE_1,
                     X_INTERFACE_2)

NX = 100            # nodes used in the paper


@dataclass(frozen=True)
class Solution:
    """FDM solution: normalised concentration ``c[node, time]`` and the nodal coefficients."""
    x: np.ndarray
    t: np.ndarray
    c: np.ndarray
    eps: np.ndarray
    D: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray

    @property
    def outlet(self) -> np.ndarray:
        return self.c[-1]


@lru_cache(maxsize=8)
def grid(nx: int = NX) -> tuple[np.ndarray, float, np.ndarray]:
    """Node positions [mm], spacing [mm] and the mask of reactive-layer nodes (21 < x < 71 mm)."""
    x = np.linspace(0.0, LENGTH, nx)
    middle = (x > X_INTERFACE_1) & (x < X_INTERFACE_2)
    return x, x[1] - x[0], middle


@lru_cache(maxsize=8)
def _jac_sparsity(nx: int):
    return diags([1, 1, 1], [-1, 0, 1], shape=(nx, nx))


def coefficients(eps_c: float, q: float, theta: Sequence[float], nx: int = NX):
    """Nodal porosity, dispersion [mm^2/min], face values of eps*D, and nodal Langmuir alpha, beta."""
    a_Ls, a_Lc, alpha, beta = theta
    _, _, middle = grid(nx)
    eps = np.where(middle, eps_c, POROSITY_SAND)
    v = q / eps
    D = np.where(middle, a_Lc, a_Ls) * v + DIFFUSION_COEF * eps ** (1 / 3)
    eD = eps * D
    eD_face = 2 * eD[:-1] * eD[1:] / (eD[:-1] + eD[1:])
    return eps, D, eD_face, np.where(middle, alpha, 0.0), np.where(middle, beta, 0.0)


def solve(eps_c: float, q: float, C0: float, theta: Sequence[float], t_eval: np.ndarray, nx: int = NX,
          rtol: float = 1e-5, atol: float | None = None) -> Solution:
    """Solve the column for one design and theta = (a_Ls, a_Lc, alpha, beta)."""
    x, dx, _ = grid(nx)
    eps, D, eD_face, alpha, beta = coefficients(eps_c, q, theta, nx)

    def rhs(t, c):
        flux = q * c[:-1] - eD_face * (c[1:] - c[:-1]) / dx
        R = 1.0 + (BULK_DENSITY / eps) * (alpha * beta * MM3_PER_L) / (1.0 + alpha * C0 * np.abs(c)) ** 2
        dc = np.empty_like(c)
        dc[1:-1] = (flux[:-1] - flux[1:]) / dx
        dc[0] = (q - flux[0]) / (dx / 2)
        dc[-1] = (flux[-1] - q * c[-1]) / (dx / 2)
        return dc / (eps * R)

    t_eval = np.asarray(t_eval, dtype=float)
    kw = dict(method="Radau", t_eval=t_eval, rtol=rtol, jac_sparsity=_jac_sparsity(nx))
    if atol is not None:
        kw["atol"] = atol
    sol = solve_ivp(rhs, (0.0, t_eval.max()), np.zeros(nx), **kw)
    if not sol.success or sol.y.shape[1] != len(t_eval):
        raise RuntimeError(f"FDM integration failed: {sol.message}")
    return Solution(x=x, t=t_eval, c=sol.y, eps=eps, D=D, alpha=alpha, beta=beta)


def outlet(eps_c: float, q: float, C0: float, theta: Sequence[float], t_eval: np.ndarray, nx: int = NX,
           **kw) -> np.ndarray:
    """Outlet breakthrough curve C(L, t) / C0."""
    return solve(eps_c, q, C0, theta, t_eval, nx=nx, **kw).outlet


def field(args) -> np.ndarray:
    """Concentration field [time, node] for one parameter draw; NaN if the integration fails."""
    eps_c, q, C0, theta, t_eval, *rest = args
    nx = rest[0] if rest else NX
    try:
        return solve(eps_c, q, C0, theta, t_eval, nx=nx).c.T
    except Exception:
        return np.full((len(t_eval), nx), np.nan)
