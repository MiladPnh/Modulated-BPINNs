"""Loss terms of the CoDe-BPINN objective."""
from __future__ import annotations

import math

import pandas as pd
import torch

from .config import (BATCH_AFFINITY, BATCH_AFFINITY_LOG_SD, BATCH_CAPACITY, BULK_DENSITY, CLAY_MASS, COLUMN_FACTOR,
                     DIFFUSION_COEF, LAYER_MASS, LENGTH, MM3_PER_L, POROSITY_SAND, PRIOR_LOG_MEDIAN, PRIOR_LOG_SD,
                     X_INTERFACE_1, X_INTERFACE_2, PriorConfig, TrainConfig, clay_fraction)
from .models import ParameterNetwork, Solver, grouped_forward, sample_theta

# Points per iteration (SI Table 1)
N_PDE, N_DATA, N_BC, N_IC = 2 ** 12, 2 ** 10, 2 ** 12, 2 ** 12
STAGE2_START, STAGE3_START = 2000, 6000


def stage_of(i: int) -> int:
    return 1 if i < STAGE2_START else (2 if i < STAGE3_START else 3)


class Prior:
    """Prior on ln theta given lambda (see ``PriorConfig``)."""

    def __init__(self, cfg: PriorConfig, p_min: torch.Tensor, p_rng: torch.Tensor, device):
        self.cfg, self.p_min, self.p_rng = cfg, p_min, p_rng
        w = cfg.sd_scale
        self.log_median = torch.log(torch.tensor(PRIOR_LOG_MEDIAN, device=device))
        self.sd = torch.tensor(PRIOR_LOG_SD, device=device) * w
        if cfg.sd_a_Lc:
            self.sd[1] = cfg.sd_a_Lc * w
        if cfg.name == "batch_affinity":
            self.sd[2] = BATCH_AFFINITY_LOG_SD * w

    def mean(self, lam: torch.Tensor) -> torch.Tensor:
        """Prior mean of ln theta [B, 4] (or [1, 4]) for scaled designs lam [B, 3]."""
        if self.cfg.name == "unconverted_capacity":
            return self.log_median.unsqueeze(0)
        por = lam[:, 0:1] * self.p_rng[0] + self.p_min[0]
        ln_beta = torch.log(COLUMN_FACTOR * BATCH_CAPACITY * clay_fraction(por))
        if self.cfg.name == "batch_affinity":
            return torch.cat([self.log_median[:2].expand(len(lam), 2), torch.full_like(por, math.log(BATCH_AFFINITY)),
                              ln_beta], 1)
        return torch.cat([self.log_median[:3].expand(len(lam), 3), ln_beta], 1)

    def kl(self, mu: torch.Tensor, L: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
        """KL(N(mu, L L^T) || N(mu_p, diag sd^2)), averaged over the batch."""
        pmu, psd = self.mean(lam), self.sd
        inv = 1.0 / psd ** 2
        cov = torch.bmm(L, L.transpose(1, 2))
        kl = 0.5 * ((cov.diagonal(dim1=1, dim2=2) * inv).sum(1) + ((mu - pmu) ** 2 * inv).sum(1) - 4.0
                    + 2 * torch.log(psd).sum() - 2 * torch.log(L.diagonal(dim1=1, dim2=2).clamp(min=1e-12)).sum(1))
        return kl.mean()

    @torch.no_grad()
    def initialise(self, param_net: ParameterNetwork) -> None:
        """Start the parameter network at the prior median for lambda = 0."""
        bias = param_net.net[2].bias
        bias[:4] = self.log_median
        if self.cfg.name in ("adopted", "batch_affinity"):
            bias[3] = math.log(COLUMN_FACTOR * BATCH_CAPACITY * CLAY_MASS[0.371] / LAYER_MASS)
        if self.cfg.name == "batch_affinity":
            bias[2] = math.log(BATCH_AFFINITY)


def normalised_flux(c, c_x, a_L, eps, q):
    """Solute flux divided by q; c_x in 1/mm."""
    return c - (a_L + eps * DIFFUSION_COEF * eps ** (1.0 / 3.0) / q) * c_x


class TrainingProblem:
    """Data, collocation points and prior of a training run."""

    def __init__(self, df: pd.DataFrame, prior_cfg: PriorConfig, train_cfg: TrainConfig, device):
        """df: output of ``data.load_breakthrough``."""
        self.cfg, self.dev, self.cache = train_cfg, device, {}
        lam = df[["porosity", "q_darcy", "C0"]].values
        self.p_min = torch.tensor(lam.min(0), dtype=torch.float32, device=device)
        self.p_rng = torch.tensor(lam.max(0) - lam.min(0), dtype=torch.float32, device=device)
        self.t_max = float(df["t_min"].max())
        self.ramp = torch.ones((), device=device)       # PDE weight ramp
        t = torch.tensor(df[["t_min"]].values, dtype=torch.float32, device=device)
        self.c_obs = torch.tensor(df[["C_over_C0"]].values, dtype=torch.float32, device=device)[:, 0]
        self.lam_obs = (torch.tensor(lam, dtype=torch.float32, device=device) - self.p_min) / self.p_rng
        self.xt_obs = torch.cat([torch.ones_like(t), t / self.t_max], 1)
        anchors = torch.tensor(df[["porosity", "q_darcy", "C0"]].drop_duplicates().values, dtype=torch.float32,
                               device=device)
        self.anchors = (anchors - self.p_min) / self.p_rng       # the nine experimental designs
        self.x1, self.x2 = X_INTERFACE_1 / LENGTH, X_INTERFACE_2 / LENGTH

        # fixed collocation points; half of the designs from a Sobol sequence, half from the experiments
        sob_p = torch.quasirandom.SobolEngine(3, scramble=True)
        sob_x = torch.quasirandom.SobolEngine(2, scramble=True)
        self.lam_sobol = sob_p.draw(N_PDE // 2).to(device)
        d = [sob_x.draw(N_PDE).to(device) for _ in range(6)]
        self.xt_s1 = torch.stack([d[0][:, 0] * self.x1, d[0][:, 1]], 1)
        self.xt_mid = torch.stack([d[1][:, 0] * (self.x2 - self.x1) + self.x1, d[1][:, 1]], 1)
        self.xt_s2 = torch.stack([d[2][:, 0] * (1 - self.x2) + self.x2, d[2][:, 1]], 1)
        self.xt_ic = torch.stack([d[3][:, 0], torch.zeros(N_IC, device=device)], 1)
        self.xt_in = torch.stack([torch.zeros(N_BC, device=device), d[4][:, 1] * (1 - 1e-3) + 1e-3], 1)
        self.xt_out = torch.stack([torch.ones(N_BC, device=device), d[5][:, 1]], 1)
        x = self.xt_ic[:, 0]
        self.ic_masks = torch.stack([x < self.x1, (x >= self.x1) & (x < self.x2), x >= self.x2]).float()
        self.ic_w = self.ic_masks.sum(1) / N_IC

        self.n_int = train_cfg.n_interface
        self.prior = Prior(prior_cfg, self.p_min, self.p_rng, device)
        c = train_cfg
        self.weights = dict(data=c.w_data, ic=c.w_initial, bc_in=c.w_inlet, bc_out=c.w_outlet, int=c.w_interface)

    def phys(self, lam):
        p = lam * self.p_rng + self.p_min
        return p[:, 0], p[:, 1], p[:, 2]

    def losses(self, solver: Solver, param_net: ParameterNetwork, stage: int):
        """All loss terms of one iteration."""
        dev, cfg = self.dev, self.cfg
        lam = torch.cat([self.lam_sobol, self.anchors[torch.randint(0, len(self.anchors), (N_PDE // 2,), device=dev)]])
        # (kind, sub-network, coordinates, designs); one weight sample per group
        groups = [("in", 0, self.xt_in, lam), ("ic", 0, self.xt_ic, lam), ("ic", 1, self.xt_ic, lam),
                  ("ic", 2, self.xt_ic, lam), ("out", 2, self.xt_out, lam)]
        if stage >= 2:
            idx = torch.randint(0, len(self.c_obs), (N_DATA,), device=dev)
            c_obs = self.c_obs[idx]
            groups.append(("data", 2, self.xt_obs[idx], self.lam_obs[idx]))
        if stage == 3:
            t_int = torch.rand(self.n_int, device=dev)
            lam_int = lam[torch.randint(0, N_PDE, (self.n_int,), device=dev)]
            xt1 = torch.stack([torch.full_like(t_int, self.x1), t_int], 1)
            xt2 = torch.stack([torch.full_like(t_int, self.x2), t_int], 1)
            groups += [("i1", 0, xt1, lam_int), ("i1", 1, xt1, lam_int), ("i2", 1, xt2, lam_int), ("i2", 2, xt2, lam_int),
                       ("pde", 0, self.xt_s1, lam), ("pde", 1, self.xt_mid, lam), ("pde", 2, self.xt_s2, lam)]
        X = torch.zeros(len(groups), N_PDE, 5, device=dev)
        for g, (_, _, xt, lm) in enumerate(groups):
            X[g, :len(xt)] = torch.cat([xt, lm], 1)
        X.requires_grad_(True)
        if stage not in self.cache:          # built eagerly, reused inside CUDA graphs
            self.cache[stage] = (torch.tensor([g[1] for g in groups], device=dev),
                                 torch.stack([self.ic_w[g[1]] if g[0] == "ic" else torch.ones((), device=dev)
                                              for g in groups]))
        net_idx, kl_mult = self.cache[stage]
        mu, sd, kl_w = grouped_forward(solver, X, net_idx)
        dX = torch.autograd.grad(mu.sum(), X, create_graph=True)[0]
        cx_n, ct_n = dX[..., 0], dX[..., 1]               # derivatives in scaled coordinates
        cxx_n = torch.autograd.grad(cx_n.sum(), X, create_graph=True)[0][..., 0] if stage == 3 else None
        cx = cx_n / LENGTH
        out = {}
        por, q, C0 = self.phys(lam)
        if stage == 3:
            m_th, L_th, th = sample_theta(param_net, lam)
            out["kl_params"] = self.prior.kl(m_th, L_th, lam)
        a_Ls = th[:, 0].detach() if stage == 3 else torch.full_like(q, 2.0)

        pde, ic = 0.0, 0.0
        for g, (kind, k, xt, lm) in enumerate(groups):
            n = len(xt)
            c = mu[g, :n]
            if kind == "in":
                r = normalised_flux(c, cx[g, :n], a_Ls, POROSITY_SAND, q) - 1.0
                out["bc_in"] = (r ** 2).mean()
            elif kind == "out":
                out["bc_out"] = (cx_n[g, :n] ** 2).mean()
            elif kind == "ic":
                ic = ic + self.ic_w[k] * (self.ic_masks[k] * c ** 2).sum() / self.ic_masks[k].sum()
            elif kind == "data":
                s = (sd[g, :n] ** 2 + cfg.noise_floor ** 2).sqrt()
                out["data"] = (0.5 * ((c_obs - c) / s) ** 2 + torch.log(s) + 0.5 * math.log(2 * math.pi)).mean()
            elif kind == "pde":
                eps = torch.full_like(q, POROSITY_SAND) if k != 1 else por
                aL = th[:, 0] if k != 1 else th[:, 1]
                if k == 1:
                    al, be = th[:, 2], th[:, 3]
                    R = 1.0 + (BULK_DENSITY / eps) * (al * be * MM3_PER_L) / ((1.0 + al * C0 * c.abs()) ** 2 + 1e-6)
                else:
                    R = 1.0
                v = q / eps
                D = aL * v.abs() + DIFFUSION_COEF * eps ** (1.0 / 3.0)
                res = ct_n[g, :n] * (1.0 / self.t_max) * R - D * cxx_n[g, :n] / LENGTH ** 2 + v * cx[g, :n]
                res = res * self.t_max / R
                pde = pde + (res ** 2).mean()
        out["ic"] = ic
        if stage == 3:
            pi, qi, _ = self.phys(lam_int)
            m_i, L_i, th_i = sample_theta(param_net, lam_int)
            gi = {(kind, k): g for g, (kind, k, _, _) in enumerate(groups) if kind in ("i1", "i2")}
            u = {key: mu[g, :self.n_int] for key, g in gi.items()}
            ux = {key: cx[g, :self.n_int] for key, g in gi.items()}
            eps_k = {0: torch.full_like(qi, POROSITY_SAND), 1: pi, 2: torch.full_like(qi, POROSITY_SAND)}
            aL_k = {0: th_i[:, 0], 1: th_i[:, 1], 2: th_i[:, 0]}

            def flux(key):
                k = key[1]
                return normalised_flux(u[key], ux[key], aL_k[k], eps_k[k], qi)

            out["int_u"] = ((u[("i1", 0)] - u[("i1", 1)]) ** 2).mean() + ((u[("i2", 1)] - u[("i2", 2)]) ** 2).mean()
            out["int_flux"] = (((flux(("i1", 0)) - flux(("i1", 1))) ** 2).mean()
                               + ((flux(("i2", 1)) - flux(("i2", 2))) ** 2).mean())
            out["int"] = out["int_u"] + cfg.gamma * out["int_flux"]
            out["pde"] = pde
        out["kl_weights"] = (kl_mult * kl_w).sum()
        w = dict(self.weights, pde=cfg.w_pde * self.ramp)
        recon = sum(w[k] * out[k] for k in ("data", "pde", "ic", "bc_in", "bc_out", "int") if k in out)
        if stage == 3:
            recon = recon + cfg.w_theta * out["kl_params"]
        return recon, out["kl_weights"], out
