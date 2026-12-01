"""Bayesian XPINN solver and parameter network."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import LENGTH, X_INTERFACE_1, X_INTERFACE_2

SUBNETS = ("net_sand1", "net_clay", "net_sand2")
SOLVER_FILE, PARAM_FILE, HISTORY_FILE = "solver.pth", "parameter_network.pth", "history.json"


class BayesianDense(nn.Module):
    """Dense layer with a mean-field Gaussian posterior on kernel and bias."""

    def __init__(self, n_in: int, n_out: int, rho_init: float = -6.0):
        super().__init__()
        self.kernel_mu = nn.Parameter(torch.empty(n_in, n_out))
        self.kernel_rho = nn.Parameter(torch.empty(n_in, n_out))
        self.bias_mu = nn.Parameter(torch.empty(n_out))
        self.bias_rho = nn.Parameter(torch.empty(n_out))
        nn.init.xavier_normal_(self.kernel_mu)
        nn.init.zeros_(self.bias_mu)
        nn.init.normal_(self.kernel_rho, mean=rho_init, std=0.25)
        nn.init.normal_(self.bias_rho, mean=rho_init, std=0.25)

    def sample_forward(self, x: torch.Tensor, activation: bool) -> torch.Tensor:
        """x @ w + b with one weight sample (kernel drawn first, then bias)."""
        w = self.kernel_mu + (F.softplus(self.kernel_rho) + 1e-6) * torch.randn_like(self.kernel_mu)
        b = self.bias_mu + (F.softplus(self.bias_rho) + 1e-6) * torch.randn_like(self.bias_mu)
        y = x @ w + b
        return F.silu(y) if activation else y


class SubdomainNetwork(nn.Module):
    """Bayesian network of one layer (residual hidden layers, 2 outputs)."""

    def __init__(self, width: int = 100, depth: int = 2, n_in: int = 5, rho_init: float = -6.0):
        super().__init__()
        torch.randn(2, 16)  # unused draw of the original code; keeps the initial weights of the paper's runs
        self.input_layer = BayesianDense(n_in, width, rho_init)
        self.hidden_layers = nn.ModuleList([BayesianDense(width, width, rho_init) for _ in range(depth)])
        self.output_layer = BayesianDense(width, 2, rho_init)

    def layers(self) -> list[BayesianDense]:
        return [self.input_layer, *self.hidden_layers, self.output_layer]

    def sample_forward(self, inp: torch.Tensor, noise: bool = False) -> torch.Tensor:
        """One weight sample: concentration [N, 1], or the predictive noise sd [N, 1] if ``noise``."""
        x = self.input_layer.sample_forward(inp, True)
        for layer in self.hidden_layers:
            x = layer.sample_forward(x, True) + x
        h = self.output_layer.sample_forward(x, False)
        if noise:
            return F.softplus(h[:, 1:2]) + 1e-6
        return 1.01 * torch.sigmoid(h[:, :1]) - 0.005


class Solver(nn.Module):
    """Bayesian XPINN solver: three sub-networks stitched at x = 21 mm and x = 71 mm."""

    def __init__(self, width: int = 100, depth: int = 2, rho_init: float = -6.0):
        super().__init__()
        self.net_sand1 = SubdomainNetwork(width, depth, rho_init=rho_init)
        self.net_clay = SubdomainNetwork(width, depth, rho_init=rho_init)
        self.net_sand2 = SubdomainNetwork(width, depth, rho_init=rho_init)

    def nets(self) -> tuple[SubdomainNetwork, SubdomainNetwork, SubdomainNetwork]:
        return self.net_sand1, self.net_clay, self.net_sand2

    def sample(self, xt: torch.Tensor, lam: torch.Tensor, noise: bool = False) -> torch.Tensor:
        """One weight sample of the stitched solution at scaled xt [N, 2], lam [1 or N, 3]."""
        inp = torch.cat([xt, lam.expand(len(xt), 3)], 1)
        x = xt[:, :1]
        m1, m2, m3 = (net.sample_forward(inp, noise) for net in self.nets())
        return torch.where(x < X_INTERFACE_1 / LENGTH, m1, torch.where(x > X_INTERFACE_2 / LENGTH, m3, m2))[:, 0]

    def outlet_noise(self, xt: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
        """Learned noise sd of the outlet sub-network, one weight sample: [N]."""
        return self.net_sand2.sample_forward(torch.cat([xt, lam.expand(len(xt), 3)], 1), noise=True)[:, 0]


def grouped_forward(solver: Solver, X: torch.Tensor, net_idx: torch.Tensor):
    """Training forward pass of G groups of points at once, each with its own weight sample."""
    per_layer = list(zip(*[n.layers() for n in solver.nets()]))
    h, kl = X, X.new_zeros(X.shape[0])
    for j, layer in enumerate(per_layer):
        km = torch.stack([l.kernel_mu for l in layer])[net_idx]
        ks = F.softplus(torch.stack([l.kernel_rho for l in layer])[net_idx]) + 1e-6
        bm = torch.stack([l.bias_mu for l in layer])[net_idx]
        bs = F.softplus(torch.stack([l.bias_rho for l in layer])[net_idx]) + 1e-6
        ek, eb = torch.randn_like(ks), torch.randn_like(bs)
        w, b = km + ks * ek, bm + bs * eb
        # ln q(w) - ln N(w; 0, 1)
        kl = kl + (0.5 * (w ** 2 - ek ** 2) - torch.log(ks)).sum((1, 2)) + (0.5 * (b ** 2 - eb ** 2) - torch.log(bs)).sum(1)
        y = torch.baddbmm(b.unsqueeze(1), h, w)
        h = F.silu(y) if j == 0 else (F.silu(y) + h if j < len(per_layer) - 1 else y)
    return 1.01 * torch.sigmoid(h[..., 0]) - 0.005, F.softplus(h[..., 1]) + 1e-6, kl


class ParameterNetwork(nn.Module):
    """lambda (scaled, [B, 3]) -> mean [B, 4] and Cholesky factor [B, 4, 4] of ln theta."""

    def __init__(self, n_in: int = 3, hidden: int = 8):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Linear(hidden, 14))
        self.register_buffer("tril_indices", torch.tril_indices(row=4, col=4, offset=0))
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def _cholesky(self, raw: torch.Tensor) -> torch.Tensor:
        L = torch.zeros(raw.shape[0], 4, 4, device=raw.device)
        L[:, self.tril_indices[0], self.tril_indices[1]] = raw[:, 4:]
        d = L.diagonal(dim1=1, dim2=2)
        return L + torch.diag_embed(F.softplus(d) - d)

    def forward(self, lam: torch.Tensor):
        raw = self.net(lam)
        return raw[:, :4], self._cholesky(raw)

    @torch.no_grad()
    def sample(self, lam: torch.Tensor, n: int) -> np.ndarray:
        """n draws of theta [n, 4] for one design lam [1, 3] (scaled)."""
        h = F.silu(lam @ self.net[0].weight.T + self.net[0].bias)
        raw = h @ self.net[2].weight.T + self.net[2].bias
        L = self._cholesky(raw)
        return torch.exp(raw[0, :4] + (L[0] @ torch.randn(4, n, device=lam.device)).T).cpu().numpy()

    @torch.no_grad()
    def moments(self, lam: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """Mean [B, 4] and covariance [B, 4, 4] of ln theta."""
        mu, L = self(lam)
        return mu.cpu().numpy(), (L @ L.transpose(1, 2)).cpu().numpy()


def sample_theta(param_net: ParameterNetwork, lam: torch.Tensor):
    """One draw of theta per row of lam (training): mean, Cholesky factor and theta [B, 4]."""
    mu, L = param_net(lam)
    log_theta = mu.unsqueeze(2) + torch.bmm(L, torch.randn(mu.shape[0], 4, 1, device=lam.device))
    return mu, L, torch.exp(log_theta.squeeze(2).clamp(-15.0, 8.0))


# unused tensors stored in the paper's checkpoints
_UNUSED_KEYS = ("embedding._B", "centers", "radii")


def _clean(state: dict) -> dict:
    return {k: v for k, v in state.items() if not k.endswith(_UNUSED_KEYS)}


def load_trained(run_dir: str | Path, device: str = "cpu") -> tuple[Solver, ParameterNetwork, dict]:
    """Trained solver, parameter network and history of a run."""
    run_dir = Path(run_dir)
    solver, param_net = Solver(), ParameterNetwork()
    solver.load_state_dict(_clean(torch.load(run_dir / SOLVER_FILE, map_location="cpu", weights_only=True)))
    param_net.load_state_dict(_clean(torch.load(run_dir / PARAM_FILE, map_location="cpu", weights_only=True)))
    for p in (*solver.parameters(), *param_net.parameters()):
        p.requires_grad_(False)
    meta = {}
    if (run_dir / HISTORY_FILE).exists():
        with open(run_dir / HISTORY_FILE, encoding="utf-8") as fh:
            meta = json.load(fh)
    return solver.to(device).eval(), param_net.to(device).eval(), meta


def noise_floor(meta: dict) -> float:
    """Noise floor used in training (from the run's history.json)."""
    return float(meta.get("config", {}).get("train", {}).get("noise_floor", 0.0))
