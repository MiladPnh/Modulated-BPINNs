"""Train the CoDe-BPINN (solver and parameter network)."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .config import REPO_ROOT, load_config
from .data import load_breakthrough
from .losses import STAGE2_START, STAGE3_START, TrainingProblem, stage_of
from .models import HISTORY_FILE, PARAM_FILE, SOLVER_FILE, ParameterNetwork, Solver

LR, MIN_LR, WARMUP = 1e-3, 1e-4, 1000
KL_START, KL_W0 = 15000, 1e-6
WEIGHT_DECAY_SOLVER, WEIGHT_DECAY_PARAM = 1e-4, 0.0
CLIP_NORM = 1.0


class CAAdamW:
    """AdamW with a curvature-aware gradient correction."""

    def __init__(self, groups, lr, betas=(0.9, 0.999), eps=1e-8, beta_a=0.9, alpha_base=0.01):
        self.lr, self.b1, self.b2, self.eps, self.beta_a, self.alpha_base = lr, *betas, eps, beta_a, alpha_base
        self.wd, self.state = {}, {}
        for params, wd in groups:
            for p in params:
                self.wd[p] = wd
                self.state[p] = dict(step=torch.zeros((), device=p.device),
                                     **{k: torch.zeros_like(p) for k in ("m", "v", "pg", "pt", "a")})

    @torch.no_grad()
    def step(self, params):
        for p in params:
            g, s = p.grad, self.state[p]
            s["step"] += 1
            k = s["step"]
            first = k == 1
            g_diff = g - s["pg"]
            s_k = p - s["pt"]
            a_new = torch.where(first, s["a"], s["a"] * self.beta_a + (1 - self.beta_a) * g_diff)
            kappa = (s_k * g_diff).sum() / ((s_k * s_k).sum() + 1e-10)
            g_t = torch.where(first, g, g + self.alpha_base * (1 + torch.tanh(-kappa)) * a_new)
            s["a"].copy_(a_new)
            s["pg"].copy_(g)
            s["pt"].copy_(p)
            s["m"].mul_(self.b1).add_(g_t, alpha=1 - self.b1)
            s["v"].mul_(self.b2).addcmul_(g_t, g_t, value=1 - self.b2)
            if self.wd[p]:
                p.sub_(p * (self.lr * self.wd[p]))
            denom = s["v"].sqrt() / torch.sqrt(1 - self.b2 ** k) + self.eps
            p.sub_((self.lr / (1 - self.b1 ** k)) * s["m"] / denom)


def lr_factor(i: int, n_total: int) -> float:
    if i < WARMUP:
        return i / max(1, WARMUP)
    if i > n_total:
        return MIN_LR / LR
    prog = (i - WARMUP) / max(1, n_total - WARMUP)
    return (MIN_LR + (LR - MIN_LR) * 0.5 * (1 + math.cos(math.pi * prog))) / LR


def kl_weight(i: int, n_total: int, final: float) -> float:
    return KL_W0 if i < KL_START else KL_W0 + (i - KL_START) / (n_total - KL_START) * (final - KL_W0)


def pde_ramp_factor(i: int, ramp: int) -> float:
    """PDE weight factor, log-linear from 1e-4 to 1 over ``ramp`` iterations."""
    if ramp <= 0:
        return 1.0
    return min(1.0, 10.0 ** (-4.0 * (1.0 - max(0, i - STAGE3_START) / ramp)))


HISTORY_TERMS = ("total", "data", "pde", "ic", "bc_in", "bc_out", "int", "int_u", "int_flux", "kl_weights", "kl_params")


def train(cfg, out: Path, device: str, iterations: int | None = None, stop_at: int | None = None) -> dict:
    tc = cfg.train
    n = iterations or tc.iterations
    last = n - 1 if stop_at is None else min(stop_at, n - 1)
    dev = torch.device(device)
    use_graphs = tc.cuda_graphs and dev.type == "cuda"
    torch.manual_seed(tc.seed)
    np.random.seed(tc.seed)
    torch.set_float32_matmul_precision("high")
    out.mkdir(parents=True, exist_ok=True)

    prob = TrainingProblem(load_breakthrough(cfg.data_dir), cfg.prior, tc, dev)
    solver = Solver(rho_init=tc.rho_init).to(dev)
    param_net = ParameterNetwork().to(dev)
    prob.prior.initialise(param_net)
    sp, pp = list(solver.parameters()), list(param_net.parameters())
    lr_t = torch.zeros((), device=dev)
    klw_t = torch.zeros((), device=dev)
    opt = CAAdamW([(sp, WEIGHT_DECAY_SOLVER), (pp, WEIGHT_DECAY_PARAM)], lr_t)

    def train_step(stage):
        params = sp + pp if stage == 3 else sp
        for p in params:
            if p.grad is not None:
                p.grad.zero_()
        recon, kl_total, terms = prob.losses(solver, param_net, stage)
        total = recon + klw_t * kl_total
        total.backward()
        for p in params:                     # skip non-finite gradient entries
            if p.grad is not None:
                p.grad.nan_to_num_(0.0, 0.0, 0.0)
        torch.nn.utils.clip_grad_norm_(params, max_norm=CLIP_NORM)
        opt.step(params)
        terms["total"] = total
        return {k: (v.detach() if torch.is_tensor(v) else torch.tensor(v, device=dev)) for k, v in terms.items()}

    hist = {k: [] for k in ("iteration", "seconds", *HISTORY_TERMS, "theta_ln_mean", "theta_ln_sd",
                            "corr_ln_alpha_ln_beta")}
    meta = dict(config=cfg.to_dict(), iterations=n, stop_at=last, device=str(dev),
                gpu=torch.cuda.get_device_name(dev) if dev.type == "cuda" else None, torch=torch.__version__)

    def save():
        torch.save(solver.state_dict(), out / SOLVER_FILE)
        torch.save(param_net.state_dict(), out / PARAM_FILE)
        with open(out / HISTORY_FILE, "w", encoding="utf-8") as fh:
            json.dump(dict(meta, history=hist), fh)

    graphs, statics = {}, {}
    side = torch.cuda.Stream() if use_graphs else None
    t0 = time.time()
    for i in range(last + 1):
        stage = stage_of(i)
        lr_t.fill_(LR * lr_factor(i, n))
        klw_t.fill_(kl_weight(i, n, tc.kl_weight_final))
        if tc.pde_ramp > 0:
            prob.ramp.fill_(pde_ramp_factor(i, tc.pde_ramp))
        if not use_graphs:
            res = train_step(stage)
        elif stage in graphs:
            graphs[stage].replay()
            res = statics[stage]
        elif i < {1: 0, 2: STAGE2_START, 3: STAGE3_START}[stage] + 3:     # warm-up on a side stream
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                res = train_step(stage)
            torch.cuda.current_stream().wait_stream(side)
        else:                                                             # capture once, then replay
            torch.cuda.synchronize()
            graphs[stage] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graphs[stage]):
                statics[stage] = train_step(stage)
            graphs[stage].replay()
            res = statics[stage]
        if i % tc.log_every == 0 or i == last:
            with torch.no_grad():
                mu, L = param_net(torch.zeros(1, 3, device=dev))
                cov = (L @ L.transpose(1, 2))[0]
                sd = cov.diagonal().sqrt()
            hist["iteration"].append(i)
            hist["seconds"].append(time.time() - t0)
            for k in HISTORY_TERMS:
                hist[k].append(float(res[k]) if k in res else 0.0)
            hist["theta_ln_mean"].append(mu[0].tolist())
            hist["theta_ln_sd"].append(sd.tolist())
            hist["corr_ln_alpha_ln_beta"].append(float(cov[2, 3] / (sd[2] * sd[3])))
            print(f"it {i:6d} stage {stage} {time.time() - t0:7.1f}s | total {hist['total'][-1]:.3e} "
                  f"data {hist['data'][-1]:.3e} pde {hist['pde'][-1]:.3e} int {hist['int'][-1]:.3e} "
                  f"inlet {hist['bc_in'][-1]:.3e} initial {hist['ic'][-1]:.2e} | theta at lambda_min "
                  f"{np.round(np.exp(mu[0].cpu().numpy()), 5).tolist()} corr(ln alpha, ln beta) "
                  f"{hist['corr_ln_alpha_ln_beta'][-1]:+.3f}", flush=True)
        if i % tc.save_every == 0 or i == last:
            save()
    meta["minutes"] = (time.time() - t0) / 60
    save()
    print(f"done {last + 1} iterations in {meta['minutes']:.1f} min -> {out}", flush=True)
    return dict(meta, history=hist)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/paper.yaml")
    parser.add_argument("--out", default=None, help="output directory (default: runs/<config name>)")
    parser.add_argument("--iterations", type=int, default=None, help="override train.iterations (e.g. a short test)")
    parser.add_argument("--stop-at", type=int, default=None,
                        help="stop after this iteration; the learning-rate and KL schedules still follow --iterations")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    out = Path(args.out) if args.out else REPO_ROOT / "runs" / cfg.name
    train(cfg, out, args.device, args.iterations, args.stop_at)


if __name__ == "__main__":
    main()
