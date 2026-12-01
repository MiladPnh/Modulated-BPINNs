"""Evaluate a trained CoDe-BPINN against the FDM reference solver and the measured curves."""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from . import fdm
from .config import LENGTH, load_config, relpath
from .data import Scaling, load_breakthrough
from .massbalance import sorbed_from_breakthrough
from .models import load_trained, noise_floor


def coverage(obs, curves, lo=0.025, hi=0.975) -> float:
    a, b = np.quantile(curves, lo, 0), np.quantile(curves, hi, 0)
    return float(np.mean((obs >= a) & (obs <= b)))


@torch.no_grad()
def net_mean(solver, xt, lam, n):
    return torch.stack([solver.sample(xt, lam) for _ in range(n)]).mean(0)


def evaluate(cfg, run_dir: Path, device: str) -> dict:
    ec = cfg.evaluate
    torch.manual_seed(ec.seed)
    np.random.seed(ec.seed)
    solver, pnet, meta = load_trained(run_dir, device)
    df = load_breakthrough(cfg.data_dir)
    sc = Scaling.from_data(df)
    floor = noise_floor(meta)
    xg = fdm.grid(cfg.fdm.nx)[0]
    res, t0 = {"run_dir": relpath(run_dir), "n_fdm": ec.n_fdm, "exps": {}}, time.time()
    with Pool(ec.processes) as pool:
        for k, d in df.groupby("experiment_id"):
            k = int(k)
            eps, q, C0 = (float(d[c].iloc[0]) for c in ("porosity", "q_darcy", "C0"))
            t, obs = d.t_min.to_numpy(float), d.C_over_C0.to_numpy(float)
            lam = torch.tensor(sc.normalize([eps, q, C0])[None], dtype=torch.float32, device=device)
            with torch.no_grad():
                th = pnet.sample(lam, ec.n_fdm)
                xt = torch.tensor(np.stack([np.ones_like(t), t / sc.t_max], 1), dtype=torch.float32, device=device)
                net_out = net_mean(solver, xt, lam, ec.n_weight).cpu().numpy()
                sig_net = torch.stack([solver.outlet_noise(xt, lam) for _ in range(ec.n_weight)]).mean(0)
                sig = np.sqrt(sig_net.cpu().numpy() ** 2 + floor ** 2)
            te = np.linspace(0, t.max(), 400)
            ens = np.array(pool.map(fdm.field, [(eps, q, C0, p, te, cfg.fdm.nx) for p in th]))      # [draw, t, x]
            ok = np.isfinite(ens).all(axis=(1, 2))
            fmean = ens[ok].mean(0)
            fdm_out = np.interp(t, te, fmean[:, -1])
            curves = np.array([np.interp(t, te, e[:, -1]) for e in ens[ok]])                     # [draw, sample time]
            rng = np.random.default_rng(k)
            pred = (curves[None] + sig * rng.standard_normal((20,) + curves.shape)).reshape(-1, len(t))
            S = th[:, 2] * th[:, 3] * C0 / (1 + th[:, 2] * C0)
            r = dict(q=q, C0=C0, eps=eps, fdm_ok=int(ok.sum()),
                     rmse_fdm_vs_data=float(np.sqrt(np.mean((fdm_out - obs) ** 2))),
                     rmse_net_vs_data=float(np.sqrt(np.mean((net_out - obs) ** 2))),
                     theta_median=np.median(th, 0).tolist(),
                     beta_5_95=[float(np.quantile(th[:, 3], 0.05)), float(np.quantile(th[:, 3], 0.95))],
                     corr_ln_alpha_beta=float(np.corrcoef(np.log(th[:, 2]), np.log(th[:, 3]))[0, 1]),
                     S_net=float(np.median(S)), S_data=sorbed_from_breakthrough(t, obs, eps, q, C0),
                     coverage95_param=coverage(obs, curves), coverage95_pred=coverage(obs, pred),
                     noise_sd_median=float(np.median(sig)))
            if k in (1, 9):
                T, X = np.meshgrid(te, xg, indexing="ij")
                xtf = torch.tensor(np.stack([X.ravel() / LENGTH, T.ravel() / sc.t_max], 1), dtype=torch.float32,
                                   device=device)
                cs = net_mean(solver, xtf, lam, ec.n_weight).cpu().numpy().reshape(T.shape)
                r["field_relL2"] = float(np.linalg.norm(cs - fmean) / np.linalg.norm(fmean))
            res["exps"][k] = r
    E = res["exps"]
    core = [k for k in E if k != 8]
    rest = [k for k in core if k != 3]
    res["summary"] = dict(
        note="experiment 8 excluded; RMSE range over experiments 1, 2, 4-7, 9",
        rmse_fdm_vs_data_range=[min(E[k]["rmse_fdm_vs_data"] for k in rest), max(E[k]["rmse_fdm_vs_data"] for k in rest)],
        rmse_fdm_vs_data_exp3=E[3]["rmse_fdm_vs_data"],
        rmse_fdm_vs_data_max=max(E[k]["rmse_fdm_vs_data"] for k in core),
        rmse_net_vs_data_max=max(E[k]["rmse_net_vs_data"] for k in core),
        coverage95_pred_mean=float(np.mean([E[k]["coverage95_pred"] for k in core])),
        coverage95_param_mean=float(np.mean([E[k]["coverage95_param"] for k in core])),
        field_relL2_exp1=E[1]["field_relL2"], field_relL2_exp9=E[9]["field_relL2"],
        S_relerr_max=max(abs(E[k]["S_net"] / E[k]["S_data"] - 1) for k in core))
    res["seconds"] = time.time() - t0
    return res


def print_report(res: dict) -> None:
    s = res["summary"]
    print(f"FDM-vs-data RMSE {s['rmse_fdm_vs_data_range'][0]:.3f}-{s['rmse_fdm_vs_data_range'][1]:.3f} "
          f"(exp 3: {s['rmse_fdm_vs_data_exp3']:.3f}) | coverage95 {s['coverage95_pred_mean']:.2f} | "
          f"field relL2 exp1 {s['field_relL2_exp1']:.3f} exp9 {s['field_relL2_exp9']:.3f} | "
          f"S rel. error max {s['S_relerr_max']:.2f} | {res['seconds']:.0f} s")
    for k in sorted(res["exps"]):
        r = res["exps"][k]
        print(f"  exp{k} q {r['q']:5.2f} C0 {r['C0']:3.0f} eps {r['eps']:.3f} | FDM-vs-data {r['rmse_fdm_vs_data']:.3f} "
              f"net-vs-data {r['rmse_net_vs_data']:.3f} | beta {r['theta_median'][3]:6.2f} alpha "
              f"{r['theta_median'][2]:.2e} aLs {r['theta_median'][0]:5.1f} aLc {r['theta_median'][1]:5.1f} | "
              f"S net {r['S_net']:.3f} data {r['S_data']:.3f} | cover95 param {r['coverage95_param']:.2f} "
              f"pred {r['coverage95_pred']:.2f}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", default="configs/paper.yaml")
    parser.add_argument("--run-dir", default=None, help="trained run (default: the config's checkpoint)")
    parser.add_argument("--out", default=None, help="output JSON (default: RUN_DIR/evaluation.json)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    run_dir = Path(args.run_dir) if args.run_dir else cfg.checkpoint
    res = evaluate(cfg, run_dir, args.device)
    out = Path(args.out) if args.out else run_dir / "evaluation.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print_report(res)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
