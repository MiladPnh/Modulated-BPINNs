"""Least-squares calibration of the FDM reference solver, one experiment at a time.

Additional analysis, not reported in the paper (see extras/README.md)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from codebpinn import fdm
from codebpinn.config import PARAM_NAMES, PRIOR_LOG_MEDIAN, REPO_ROOT, load_config, resolve
from codebpinn.data import load_breakthrough
from codebpinn.massbalance import sorbed_from_breakthrough

LO = np.log([0.05, 0.05, 1e-7, 1e-2])
HI = np.log([200.0, 200.0, 1.0, 1e4])


def calibrate(cfg, lc) -> list[dict]:
    with open(resolve(lc.starts)) as fh:
        starts = {r["exp"]: np.log([r["best_fit"][k] for k in PARAM_NAMES]) for r in json.load(fh)["starts"]}
    prior = np.log(PRIOR_LOG_MEDIAN)
    fix = lc.fix_a_Ls or 0.0
    free = slice(1, 4) if fix > 0 else slice(0, 4)
    names = list(PARAM_NAMES[free])
    rows = []
    for k, d in load_breakthrough(cfg.data_dir).groupby("experiment_id"):
        k = int(k)
        if lc.experiments and k not in lc.experiments:
            continue
        eps, C0, q = float(d.porosity.iloc[0]), float(d.C0.iloc[0]), float(d.q_darcy.iloc[0])
        t, obs = d.t_min.to_numpy(float), d.C_over_C0.to_numpy(float)

        def full(z):
            return np.concatenate([[np.log(fix)], z]) if fix > 0 else z

        def resid(z):
            try:
                return fdm.outlet(eps, q, C0, np.exp(full(z)), t, nx=cfg.fdm.nx) - obs
            except Exception:
                return np.full(len(t), 1.0)

        best = None
        for z0 in (starts.get(k, prior), prior):
            r = least_squares(resid, np.clip(z0, LO + 1e-3, HI - 1e-3)[free], bounds=(LO[free], HI[free]), diff_step=1e-3,
                              x_scale=1.0, xtol=1e-8, ftol=1e-10, max_nfev=400)
            if best is None or r.cost < best.cost:
                best = r
        n, J = len(t), best.jac
        rss = float(2 * best.cost)
        cov = rss / (n - best.x.size) * np.linalg.pinv(J.T @ J)
        sd = np.sqrt(np.clip(np.diag(cov), 0, None))
        corr = cov / np.outer(sd, sd)
        th = np.exp(full(best.x))
        rows.append(dict(exp=k, q=q, C0=C0, eps=eps, n_obs=n, fixed_aLs=fix or None,
                         best_fit=dict(zip(PARAM_NAMES, th.tolist())), rmse=float(np.sqrt(rss / n)), fitted=names,
                         sd_ln=dict(zip(names, sd.tolist())), alpha_beta=float(th[2] * th[3]),
                         S=float(th[2] * th[3] * C0 / (1 + th[2] * C0)),
                         S_data=sorbed_from_breakthrough(t, obs, eps, q, C0),
                         corr_ln=np.round(corr, 3).tolist(), nfev=int(best.nfev), status=int(best.status)))
        ia, ib = names.index("alpha"), names.index("beta")
        print(f"exp {k}: aLs {th[0]:.2f} aLc {th[1]:.2f} alpha {th[2]:.2e} beta {th[3]:.2f} | S {rows[-1]['S']:.3f} "
              f"(data {rows[-1]['S_data']:.3f}) | RMSE {rows[-1]['rmse']:.4f} | sd(ln) {' '.join(f'{x:.2f}' for x in sd)} "
              f"| corr(ln alpha, ln beta) {corr[ia, ib]:+.2f} | nfev {best.nfev}", flush=True)
    return rows


def si_table_rows(rows: list[dict]) -> str:
    def sci(v):
        m, e = f"{v:.2e}".split("e")
        return f"${m} \\times 10^{{{int(e)}}}$"

    out = []
    for r in rows:
        if r["exp"] == 8:
            continue
        b = r["best_fit"]
        rho = r["corr_ln"][r["fitted"].index("alpha")][r["fitted"].index("beta")]
        out.append(f"{r['exp']} & {r['q']:.2f} & {r['C0']:.0f} & {r['eps']:.3f} & {b['a_Ls']:.1f} & {b['a_Lc']:.1f} & "
                   f"{sci(b['alpha'])} & {b['beta']:.2f} & {r['S']:.3f} & {r['S_data']:.3f} & {r['rmse']:.3f} & "
                   f"${rho:.2f}$ \\\\")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--starts", default="extras/configs/lsq_starts.json",
                        help="first starting point per experiment (the second is the prior median)")
    parser.add_argument("--experiments", type=int, nargs="*", default=None, help="default: all nine")
    parser.add_argument("--fix-a-Ls", type=float, default=None, help="hold the sand dispersivity at this value [mm]")
    parser.add_argument("--out", default=None, help="output directory (default: runs/lsq)")
    args = parser.parse_args(argv)
    cfg = load_config(REPO_ROOT / "configs" / "paper.yaml")
    out = Path(args.out) if args.out else REPO_ROOT / "runs" / "lsq"
    out.mkdir(parents=True, exist_ok=True)
    lc = argparse.Namespace(starts=args.starts, experiments=args.experiments, fix_a_Ls=args.fix_a_Ls)
    rows = calibrate(cfg, lc)
    with open(out / "lsq.json", "w") as fh:
        json.dump(rows, fh, indent=1)
    (out / "si_table_rows.tex").write_text(si_table_rows(rows) + "\n")
    print(f"-> {out / 'lsq.json'}, {out / 'si_table_rows.tex'}")


if __name__ == "__main__":
    main()
