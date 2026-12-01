"""Sensitivity of the inferred parameters to the prior (SI Table 4 and SI Fig. 1)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                           # noqa: E402
import numpy as np                                                        # noqa: E402
import seaborn as sns                                                     # noqa: E402
import torch                                                              # noqa: E402

from .config import REPO_ROOT, load_config, resolve                       # noqa: E402
from .data import Scaling, load_breakthrough                              # noqa: E402
from .evaluate import evaluate                                            # noqa: E402
from .models import load_trained                                          # noqa: E402

Q_GRID = np.linspace(1.99, 12.43, 41)
STYLE = {**sns.axes_style("whitegrid", {"axes.grid": True, "grid.linestyle": "--", "axes.edgecolor": ".1"}),
         **sns.plotting_context("paper", font_scale=2.5), "font.family": "serif", "font.serif": ["Times New Roman"],
         "font.size": 20, "axes.linewidth": 2.0}


def q_sweep(pnet, sc: Scaling, n: int = 8000) -> list[list[float]]:
    rows = []
    for q in Q_GRID:
        lam = torch.tensor(sc.normalize([0.371, q, 100.0])[None], dtype=torch.float32)
        torch.manual_seed(0)
        th = pnet.sample(lam, n)
        a, b = th[:, 2], th[:, 3]
        S = a * b * 100 / (1 + a * 100)
        rows.append([np.median(a), np.median(b), np.median(a * b), *np.percentile(S, [2.5, 50, 97.5])])
    return np.array(rows, float).tolist()


def run_metrics(ev: dict) -> tuple[float, float, float, float]:
    """RMSE range (experiments 1, 2, 4-7, 9), RMSE of experiment 3, mean coverage."""
    ex = {int(k): d for k, d in ev["exps"].items() if int(k) != 8}
    f = [d["rmse_fdm_vs_data"] for k, d in ex.items() if k != 3]
    return min(f), max(f), ex[3]["rmse_fdm_vs_data"], float(np.mean([d["coverage95_pred"] for d in ex.values()]))


def at(rows, q):
    return np.array(rows)[int(np.argmin(np.abs(Q_GRID - q)))]


def make_figure(res: dict, S_data, out: Path, dpi: int) -> None:
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(1, 3, figsize=(22, 6))
        net_items = [(lab, r) for lab, r in res.items() if "MCMC" not in lab]
        colors = plt.cm.berlin(np.linspace(0., 1., len(net_items)))
        for (lab, r), c in zip(net_items, colors):
            R, q = np.array(r["rows"]), np.array(r["q"])
            ax[0].plot(q, R[:, 4], "-", color=c, linewidth=2.5, label=lab)
            ax[0].fill_between(q, R[:, 3], R[:, 5], color=c, alpha=0.2)
            ax[1].plot(q, R[:, 0], "-", color=c, linewidth=2.5, label=lab)
            ax[2].plot(q, R[:, 1], "-", color=c, linewidth=2.5, label=lab)
        mc = res["batch affinity (MCMC)"]
        R, q = np.array(mc["rows"]), np.array(mc["q"])
        kw = dict(ls="none", marker="s", markersize=9, color="0.45", markeredgecolor="k", markeredgewidth=0.8,
                  label=r"Prior $\alpha$ center 0.030 L/mg (FDM calibration)")
        ax[0].plot(q, R[:, 4], **kw)
        ax[1].plot(q, R[:, 0], **kw)
        ax[2].plot(q, R[:, 1], **kw)
        ax[0].plot(*zip(*S_data), "o", markersize=10, markerfacecolor="none", markeredgecolor="k", markeredgewidth=1.8,
                   zorder=5, label="Mass balance of measured curves")
        sub = r"{$C_0=100$ mg/L, $\varepsilon_{\Omega_2}=0.371$}"
        ax[0].set_title(r"(a) Sorbed Amount ($S$)" + "\n" + sub, fontsize=20)
        ax[1].set_title(r"(b) Sorption Affinity ($\alpha$)" + "\n" + sub, fontsize=20)
        ax[2].set_title(r"(c) Sorption Capacity ($\beta$)" + "\n" + sub, fontsize=20)
        ax[0].set_ylabel(r"$S$ [mg/g]", fontsize=20)
        ax[1].set_ylabel(r"$\alpha$ [L/mg]", fontsize=20)
        ax[2].set_ylabel(r"$\beta$ [mg/g]", fontsize=20)
        for a_ in ax[1:]:
            a_.set_yscale("log")
        for a_ in ax:
            a_.set_xlabel(r"Darcy Flux $q$ [mm/min]", fontsize=20)
        h, lab = ax[0].get_legend_handles_labels()
        fig.tight_layout(rect=(0, 0.1, 1, 1))
        fig.legend(h, lab, loc="lower center", ncol=3, fontsize=16, frameon=True, bbox_to_anchor=(0.5, -0.04))
        for e in ("png", "pdf"):
            fig.savefig(out / f"prior_sensitivity.{e}", dpi=dpi, bbox_inches="tight", facecolor="white")
        plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", default="configs/prior_sensitivity.yaml")
    parser.add_argument("--out", default=None, help="output directory (default: runs/prior_sensitivity)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        help="device for missing evaluations")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    out = Path(args.out) if args.out else REPO_ROOT / "runs" / "prior_sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    sc = Scaling.from_data(load_breakthrough(cfg.data_dir))

    res, evals, table = {}, [], []
    for run in cfg.sensitivity["runs"]:
        run_dir = resolve(run["checkpoint"])
        ev_path = run_dir / "evaluation.json"
        if not ev_path.exists():
            print(f"evaluating {run_dir}", flush=True)
            with open(ev_path, "w", encoding="utf-8") as fh:
                json.dump(evaluate(load_config(resolve(run["config"])), run_dir, args.device), fh, indent=1)
        with open(ev_path, encoding="utf-8") as fh:
            ev = json.load(fh)
        evals.append(ev)
        _, pnet, _ = load_trained(run_dir, "cpu")
        rows = q_sweep(pnet, sc)
        res[run["label"]] = dict(checkpoint=str(run["checkpoint"]), q=Q_GRID.tolist(), rows=rows)
        lo, hi, e3, cov = run_metrics(ev)
        S = [at(rows, q)[4] for q in (1.99, 4.97, 12.43)]
        a1, b1 = at(rows, 1.99)[0], at(rows, 1.99)[1]
        table.append(f"    {run['table_label']} & $3 \\times 10^{{-3}}$ & {run['beta_centre']} & {run['width']} & "
                     f"{lo:.3f}--{hi:.3f} & {e3:.3f} & {cov * 100:.0f} & {S[0]:.2f} / {S[1]:.2f} / {S[2]:.2f} & "
                     f"${a1 * 1e3:.2f}$ & {b1:.2f} \\\\")

    with open(resolve(cfg.sensitivity["mcmc_table"])) as fh:
        mc = [r for r in json.load(fh) if r["exp"] in (1, 2, 3) and r.get("w", 1.0) == 1.0]
    res["batch affinity (MCMC)"] = dict(
        q=[r["q"] for r in mc],
        rows=[[r["median"]["alpha"], r["median"]["beta"], r["alpha_beta_median"], np.nan, r["S_median"], np.nan]
              for r in mc])
    R = np.array(res["batch affinity (MCMC)"]["rows"])
    table.append(f"    Batch affinity, FDM calibration & 0.030 & 2.06 & 1 ($\\sigma_{{p,3}} = 0.25$) & -- & -- & -- & "
                 f"{R[0, 4]:.2f} / {R[1, 4]:.2f} / {R[2, 4]:.2f} & ${R[0, 0] * 1e3:.1f}$ & {R[0, 1]:.2f} \\\\")

    ev0 = evals[0]["exps"]
    S_data = [(ev0[k]["q"], ev0[k]["S_data"]) for k in ("1", "2", "3")]
    make_figure(res, S_data, out, cfg.figures.dpi)
    with open(out / "prior_sensitivity.json", "w") as fh:
        json.dump(res, fh, indent=1)
    (out / "si_table_rows.tex").write_text("\n".join(table) + "\n")
    for lab, r in res.items():
        R = np.array(r["rows"])
        idx = [0, len(R) // 2, len(R) - 1] if len(R) > 3 else range(len(R))
        print(f"{lab[:60]:60s}", " | ".join(f"q {r['q'][j]:.2f}: S {R[j, 4]:.3f} alpha {R[j, 0]:.2e} beta {R[j, 1]:.2f}"
                                            for j in idx))
    print("\n".join(table))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
