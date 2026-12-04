"""Bayesian calibration of the FDM reference solver (adaptive Metropolis), one experiment at a time.

Additional analysis, not reported in the paper (see extras/README.md)."""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from multiprocessing import Pool
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import minimize

from codebpinn import fdm
from codebpinn.config import (BATCH_CAPACITY, COLUMN_FACTOR, PARAM_NAMES, PRIOR_LOG_MEDIAN, PRIOR_LOG_SD, REPO_ROOT,
                              clay_fraction, load_config, resolve)
from codebpinn.data import load_breakthrough
from codebpinn.massbalance import fdm_mass_balance, sorbed_from_breakthrough

BATCH_AFFINITY = 0.030                           # batch Langmuir affinity K_L [L/mg]
BATCH_AFFINITY_LOG_SD = 0.25
PAPER_CONFIG = REPO_ROOT / "configs" / "paper.yaml"


@dataclass(frozen=True)
class PriorSettings:
    name: str = "adopted"                        # "adopted" or "batch_affinity"
    sd_scale: float = 1.0
    sd_a_Lc: float | None = None

    def __post_init__(self):
        if self.name not in ("adopted", "batch_affinity"):
            raise ValueError(f"unknown prior {self.name!r}")


@dataclass(frozen=True)
class MCMCSettings:
    prior: PriorSettings = field(default_factory=PriorSettings)
    steps: int = 14000               # per chain; the second half is the sample
    widths: tuple[float, ...] = (1.0,)   # prior-width factors (multiply the prior sds)
    chains: int = 4                  # per experiment and width
    experiments: tuple[int, ...] | None = None   # null: all nine
    processes: int | None = None     # null: all CPU cores
    start_profile: str = "extras/configs/mcmc_start_profile.json"   # alpha profiles used for the chain starts


def _read(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    parent = raw.pop("inherit", None)
    if not parent:
        return raw
    base = _read((path.parent / parent).resolve())
    base.get("mcmc", {}).update(raw.get("mcmc", {}))
    return {**raw, **base}


def load_settings(path) -> MCMCSettings:
    """MCMC settings from an extras/configs/mcmc_*.yaml file."""
    m = dict(_read(Path(path).resolve()).get("mcmc", {}))
    if "prior" in m:
        m["prior"] = PriorSettings(**m["prior"])
    return MCMCSettings(**{k: tuple(v) if isinstance(v, list) else v for k, v in m.items()})


LO = np.log([0.05, 0.05, 1e-7, 1e-2])            # box on theta
HI = np.log([200.0, 200.0, 1.0, 1e4])
START_OFFSETS = (-2.0, -0.7, 0.7, 2.0)            # ln alpha shifts of the chain starts (S held fixed)
PROFILE_LN_ALPHA = np.linspace(np.log(1e-5), np.log(3e-2), 19)
SD = np.array(PRIOR_LOG_SD)


def prior_moments(prior: PriorSettings, eps_c: float, w: float) -> tuple[np.ndarray, np.ndarray]:
    """Prior mean and sd of ln theta for one experiment (reactive-layer porosity eps_c) and width factor w."""
    mu = np.log(PRIOR_LOG_MEDIAN)
    sd = w * SD * prior.sd_scale
    if prior.sd_a_Lc:
        sd[1] = w * prior.sd_scale * prior.sd_a_Lc
    if prior.name in ("adopted", "batch_affinity"):
        mu[3] = np.log(COLUMN_FACTOR * BATCH_CAPACITY * float(clay_fraction(eps_c)))
    if prior.name == "batch_affinity":
        mu[2] = np.log(BATCH_AFFINITY)
        sd[2] = w * prior.sd_scale * BATCH_AFFINITY_LOG_SD
    return mu, sd


def to_z(u: np.ndarray, C0: float) -> np.ndarray:
    """Sampler coordinates (.., ln S) to ln theta (.., ln beta); works on [4] or [n, 4]."""
    u = np.asarray(u, float)
    z = u.copy()
    z[..., 3] = u[..., 3] + np.log1p(np.exp(u[..., 2]) * C0) - u[..., 2] - np.log(C0)
    return z


def to_u(z: np.ndarray, C0: float) -> np.ndarray:
    z = np.asarray(z, float)
    u = z.copy()
    u[..., 3] = z[..., 2] + z[..., 3] + np.log(C0) - np.log1p(np.exp(z[..., 2]) * C0)
    return u


def log_posterior(u, eps_c, q, C0, t, obs, mu, sd, nx):
    z = to_z(u, C0)
    if np.any(z < LO) or np.any(z > HI) or not np.all(np.isfinite(z)):
        return -np.inf
    try:
        c = fdm.outlet(eps_c, q, C0, np.exp(z), t, nx=nx)
    except Exception:
        return -np.inf
    rss = float(np.sum((c - obs) ** 2))
    return -0.5 * len(obs) * np.log(rss) - 0.5 * np.sum(((z - mu) / sd) ** 2)


def run_chain(job: dict) -> tuple[int, float, int, float, float]:
    """One adaptive-Metropolis chain; writes ``chain_exp{k}_w{w}_c{c}.npz`` every 500 steps."""
    k, w, c, nsteps, nx = job["exp"], job["w"], job["chain"], job["steps"], job["nx"]
    eps_c, q, C0, t, obs = job["eps"], job["q"], job["C0"], job["t"], job["obs"]
    mu, sd = job["mu"], job["sd"]
    rng = np.random.default_rng(100000 * k + 1000 * int(10 * w) + c)

    def logpost(u):
        return log_posterior(u, eps_c, q, C0, t, obs, mu, sd, nx)

    u = np.array(job["u0"], float)
    lp = logpost(u)
    tries = 0
    while not np.isfinite(lp) and tries < 200:
        u = to_u(0.8 * to_z(u, C0) + 0.2 * mu, C0)
        lp = logpost(u)
        tries += 1

    cov = np.diag((0.05 * np.array([0.5, 0.5, 1.0, 0.1])) ** 2)
    scale, half = 1.0, nsteps // 2
    chain = np.empty((nsteps, 4))
    lps = np.empty(nsteps)
    accepted, window = 0, 0
    t0 = time.time()
    path = os.path.join(job["out"], f"chain_exp{k}_w{w}_c{c}.npz")
    for i in range(nsteps):
        if 0 < i < half and i % 100 == 0:
            rate, window = window / 100, 0
            scale *= 0.6 if rate < 0.15 else (1.4 if rate > 0.4 else 1.0)
            if i >= 500:
                cov = np.cov(chain[max(0, i - 4000):i].T) * (2.38 ** 2 / 4) + 1e-8 * np.eye(4)
        proposal = rng.multivariate_normal(u, scale * cov)
        lp_new = logpost(proposal)
        if np.log(rng.random()) < lp_new - lp:
            u, lp = proposal, lp_new
            window += 1
            accepted += i >= half
        chain[i] = u
        lps[i] = lp
        if (i + 1) % 500 == 0 or i + 1 == nsteps:
            np.savez(path, chain=to_z(chain[:i + 1], C0), chain_u=chain[:i + 1], logpost=lps[:i + 1],
                     acc=accepted / max(1, i + 1 - half), exp=k, w=w, c=c, q=q, eps=eps_c, C0=C0, nx=nx,
                     seconds=time.time() - t0, nsteps=nsteps)
    return k, w, c, accepted / (nsteps - half), time.time() - t0


def profile_alpha(job: dict) -> dict:
    """Least-squares fit of (a_Ls, a_Lc, beta) on a grid of ln alpha."""
    k, eps_c, q, C0, t, obs, nx = job["exp"], job["eps"], job["q"], job["C0"], job["t"], job["obs"], job["nx"]
    lna = PROFILE_LN_ALPHA
    t0 = time.time()

    def rss(z, ln_alpha):
        if np.any(np.abs(z[:2]) > np.log(200)):
            return 1e3
        try:
            c = fdm.outlet(eps_c, q, C0, (np.exp(z[0]), np.exp(z[1]), np.exp(ln_alpha), np.exp(z[2])), t, nx=nx)
        except Exception:
            return 1e3
        return float(np.sum((c - obs) ** 2))

    i0 = int(np.argmin(np.abs(lna - np.log(3e-4))))
    prof: dict[int, dict] = {}
    for direction in (range(i0, len(lna)), range(i0 - 1, -1, -1)):
        z = np.log([2.0, 5.0, 20.0])
        if direction.start != i0:
            z = prof[i0]["z"].copy()
            z[2] += lna[i0] - lna[i0 - 1]
        prev = None
        for i in direction:
            if prev is not None:
                z = prof[prev]["z"].copy()
                z[2] -= lna[i] - lna[prev]
            r = minimize(rss, z, args=(lna[i],), method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-7, maxfev=220))
            prof[i] = dict(z=r.x, rss=float(r.fun))
            prev = i
    rows = [dict(ln_alpha=float(lna[i]), ln_aLs=float(prof[i]["z"][0]), ln_aLc=float(prof[i]["z"][1]),
                 ln_beta=float(prof[i]["z"][2]), rss=prof[i]["rss"]) for i in range(len(lna))]
    return dict(exp=int(k), eps=eps_c, q=q, C0=C0, n=len(obs), profile=rows, seconds=round(time.time() - t0, 1))


def chain_starts(profile: dict, mu: np.ndarray, sd: np.ndarray, n_chains: int) -> list[np.ndarray]:
    """Chain starts: best profile point under the prior, shifted along the alpha-beta trade-off."""
    th = np.array([[p["ln_aLs"], p["ln_aLc"], p["ln_alpha"], p["ln_beta"]] for p in profile["profile"]])
    lp = np.array([-profile["n"] / 2 * np.log(p["rss"]) for p in profile["profile"]])
    lp = lp - 0.5 * np.sum(((th - mu) / sd) ** 2, 1)
    z0 = np.clip(th[int(np.argmax(lp))], LO + 1e-3, HI - 1e-3)
    z0[1] = min(z0[1], np.log(15.0))
    starts = []
    for c in range(n_chains):
        zc = z0.copy()
        zc[2] += START_OFFSETS[c % 4]
        zc[3] -= START_OFFSETS[c % 4]
        starts.append(to_u(np.clip(zc, LO + 1e-3, HI - 1e-3), profile["C0"]))
    return starts


def _experiment_jobs(data_dir, experiments, nx) -> list[dict]:
    jobs = []
    for k, d in load_breakthrough(data_dir).groupby("experiment_id"):
        if experiments and int(k) not in experiments:
            continue
        jobs.append(dict(exp=int(k), eps=float(d.porosity.iloc[0]), q=float(d.q_darcy.iloc[0]),
                         C0=float(d.C0.iloc[0]), t=d.t_min.to_numpy(float), obs=d.C_over_C0.to_numpy(float), nx=nx))
    return jobs


def run(cfg, mc: MCMCSettings, out: Path, new_profile: bool = False) -> None:
    out.mkdir(parents=True, exist_ok=True)
    experiments = _experiment_jobs(cfg.data_dir, mc.experiments, cfg.fdm.nx)
    processes = mc.processes or os.cpu_count() or 1
    if new_profile:
        print(f"alpha profiles for {len(experiments)} experiments", flush=True)
        with Pool(min(len(experiments), processes)) as pool:
            profiles = pool.map(profile_alpha, experiments)
        profile_path = out / "start_profile.json"
        with open(profile_path, "w") as fh:
            json.dump(dict(profiles=profiles), fh, indent=1)
    else:
        profile_path = resolve(mc.start_profile)
    with open(profile_path) as fh:
        profiles = {p["exp"]: p for p in json.load(fh)["profiles"]}

    jobs = []
    for w in mc.widths:
        for e in experiments:
            mu, sd = prior_moments(mc.prior, e["eps"], float(w))
            for c, u0 in enumerate(chain_starts(profiles[e["exp"]], mu, w * SD, mc.chains)):
                jobs.append(dict(e, w=float(w), chain=c, u0=u0, steps=mc.steps, mu=mu, sd=sd, out=str(out)))
    n_proc = min(len(jobs), processes)
    print(f"{len(jobs)} chains x {mc.steps} steps on {n_proc} processes", flush=True)
    with Pool(n_proc) as pool:
        for k, w, c, acc, sec in pool.imap_unordered(run_chain, jobs):
            print(f"done exp{k} w={w} chain{c} acc={acc:.2f} {sec:.0f}s", flush=True)


def rhat(pieces: list[np.ndarray]) -> float:
    """Potential scale reduction factor over chain pieces of equal length."""
    n = min(len(p) for p in pieces)
    s = np.array([p[:n] for p in pieces])
    W = s.var(1, ddof=1).mean()
    B = n * s.mean(1).var(ddof=1)
    return float(np.sqrt(((n - 1) / n * W + B / n) / W))


def ess(x: np.ndarray) -> float:
    """Effective sample size; autocorrelation summed until it drops below 0.05."""
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac /= ac[0]
    s = 0.0
    for k in range(1, n):
        if ac[k] < 0.05:
            break
        s += ac[k]
    return float(n / (1 + 2 * s))


def load_chains(run_dirs) -> dict[tuple[int, float], list]:
    """Chains per (experiment, width); later run directories take precedence."""
    cases: dict[tuple[int, float], list] = {}
    for run_dir in run_dirs:
        found: dict[tuple[int, float], list] = {}
        for f in sorted(glob.glob(os.path.join(str(run_dir), "chain_exp*_w*_c*.npz"))):
            d = dict(np.load(f))
            found.setdefault((int(d["exp"]), float(d["w"])), []).append(d)
        cases.update(found)
    return dict(sorted(cases.items()))


def summarize(cases, data_dir, nx: int) -> tuple[list[dict], list[dict]]:
    data = {int(k): (d.t_min.to_numpy(float), d.C_over_C0.to_numpy(float))
            for k, d in load_breakthrough(data_dir).groupby("experiment_id")}

    def q5(v):
        return [float(np.quantile(v, p)) for p in (0.05, 0.5, 0.95)]

    rows, table = [], []
    for (k, w), ds in cases.items():
        q, eps_c, C0 = float(ds[0]["q"]), float(ds[0]["eps"]), float(ds[0]["C0"])
        t, obs = data[k]
        halves = [d["chain"][len(d["chain"]) // 2:] for d in ds]
        z = np.concatenate(halves)
        lp = np.concatenate([d["logpost"][len(d["logpost"]) // 2:] for d in ds])
        th = np.exp(z)
        aLs, aLc, al, be = th.T
        kd = al * be
        S = kd * C0 / (1 + al * C0)
        med = np.exp(np.median(z, 0))
        try:
            rmse = float(np.sqrt(np.mean((fdm.outlet(eps_c, q, C0, med, t, nx=nx) - obs) ** 2)))
            S_end = fdm_mass_balance(eps_c, q, C0, med, float(t.max()), nx=nx).sorbed
        except Exception:
            rmse = S_end = float("nan")
        pieces = [[p for h in halves for p in np.array_split(h[:, j], 2)] for j in range(4)]
        w90 = [(np.quantile(z[:, j], 0.95) - np.quantile(z[:, j], 0.05)) / (2 * 1.645 * w * SD[j]) for j in range(4)]
        S_data = sorbed_from_breakthrough(t, obs, eps_c, q, C0)
        rows.append(dict(exp=k, w=w, q=round(q, 3), C0=C0, eps=eps_c, nchains=len(ds),
                         steps=int(min(len(d["chain"]) for d in ds)), acc=[round(float(d["acc"]), 2) for d in ds],
                         beta=q5(be), alpha=q5(al), alpha_beta=q5(kd), S=q5(S), aLs=q5(aLs), aLc=q5(aLc),
                         corr_lnalpha_lnbeta=float(np.corrcoef(z[:, 2], z[:, 3])[0, 1]),
                         rhat_max=max(rhat(pieces[j]) for j in range(4)),
                         ess_min=min(sum(ess(h[:, j]) for h in halves) for j in range(4)),
                         width_ratio=[round(float(x), 2) for x in w90], rmse_post_median=rmse,
                         S_end_model=float(S_end), S_end_data=S_data))
        best = np.exp(z[np.argmax(lp)])
        table.append(dict(exp=k, w=w, q=q, C0=C0, eps=eps_c, n_obs=len(t), n_samples=len(z),
                          best_fit=dict(zip(PARAM_NAMES, best.tolist())),
                          rmse_best=float(np.sqrt(np.mean((fdm.outlet(eps_c, q, C0, best, t, nx=nx) - obs) ** 2))),
                          median=dict(zip(PARAM_NAMES, np.median(th, 0).tolist())),
                          q05=dict(zip(PARAM_NAMES, np.quantile(th, 0.05, 0).tolist())),
                          q95=dict(zip(PARAM_NAMES, np.quantile(th, 0.95, 0).tolist())),
                          S_median=float(np.median(S)), alpha_beta_median=float(np.median(kd)),
                          S_data=S_data, corr_ln=np.corrcoef(z.T).round(3).tolist()))
    return rows, table


def si_table_rows(table: list[dict], rows: list[dict]) -> tuple[str, str]:
    """LaTeX rows of a per-experiment calibration table (w = 1, experiment 8 excluded) and the convergence statement."""
    def sci(v):
        m, e = f"{v:.2e}".split("e")
        return f"${m} \\times 10^{{{int(e)}}}$"

    lines = []
    for r in table:
        if r["w"] != 1.0 or r["exp"] == 8:
            continue
        b, rho = r["best_fit"], r["corr_ln"][2][3]
        lines.append(f"    {r['exp']} & {r['q']:.2f} & {r['C0']:.0f} & {r['eps']:.3f} & {b['a_Ls']:.2f} & {b['a_Lc']:.2f} & "
                     f"{sci(b['alpha'])} & {b['beta']:.2f} & {r['rmse_best']:.3f} & ${rho:.2f}$ \\\\")
    rh = [r["rhat_max"] for r in rows if r["w"] == 1.0 and r["exp"] != 8]
    sentence = (f"largest split R-hat {max(rh):.2f}; at most 1.05 in {sum(v <= 1.05 for v in rh)} of the {len(rh)} "
                f"experiments") if rh else ""
    return "\n".join(lines), sentence


def print_summary(rows: list[dict]) -> None:
    print("exp  w     q    C0   eps  | beta med [5-95]       | alpha med | S med | aLs  aLc   | corr  | Rhat  ESS  | "
          "post/prior width aLs aLc al be | RMSE   | S_end model/data")
    for r in sorted(rows, key=lambda r: (r["w"], r["exp"])):
        b, a, S, s1, s2 = r["beta"], r["alpha"], r["S"], r["aLs"], r["aLc"]
        print(f"{r['exp']:>3} {r['w']:>4} {r['q']:>6.2f} {r['C0']:>4.0f} {r['eps']:.3f} | {b[1]:7.2f} "
              f"[{b[0]:6.2f}-{b[2]:7.2f}] | {a[1]:.2e} | {S[1]:.3f} | {s1[1]:5.1f} {s2[1]:5.1f} | "
              f"{r['corr_lnalpha_lnbeta']:+.2f} | {r['rhat_max']:.2f} {r['ess_min']:5.0f} | "
              f"{' '.join(f'{x:.2f}' for x in r['width_ratio'])} | {r['rmse_post_median']:.4f} | "
              f"{r['S_end_model']:.3f}/{r['S_end_data']:.3f}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Bayesian calibration of the FDM (adaptive Metropolis).")
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run", help="sample the experiments and prior widths of the configuration")
    p_run.add_argument("--config", required=True, help="extras/configs/mcmc_*.yaml")
    p_run.add_argument("--out", default=None, help="output directory (default: runs/<config name>)")
    p_run.add_argument("--new-profile", action="store_true",
                       help="recompute the alpha profiles for the chain starts instead of using start_profile")
    p_sum = sub.add_parser("summarize", help="posterior summary and LaTeX table rows of finished runs")
    p_sum.add_argument("--run-dir", nargs="+", required=True, help="run directories; later ones replace earlier cases")
    p_sum.add_argument("--out-dir", default=None, help="output directory (default: the last run directory)")
    args = parser.parse_args(argv)

    cfg = load_config(PAPER_CONFIG)
    if args.command == "run":
        run(cfg, load_settings(args.config), Path(args.out) if args.out else REPO_ROOT / "runs" / Path(args.config).stem,
            args.new_profile)
        return
    out = Path(args.out_dir or args.run_dir[-1])
    out.mkdir(parents=True, exist_ok=True)
    rows, table = summarize(load_chains(args.run_dir), cfg.data_dir, cfg.fdm.nx)
    tex, sentence = si_table_rows(table, rows)
    with open(out / "summary.json", "w") as fh:
        json.dump(rows, fh, indent=1)
    with open(out / "table.json", "w") as fh:
        json.dump(table, fh, indent=1)
    (out / "si_table_rows.tex").write_text(tex + "\n")
    print_summary(rows)
    print(sentence)
    print(f"-> {out / 'summary.json'}, {out / 'table.json'}, {out / 'si_table_rows.tex'}")


if __name__ == "__main__":
    main()
