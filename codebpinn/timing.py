"""Computational cost of the trained network and of the FDM reference solver."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import fdm
from .config import LENGTH, load_config, relpath
from .data import Scaling, load_breakthrough
from .models import load_trained


def _design(df, k):
    d = df[df.experiment_id == k]
    return (float(d[c].iloc[0]) for c in ("porosity", "q_darcy", "C0")), float(d.t_min.max())


def net_time(cfg, run_dir, dev, df, sc) -> dict:
    solver, _, _ = load_trained(run_dir, dev)
    out = {}
    for k in cfg.timing.experiments:
        (eps, q, C0), t_end = _design(df, k)
        te = np.linspace(0, t_end, 400)
        X, T = np.meshgrid(fdm.grid(cfg.fdm.nx)[0] / LENGTH, te)
        xt = torch.tensor(np.stack([X.ravel(), T.ravel() / sc.t_max], 1), dtype=torch.float32, device=dev)
        lam = torch.tensor(sc.normalize([eps, q, C0])[None], dtype=torch.float32, device=dev)
        ts = []
        with torch.no_grad():
            for i in range(cfg.timing.repeats + 5):
                if dev == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                solver.sample(xt, lam)
                if dev == "cuda":
                    torch.cuda.synchronize()
                if i >= 5:
                    ts.append(time.perf_counter() - t0)
        out[k] = float(np.median(ts))
    return out


def fdm_time(cfg, run_dir, df, sc) -> dict:
    _, pnet, _ = load_trained(run_dir, "cpu")
    out = {}
    for k in cfg.timing.experiments:
        (eps, q, C0), t_end = _design(df, k)
        lam = torch.tensor(sc.normalize([eps, q, C0])[None], dtype=torch.float32)
        th = np.median(pnet.sample(lam, 2000), axis=0)
        te = np.linspace(0, t_end, 400)
        ts = []
        for _ in range(cfg.timing.repeats):
            t0 = time.perf_counter()
            fdm.solve(eps, q, C0, th, te, nx=cfg.fdm.nx, rtol=cfg.fdm.rtol)
            ts.append(time.perf_counter() - t0)
        out[k] = float(np.median(ts))
    return out


def train_time(meta: dict, iteration: int = 60000) -> float:
    h = meta.get("history", {})
    if iteration in h.get("iteration", []):
        return float(h["seconds"][h["iteration"].index(iteration)])
    return float("nan")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", default="configs/paper.yaml")
    parser.add_argument("--run-dir", default=None, help="trained run (default: the config's checkpoint)")
    parser.add_argument("--out", default=None, help="output JSON (default: RUN_DIR/timing.json)")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    run_dir = Path(args.run_dir) if args.run_dir else cfg.checkpoint
    torch.manual_seed(0)
    torch.set_num_threads(1)
    df = load_breakthrough(cfg.data_dir)
    sc = Scaling.from_data(df)
    _, _, meta = load_trained(run_dir, "cpu")
    res = dict(run_dir=relpath(run_dir), repeats=cfg.timing.repeats,
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               train_gpu=meta.get("gpu"), train_s=train_time(meta), fdm_s=fdm_time(cfg, run_dir, df, sc),
               net_cpu_s=net_time(cfg, run_dir, "cpu", df, sc))
    if torch.cuda.is_available():
        res["net_gpu_s"] = net_time(cfg, run_dir, "cuda", df, sc)
    f = float(np.median(list(res["fdm_s"].values())))
    res["train_in_fdm_runs"] = res["train_s"] / f
    out = Path(args.out) if args.out else run_dir / "timing.json"
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))
    print(f"training {res['train_s'] / 60:.1f} min = {res['train_in_fdm_runs']:.0f} FDM runs (median FDM {f:.3f} s)")
    if "net_gpu_s" in res:
        g = float(np.median(list(res["net_gpu_s"].values())))
        print(f"network field: GPU {g * 1e3:.2f} ms, CPU {np.median(list(res['net_cpu_s'].values())) * 1e3:.1f} ms; "
              f"FDM / GPU network = {f / g:.0f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
