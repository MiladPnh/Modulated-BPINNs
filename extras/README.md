# Additional analyses (not reported in the paper)

Direct calibrations of the finite-volume reference solver (FDM) against each measured breakthrough curve, one
experiment at a time, without the CoDe-BPINN. The paper does not use them.

| Script | What it does | Command (from the repository root) | Time |
|---|---|---|---|
| `fdm_mcmc.py` | Bayesian calibration: adaptive Metropolis sampling of the posterior of ln θ, Gaussian likelihood with the noise variance integrated out (Jeffreys prior), four chains per experiment | `python -m extras.fdm_mcmc run --config extras/configs/mcmc_adopted.yaml`<br>`python -m extras.fdm_mcmc run --config extras/configs/mcmc_adopted_long.yaml`<br>`python -m extras.fdm_mcmc summarize --run-dir runs/mcmc_adopted runs/mcmc_adopted_long` | 47 + 58 min (16 and 12 processes) |
| `fdm_lsq.py` | Least-squares fit of the four parameters without prior information (trust-region reflective, bounded) | `python -m extras.fdm_lsq` | 2 min |

Configurations in `configs/`:

| File | Prior |
|---|---|
| `mcmc_adopted.yaml` | prior of the paper (Section 3.5.3) |
| `mcmc_adopted_long.yaml` | as above, 42,000 steps for experiments 2, 6 and 9 |
| `mcmc_batch_affinity.yaml` | ln α centred on the batch affinity, ln 0.030 L/mg (sd 0.25) |

`mcmc_start_profile.json` holds the α profiles used for the chain starts (`--new-profile` recomputes them);
`lsq_starts.json` holds the first starting point of each least-squares fit. `mcmc_batch_affinity.yaml` is run and
summarized in the same way (57 min). With several run directories, later ones replace earlier experiments; the summary
goes to the last one or to `--out-dir`.

Outputs go to `runs/<configuration name>/` (`runs/lsq/` for the least-squares fit). `summarize` writes `summary.json`
(posterior quantiles, split R-hat, effective sample size, RMSE and sorbed amounts per experiment) and `table.json`
(best fit, medians, 5-95 % ranges and correlation matrices of ln θ).

The scripts use the FDM solver, data and mass balance of the `codebpinn` package; nothing in the package depends on
them.
