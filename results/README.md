# Reference outputs

| File | Command |
|---|---|
| `mcmc_batch_affinity/` | `python -m codebpinn.mcmc summarize --run-dir runs/mcmc_batch_affinity --out-dir results/mcmc_batch_affinity` |
| `timing.json` | `python -m codebpinn.timing --config configs/paper.yaml --out results/timing.json` |

`summary.json`: posterior quantiles, split R-hat, effective sample size, RMSE and sorbed amounts per experiment.
`table.json`: best fit, medians, 5-95 % ranges and correlation matrices of ln theta (SI Table 2, last row, uses
experiments 1-3). Evaluations of the trained networks are in `checkpoints/<name>/evaluation.json`.
