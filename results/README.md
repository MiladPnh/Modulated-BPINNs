# Reference outputs

| File | Command |
|---|---|
| `mcmc_adopted/` | `python -m codebpinn.mcmc summarize --run-dir runs/mcmc_adopted runs/mcmc_adopted_long --out-dir results/mcmc_adopted` |
| `mcmc_batch_affinity/` | `python -m codebpinn.mcmc summarize --run-dir runs/mcmc_batch_affinity --out-dir results/mcmc_batch_affinity` |
| `lsq/` | `python -m codebpinn.lsq --config configs/paper.yaml --out results/lsq` |
| `timing.json` | `python -m codebpinn.timing --config configs/paper.yaml --out results/timing.json` |

`summary.json`: posterior quantiles, split R-hat, effective sample size, RMSE and sorbed amounts per experiment.
`table.json`: best fit, medians, 5-95 % ranges and correlation matrices of ln theta. `si_table_rows.tex`: LaTeX rows
of SI Tables 2 and 3. Evaluations of the trained networks are in `checkpoints/<name>/evaluation.json`.
