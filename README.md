# CoDe-BPINN

Code, data and trained networks for

> M. Panahi, G. M. Porta, M. Riva, A. Guadagnini. *Probabilistic Inverse Modeling of Contaminant Transport via a
> Conditioned-on-Design Bayesian Physics Informed Neural Network.* arXiv:2608.17591 (2026).
> https://arxiv.org/abs/2608.17591

The CoDe-BPINN combines a Bayesian XPINN solver for one-dimensional advection-dispersion with Langmuir sorption in a
three-layer column (sand / organo-clay / sand) with a parameter network that maps the experimental design
λ = (reactive-layer porosity, Darcy flux q, inlet concentration C0) to a log-normal distribution of
θ = (a_Ls, a_Lc, α, β). It is trained on the outlet breakthrough curves of nine column experiments. The repository
also contains the finite-volume reference solver (FDM), its Bayesian and least-squares calibrations, and the mass
balance of the measured curves.

## Contents

```
codebpinn/       package: train, evaluate, figures, mcmc, lsq, prior_sensitivity, timing, massbalance,
                 models, losses, fdm, config, data
configs/         run configurations (YAML)
checkpoints/     trained networks of the paper (adopted prior and four prior variants)
results/         summaries of the FDM calibrations
data/            breakthrough curves and experiment table (see data/README.md)
tests/           unit tests
```

## Installation

```bash
conda env create -f environment.yml
conda activate codebpinn
pip install -e .
```

Training requires a CUDA build of PyTorch. Tested with Python 3.11, PyTorch 2.6.0 (CUDA 12.4), NumPy 2.3.3,
SciPy 1.16.3, pandas 2.3.3, Matplotlib 3.10.7, seaborn 0.13.2. Commands are run from the repository root.

## Reproducing the results

| Paper item | Command | Output | Time |
|---|---|---|---|
| Figs. 3-9, Table 2 | `python -m codebpinn.figures --config configs/paper.yaml` | `checkpoints/adopted_prior/figures/` | 1.5 min |
| Network vs FDM and data | `python -m codebpinn.evaluate --config configs/paper.yaml` | `checkpoints/adopted_prior/evaluation.json` | 25 s |
| SI Table 2 | `python -m codebpinn.mcmc run --config configs/mcmc_adopted.yaml`<br>`python -m codebpinn.mcmc run --config configs/mcmc_adopted_long.yaml`<br>`python -m codebpinn.mcmc summarize --run-dir runs/mcmc_adopted runs/mcmc_adopted_long` | `runs/mcmc_adopted_long/si_table_rows.tex` | 47 + 58 min |
| SI Table 3 | `python -m codebpinn.lsq --config configs/paper.yaml` | `runs/lsq/si_table_rows.tex` | 2 min |
| SI Table 4, SI Fig. 1 | `python -m codebpinn.prior_sensitivity --config configs/prior_sensitivity.yaml` | `runs/prior_sensitivity/` | 10 s |
| SI Table 4, last row | `python -m codebpinn.mcmc run --config configs/mcmc_batch_affinity.yaml`<br>`python -m codebpinn.mcmc summarize --run-dir runs/mcmc_batch_affinity` | `runs/mcmc_batch_affinity/table.json` | 57 min |
| SI Section 1.2 | `python -m codebpinn.timing --config configs/paper.yaml` | `checkpoints/adopted_prior/timing.json` | 30 s |
| Sorbed amount from the data | `python -m codebpinn.massbalance` | printed | 1 s |

Figure files: `breakthrough_curves` (Fig. 3), `verification_exp1` (Fig. 4), `verification_exp9` (Fig. 5),
`multivariate_baseline` (Fig. 6), `multivariate_extrapolation` (Fig. 7), `parameter_maps` (Fig. 8),
`sensitivity_maps` (Fig. 9), `table2_rows.tex` (Table 2); `numbers.json` contains the values quoted in the text.
`prior_sensitivity` reads the batch-affinity calibration from `results/mcmc_batch_affinity/table.json`.

Times were measured on an Intel Core i9-13900KF with an NVIDIA RTX 4090; the MCMC runs use 16 (12 for
`mcmc_adopted_long`) processes.

## Training

```bash
python -m codebpinn.train --config configs/paper.yaml
```

The run takes 17.5 min on an RTX 4090 and writes `solver.pth`, `parameter_network.pth` and `history.json` to
`runs/paper/`. Pass `--run-dir runs/paper` to `evaluate`, `figures` or `timing` to use it. The prior variants of SI
Section 4 are trained with the same command and the following configurations:

| Configuration | Prior |
|---|---|
| `paper.yaml` | adopted prior (Section 3.5.3) |
| `prior_sd_x2.yaml` | adopted, all standard deviations × 2 |
| `prior_clay_dispersivity_sd1.yaml` | adopted, sd of ln a_Lc = 1.0 |
| `prior_unconverted_capacity.yaml` | ln β centred at ln 40 |
| `prior_unconverted_capacity_sd_x2.yaml` | ln β centred at ln 40, all standard deviations × 2 |
| `prior_batch_affinity.yaml` | ln α centred at ln 0.030 (sd 0.25) |

With the same seed, GPU and library versions, training reproduces the loss histories in `checkpoints/*/history.json`.
GPU arithmetic is not strictly deterministic, so repeated runs may drift slowly. The `C_over_C0` column of
`data/breakthrough_curves.csv` contains the values used in the computations.

## Tests

```bash
python -m pytest tests
```

## Citation

```bibtex
@misc{panahi2026codebpinn,
  title         = {Probabilistic Inverse Modeling of Contaminant Transport via a Conditioned-on-Design Bayesian
                   Physics Informed Neural Network},
  author        = {Panahi, Milad and Porta, Giovanni Michele and Riva, Monica and Guadagnini, Alberto},
  year          = {2026},
  eprint        = {2608.17591},
  archivePrefix = {arXiv},
  primaryClass  = {physics.comp-ph},
  doi           = {10.48550/arXiv.2608.17591},
  url           = {https://arxiv.org/abs/2608.17591}
}
```

The experimental data are from Khan et al. (2026), *Chemical Engineering Journal Advances*, 101351,
https://doi.org/10.1016/j.ceja.2026.101351.

## License

MIT, see `LICENSE`.
