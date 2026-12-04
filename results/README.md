# Reference outputs

| File | Command |
|---|---|
| `timing.json` | `python -m codebpinn.timing --config configs/paper.yaml --out results/timing.json` |

Timings depend on the machine load; SI Section 1.2 reports the median of a run on an idle machine (FDM about
0.045 s per run, training about 23,000 FDM runs). Evaluations of the trained networks are in
`checkpoints/<name>/evaluation.json`.
