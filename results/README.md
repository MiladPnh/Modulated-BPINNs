# Reference outputs

| File | Command |
|---|---|
| `timing.json` | `python -m codebpinn.timing --config configs/paper.yaml --out results/timing.json` |

Timings depend on the machine load. `timing.json` is a run on an idle machine (FDM 0.040-0.047 s per run over the
three experiments, i.e. training equals 22,000-26,000 FDM runs); SI Section 1.2 quotes rounded values (about 0.045 s,
about 23,000 runs). Evaluations of the trained networks are in
`checkpoints/<name>/evaluation.json`.
