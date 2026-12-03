# Data

Outlet breakthrough curves of nine laboratory column experiments on the transport of Iohexol, an iodinated contrast
medium, through a layered sand / organo-clay column (Khan et al., 2026). The values are transcribed from the
laboratory workbook (one sheet per experiment); see `C_over_C0` below for the values used in the computations.

## Column

| Item | Value |
|---|---|
| Length | 92 mm |
| Inner diameter | 16 mm (cross-section A = 201.06 mm²) |
| Layer 1, 0–21 mm | washed quartz sand (50–70 mesh), porosity 0.43, no sorption |
| Layer 2, 21–71 mm | reactive layer: Mt-II organo-clay (montmorillonite modified with CTPC and SDS) dispersed in the sand; porosity 0.371, 0.399 or 0.424 depending on the experiment |
| Layer 3, 71–92 mm | quartz sand as layer 1 |
| Bulk density of the reactive layer | 1.33 × 10⁻³ g/mm³ (value used in the models) |

The inlet is at x = 0 and the outlet at x = 92 mm. The models assume a solute-free column at t = 0 and a step of the
inlet concentration from 0 to C0.

## `experiments.csv`

One row per experiment.

| Column | Unit | Description |
|---|---|---|
| `experiment_id` | – | 1 to 9 |
| `porosity_middle_layer` | – | porosity of the reactive layer |
| `Q_mL_min` | mL/min | pump rate |
| `q_darcy_mm_min` | mm/min | Darcy flux q = 1000 Q / A, rounded to 4 decimals (the code recomputes it from `Q_mL_min`) |
| `C0_mg_L` | mg/L | inlet concentration |
| `varied_factor` | – | design factor changed with respect to the baseline (experiment 1) |

## `breakthrough_curves.csv`

One row per effluent sample (329 rows).

| Column | Unit | Description |
|---|---|---|
| `experiment_id` | – | 1 to 9, see `experiments.csv` |
| `t_min` | min | time since the start of injection |
| `C_mg_L` | mg/L | effluent concentration, as recorded in the workbook |
| `C_over_C0` | – | effluent concentration relative to the inlet concentration, as used in all computations of the paper (the workbook ratio rounded to 7-8 significant digits; it differs from `C_mg_L / C0` by less than 1e-7) |

## Source sheets

| Experiment | Workbook sheet | Samples | Last sample [min] |
|---|---|---|---|
| 1 | `Flow_0.4mLmin` | 38 | 436 |
| 2 | `Flow_1.0mLmin` | 38 | 166 |
| 3 | `Flow_2.5mLmin` | 32 | 56 |
| 4 | `Concentration_150mgL` | 38 | 305 |
| 5 | `Concentration_200mgL` | 39 | 239 |
| 6 | `Concentration_250mgL` | 39 | 196 |
| 7 | `Concentration_300mgL` | 38 | 163 |
| 8 | `Column_Column_C1` | 29 | 30 |
| 9 | `Column_Column_C2` | 38 | 166 |

Some early samples show small non-zero concentrations before breakthrough; they are kept as measured.
Batch (isotherm) equilibrium data are reported in Khan et al. (2026) and are not part of this dataset.

## Reference

Khan, A. U., Riva, M., Porta, G., Mauri, E., Moscatelli, D., Guadagnini, A. (2026). Experimental and modeling
investigations for high-efficiency removal of polar iodinated contrast media from water through engineered clays.
*Chemical Engineering Journal Advances*, 101351. https://doi.org/10.1016/j.ceja.2026.101351
