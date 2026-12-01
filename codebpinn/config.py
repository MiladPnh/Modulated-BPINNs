"""Physical constants of the column experiments and YAML run configuration."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

LENGTH = 92.0                                    # column length [mm]
DIAMETER = 16.0                                  # inner diameter [mm]
AREA = math.pi * (DIAMETER / 2.0) ** 2           # cross-section [mm^2]
X_INTERFACE_1 = 21.0                             # top sand / reactive layer [mm]
X_INTERFACE_2 = 71.0                             # reactive layer / bottom sand [mm]
MIDDLE_LAYER = X_INTERFACE_2 - X_INTERFACE_1     # reactive-layer thickness [mm]
SAND_LENGTH = LENGTH - MIDDLE_LAYER              # both sand layers together [mm]

POROSITY_SAND = 0.43
BULK_DENSITY = 1.33e-3                           # reactive layer [g/mm^3] (1330 kg/m^3)
DIFFUSION_COEF = 2e-2                            # iohexol in water [mm^2/min]; pore-scale term D0 * eps^(1/3)
MM3_PER_L = 1e6

# batch isotherm of the organo-clay (Mt-II)
BATCH_CAPACITY = 58.4                            # mg per g of Mt-II
COLUMN_FACTOR = 2.0 / 3.0                        # reduction of the batch capacity under column conditions
CLAY_MASS = {0.371: 0.707, 0.399: 0.347, 0.424: 0.072}   # g of Mt-II in the reactive layer, per porosity
LAYER_MASS = BULK_DENSITY * AREA * MIDDLE_LAYER  # g of reactive layer in the model (13.37 g)

DESIGN_NAMES = ("porosity", "q_darcy", "C0")     # lambda: reactive-layer porosity, q [mm/min], C0 [mg/L]
PARAM_NAMES = ("a_Ls", "a_Lc", "alpha", "beta")  # theta: dispersivities [mm], Langmuir alpha [L/mg], beta [mg/g]
PRIOR_LOG_MEDIAN = (2.0, 5.0, 3e-3, 40.0)        # prior medians of theta before the capacity conversion
PRIOR_LOG_SD = (0.5, 0.5, 1.0, 1.0)              # prior sd of ln theta
BATCH_AFFINITY = 0.030                           # batch Langmuir affinity K_L [L/mg]
BATCH_AFFINITY_LOG_SD = 0.25

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"


def darcy_flux(Q_mL_min: Any) -> Any:
    """Darcy flux q [mm/min] from the pump rate Q [mL/min]."""
    return Q_mL_min * 1000.0 / AREA


def clay_fraction(porosity):
    """Mass fraction of Mt-II in the reactive layer, f_c(porosity)."""
    f1, f2, f3 = CLAY_MASS[0.371] / LAYER_MASS, CLAY_MASS[0.399] / LAYER_MASS, CLAY_MASS[0.424] / LAYER_MASS
    lo = f1 + (f2 - f1) * (porosity - 0.371) / (0.399 - 0.371)
    hi = f2 + (f3 - f2) * (porosity - 0.399) / (0.424 - 0.399)
    try:
        import torch
        if torch.is_tensor(porosity):
            return torch.where(porosity <= 0.399, lo, hi).clamp(min=1e-3)
    except ImportError:
        pass
    import numpy as np
    return np.maximum(np.where(np.asarray(porosity) <= 0.399, lo, hi), 1e-3)


@dataclass(frozen=True)
class FDMConfig:
    nx: int = 100                    # grid nodes over the 92 mm column
    rtol: float = 1e-5               # relative tolerance of the Radau integrator


@dataclass(frozen=True)
class PriorConfig:
    """Prior on ln theta (Section 3.5.3 of the paper and SI Section 4)."""
    name: str = "adopted"
    sd_scale: float = 1.0
    sd_a_Lc: float | None = None

    def __post_init__(self):
        if self.name not in ("adopted", "unconverted_capacity", "batch_affinity"):
            raise ValueError(f"unknown prior {self.name!r}")


@dataclass(frozen=True)
class TrainConfig:
    """Per-run training settings (SI Table 1)."""
    iterations: int = 60001          # iterations 0 ... 60,000
    seed: int = 0
    w_data: float = 3000.0           # data likelihood
    w_pde: float = 1000.0
    w_inlet: float = 1e5             # inlet (flux) condition
    w_outlet: float = 1e5            # outlet condition
    w_initial: float = 1e5           # initial condition
    w_interface: float = 1e5         # interface conditions
    gamma: float = 0.1               # weight of the flux mismatch within the interface term
    w_theta: float = 3000.0 / 38     # w_data / N_obs
    kl_weight_final: float = 1e-4
    rho_init: float = -6.0           # initial weight sd softplus(-6) = 2.5e-3
    noise_floor: float = 0.02        # lower bound of the predictive sd at the outlet
    n_interface: int = 4096          # interface points per iteration
    pde_ramp: int = 4000
    log_every: int = 2000
    save_every: int = 5000
    cuda_graphs: bool = True


@dataclass(frozen=True)
class EvaluateConfig:
    n_fdm: int = 200                 # FDM runs (parameter draws) per experiment
    n_weight: int = 50               # solver weight draws for the network's own prediction
    processes: int = 8
    seed: int = 0


@dataclass(frozen=True)
class FigureConfig:
    n_fdm: int = 1000                # FDM runs for Figs 4-5
    n_weight: int = 100              # solver weight draws per evaluation
    processes: int = 4
    seed: int = 0
    dpi: int = 300


@dataclass(frozen=True)
class MCMCConfig:
    prior: PriorConfig = field(default_factory=PriorConfig)
    steps: int = 14000               # per chain; the second half is the sample
    widths: tuple[float, ...] = (1.0,)   # prior-width factors (multiply the prior sds)
    chains: int = 4                  # per experiment and width
    experiments: tuple[int, ...] | None = None   # null: all nine
    processes: int | None = None     # null: all CPU cores
    start_profile: str = "configs/mcmc_start_profile.json"   # alpha profiles used for the chain starts


@dataclass(frozen=True)
class LSQConfig:
    starts: str = "configs/lsq_starts.json"      # first starting point per experiment (second: prior median)
    experiments: tuple[int, ...] | None = None
    fix_a_Ls: float | None = None    # hold the sand dispersivity at this value [mm]


@dataclass(frozen=True)
class TimingConfig:
    repeats: int = 30
    experiments: tuple[int, ...] = (1, 3, 9)


@dataclass
class Config:
    path: Path | None = None
    data_dir: Path = DATA_DIR
    checkpoint: Path | None = None   # default trained run
    fdm: FDMConfig = field(default_factory=FDMConfig)
    prior: PriorConfig = field(default_factory=PriorConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    evaluate: EvaluateConfig = field(default_factory=EvaluateConfig)
    figures: FigureConfig = field(default_factory=FigureConfig)
    mcmc: MCMCConfig = field(default_factory=MCMCConfig)
    lsq: LSQConfig = field(default_factory=LSQConfig)
    timing: TimingConfig = field(default_factory=TimingConfig)
    sensitivity: dict[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.path.stem if self.path else "default"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("path", "data_dir", "checkpoint"):
            d[k] = relpath(d[k])
        return d


def _build(cls: type, values: dict[str, Any] | None) -> Any:
    values = dict(values or {})
    known = {f.name: f for f in fields(cls)}
    unknown = set(values) - set(known)
    if unknown:
        raise KeyError(f"unknown keys for {cls.__name__}: {sorted(unknown)}")
    if cls is MCMCConfig and "prior" in values:
        values["prior"] = _build(PriorConfig, values["prior"])
    return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in values.items()})


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _read(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    parent = raw.pop("inherit", None)
    return _merge(_read((path.parent / parent).resolve()), raw) if parent else raw


def relpath(path: str | Path | None) -> str | None:
    """Path relative to the repository root, for output files."""
    if path is None:
        return None
    p = Path(path).resolve()
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return p.name


def resolve(path: str | Path | None) -> Path | None:
    """A path from a configuration: relative paths are taken from the repository root."""
    if path is None:
        return None
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def load_config(path: str | Path | None = None) -> Config:
    """Read a YAML configuration (see the module docstring)."""
    raw = _read(Path(path).resolve()) if path is not None else {}
    sections = {k: raw.pop(k, None) for k in ("fdm", "prior", "train", "evaluate", "figures", "mcmc", "lsq", "timing")}
    cfg = Config(path=Path(path) if path else None,
                 data_dir=resolve(raw.pop("data_dir", DATA_DIR)),
                 checkpoint=resolve(raw.pop("checkpoint", None)),
                 fdm=_build(FDMConfig, sections["fdm"]),
                 prior=_build(PriorConfig, sections["prior"]),
                 train=_build(TrainConfig, sections["train"]),
                 evaluate=_build(EvaluateConfig, sections["evaluate"]),
                 figures=_build(FigureConfig, sections["figures"]),
                 mcmc=_build(MCMCConfig, sections["mcmc"]),
                 lsq=_build(LSQConfig, sections["lsq"]),
                 timing=_build(TimingConfig, sections["timing"]),
                 sensitivity=raw.pop("sensitivity", {}) or {})
    if raw:
        raise KeyError(f"unknown top-level keys in {path}: {sorted(raw)}")
    return cfg
