"""Loading of the column experiments and min-max scaling of the design variables."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR, DESIGN_NAMES, darcy_flux


def load_experiments(data_dir: str | Path = DATA_DIR) -> pd.DataFrame:
    """Design of the nine experiments; ``q_darcy`` [mm/min] is recomputed from the pump rate."""
    exp = pd.read_csv(Path(data_dir) / "experiments.csv")
    exp["q_darcy"] = darcy_flux(exp["Q_mL_min"])
    return exp.rename(columns={"porosity_middle_layer": "porosity", "C0_mg_L": "C0"})


def load_breakthrough(data_dir: str | Path = DATA_DIR) -> pd.DataFrame:
    """Breakthrough curves joined with the design variables, one row per sample."""
    btc = pd.read_csv(Path(data_dir) / "breakthrough_curves.csv")
    exp = load_experiments(data_dir).drop(columns="q_darcy_mm_min")
    df = btc.merge(exp, on="experiment_id", how="left", validate="many_to_one")
    return df.sort_values(["experiment_id", "t_min"], kind="stable").reset_index(drop=True)


@dataclass(frozen=True)
class Scaling:
    """Min-max scaling of lambda = (porosity, q, C0) and the time scale."""
    p_min: np.ndarray
    p_range: np.ndarray
    t_max: float

    @classmethod
    def from_data(cls, df: pd.DataFrame) -> "Scaling":
        lam = df[list(DESIGN_NAMES)].to_numpy(float)
        return cls(p_min=lam.min(0), p_range=lam.max(0) - lam.min(0), t_max=float(df["t_min"].max()))

    def normalize(self, design) -> np.ndarray:
        """Physical design(s) [..., 3] to the network input in [0, 1]."""
        return (np.asarray(design, float) - self.p_min) / self.p_range

    def physical(self, design_norm) -> np.ndarray:
        return np.asarray(design_norm, float) * self.p_range + self.p_min
