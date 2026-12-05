"""Alvos de classificação derivados do IMC medido (BMXBMI, kg/m²), pelas faixas da OMS."""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET_6 = "Target_6"
TARGET_3 = "Target_3"

# Intervalos [a, b): ex.: IMC 25.0 já é Overweight.
BINS_6 = [0, 18.5, 25.0, 30.0, 35.0, 40.0, np.inf]
LABELS_6 = ["Insufficient_Weight", "Normal_Weight", "Overweight", "Obesity_I", "Obesity_II", "Obesity_III"]

BINS_3 = [0, 25.0, 30.0, np.inf]
LABELS_3 = ["Normal_or_Under", "Overweight", "Obesity"]


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Acrescenta Target_6 (6 classes OMS) e Target_3 (3 classes clínicas), ambas categóricas ORDENADAS."""
    out = df.copy()
    out[TARGET_6] = pd.cut(out["BMXBMI"], bins=BINS_6, labels=LABELS_6, right=False)
    out[TARGET_3] = pd.cut(out["BMXBMI"], bins=BINS_3, labels=LABELS_3, right=False)
    return out
