"""Alvos de classificação derivados do IMC medido (BMXBMI, kg/m²), pelas faixas da OMS."""

from __future__ import annotations

from dataclasses import dataclass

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


@dataclass(frozen=True)
class TargetTask:
    """Uma tarefa de classificação: qual alvo e quais classes dele entram (as pessoas das outras classes saem)."""

    name: str
    column: str  # TARGET_3 ou TARGET_6
    classes: tuple[str, ...]  # na ordem da categoria (do menor para o maior IMC)
    label: str


TARGET_TASKS: dict[str, TargetTask] = {
    t.name: t
    for t in (
        TargetTask("3", TARGET_3, tuple(LABELS_3), "3 classes clínicas"),
        # Experimentos com as 6 classes OMS, do mais fácil (extremos) ao completo
        TargetTask("6_extremes", TARGET_6, ("Insufficient_Weight", "Obesity_III"), "6 OMS: só os extremos (2 classes)"),
        TargetTask("6_four", TARGET_6, ("Insufficient_Weight", "Normal_Weight", "Obesity_II", "Obesity_III"),
                   "6 OMS: abaixo do peso, normal, obesidade II e III (4 classes)"),
        TargetTask("6", TARGET_6, tuple(LABELS_6), "6 classes OMS completas"),
    )
}
DEFAULT_TASK = "3"
