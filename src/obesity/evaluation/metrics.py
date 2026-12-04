"""Métricas de classificação, calculadas a partir das predições (que ficam salvas em disco).

Os alvos são categóricas ORDENADAS (Normal < Sobrepeso < Obesidade), então viram inteiros 0..k-1 na ordem
da categoria: isso permite o kappa quadrático (QWK), que pune mais errar "longe".
A métrica que escolhe a melhor configuração é `PRIMARY_METRIC` (F1 macro: pesa as classes por igual).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score, matthews_corrcoef

PRIMARY_METRIC = "f1_macro"

METRICS = {
    "f1_macro": lambda t, p: f1_score(t, p, average="macro", zero_division=0),
    "accuracy": accuracy_score,
    "balanced_accuracy": balanced_accuracy_score,
    "mcc": matthews_corrcoef,
    "qwk": lambda t, p: cohen_kappa_score(t, p, weights="quadratic"),
}
METRIC_LABELS = {
    "f1_macro": "F1 macro",
    "accuracy": "Acurácia",
    "balanced_accuracy": "Acurácia balanceada",
    "mcc": "MCC",
    "qwk": "QWK",
}


def encode_target(y: pd.Series) -> np.ndarray:
    """Categórica ordenada -> inteiros 0..k-1 na ordem das categorias."""
    if not isinstance(y.dtype, pd.CategoricalDtype) or not y.cat.ordered:
        raise TypeError("O alvo deve ser uma categórica ordenada (veja obesity.data.targets)")
    if (y.cat.codes < 0).any():
        raise ValueError("Alvo com valores fora das categorias")
    return y.cat.codes.to_numpy().astype(np.int64)


def compute_metrics(y_true, y_pred) -> dict[str, float]:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {name: float(fn(y_true, y_pred)) for name, fn in METRICS.items()}


def summarize(per_fold: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Média e desvio-padrão (entre folds) de cada métrica por grupo, em colunas `<metrica>_mean` / `<metrica>_std`."""
    grouped = per_fold.groupby(by, sort=False)[list(METRICS)]
    out = grouped.mean().add_suffix("_mean").join(grouped.std(ddof=1).add_suffix("_std"))
    out["n_folds"] = grouped.size()
    return out.reset_index()
