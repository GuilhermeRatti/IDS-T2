"""Validação cruzada estratificada e métricas de classificação.

Os alvos do projeto são categóricas ORDENADAS (Normal < Sobrepeso < Obesidade...), então as classes viram
inteiros 0..k-1 na ordem da categoria: isso permite o kappa quadrático (QWK), que pune mais errar "longe".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import cohen_kappa_score, f1_score, make_scorer, matthews_corrcoef
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

SCORERS = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    # zero_division=0: o baseline "sempre a classe majoritária" não prevê duas das classes (precisão indefinida)
    "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
    "mcc": make_scorer(matthews_corrcoef),
    "qwk": make_scorer(cohen_kappa_score, weights="quadratic"),
}


def encode_target(y: pd.Series) -> np.ndarray:
    """Categórica ordenada -> inteiros 0..k-1 na ordem das categorias."""
    if not isinstance(y.dtype, pd.CategoricalDtype) or not y.cat.ordered:
        raise TypeError("O alvo deve ser uma categórica ordenada (veja obesity.data.targets)")
    if (y.cat.codes < 0).any():
        raise ValueError("Alvo com valores fora das categorias")
    return y.cat.codes.to_numpy()


def cross_validate_model(
    model: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    n_splits: int = 5,
    n_repeats: int = 1,
    random_state: int = 42,
) -> pd.DataFrame:
    """K-fold estratificado (repetido). Devolve uma linha por fold, com as colunas de `SCORERS`.

    O `model` é clonado e treinado em cada fold; imputação/codificação, se existirem, precisam estar dentro
    dele (Pipeline) para nada ser ajustado com dados do fold de teste.
    """
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    raw = cross_validate(model, X, encode_target(y), cv=cv, scoring=SCORERS, error_score="raise")
    folds = pd.DataFrame({name: raw[f"test_{name}"] for name in SCORERS})
    folds.insert(0, "fold", np.arange(len(folds)))
    folds["fit_seconds"] = raw["fit_time"]
    return folds


def summarize(folds: pd.DataFrame) -> pd.Series:
    """Média e desvio-padrão (entre folds) de cada métrica, em colunas `<metrica>_mean` / `<metrica>_std`."""
    metrics = folds[list(SCORERS)]
    return pd.concat([metrics.mean().add_suffix("_mean"), metrics.std(ddof=1).add_suffix("_std")])
