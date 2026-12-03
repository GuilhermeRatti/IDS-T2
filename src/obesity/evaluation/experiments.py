"""Experimentos prontos: montam os modelos, rodam a validação cruzada e guardam os resultados por fold."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from obesity.data.dataset import load_dataset
from obesity.evaluation.cv import SCORERS, cross_validate_model, summarize
from obesity.models.random_forest import make_dummy, make_random_forest, resolve_device
from obesity.paths import CV_RESULTS_DIR

_TARGETS = {3: "y3", 6: "y6"}


def random_forest_vs_baselines(
    target: int = 3,
    *,
    device: str = "auto",
    n_estimators: int = 500,
    n_splits: int = 5,
    n_repeats: int = 1,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Random forest contra os pisos (Dummy) no mesmo K-fold estratificado.

    Devolve (por_fold, resumo): `por_fold` tem uma linha por (modelo, fold); `resumo` uma por modelo.
    """
    if target not in _TARGETS:
        raise ValueError(f"target deve ser 3 ou 6, recebi {target!r}")
    ds = load_dataset()
    y = getattr(ds, _TARGETS[target])
    device = resolve_device(device)

    models = {
        "dummy_majority": make_dummy("most_frequent", random_state=random_state),
        "dummy_stratified": make_dummy("stratified", random_state=random_state),
        f"random_forest_{device}": make_random_forest(
            ds.X.columns, device=device, n_estimators=n_estimators, random_state=random_state
        ),
    }
    per_fold = {
        name: cross_validate_model(model, ds.X, y, n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
        for name, model in models.items()
    }
    summary = pd.DataFrame({name: summarize(folds) for name, folds in per_fold.items()}).T
    summary["fit_seconds_mean"] = [folds["fit_seconds"].mean() for folds in per_fold.values()]
    summary.index.name = "model"
    return pd.concat(per_fold, names=["model"]).reset_index(level=0), summary


def save_folds(per_fold: pd.DataFrame, target: int, directory: Path = CV_RESULTS_DIR) -> Path:
    """Grava as métricas por fold (idempotente: sobrescreve)."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"random_forest_y{target}.csv"
    per_fold.to_csv(path, index=False)
    return path


def format_summary(summary: pd.DataFrame) -> str:
    """Tabela legível: 'média ± desvio' de cada métrica, mais o tempo médio de treino por fold."""
    table = pd.DataFrame(
        {m: [f"{r[f'{m}_mean']:.3f} ± {r[f'{m}_std']:.3f}" for _, r in summary.iterrows()] for m in SCORERS},
        index=summary.index,
    )
    table["fit_s"] = summary["fit_seconds_mean"].map("{:.1f}".format)
    return table.to_string()
