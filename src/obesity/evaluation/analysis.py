"""Tabelas de análise dos experimentos: resumo por configuração, Friedman/Wilcoxon e, no teste, McNemar e confusão.

Dois níveis de comparação, sempre na métrica principal (F1 macro):
  - intra-modelo: as configurações de cada modelo entre si (qual é a melhor configuração);
  - inter-modelo: a melhor configuração de cada modelo entre si (nos folds e, no fim, no teste).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix

from obesity.evaluation import stats
from obesity.evaluation.experiments import best_configs, load_predictions, summarize_cv
from obesity.evaluation.metrics import PRIMARY_METRIC


def best_folds(per_fold: pd.DataFrame, best: pd.DataFrame) -> pd.DataFrame:
    """Só os folds da melhor configuração de cada modelo."""
    return per_fold.merge(best[["model", "config_id"]], on=["model", "config_id"])


def cv_tables(per_fold: pd.DataFrame, metric: str = PRIMARY_METRIC) -> dict[str, pd.DataFrame]:
    summary = summarize_cv(per_fold).sort_values(["model", f"{metric}_mean"], ascending=[True, False])
    best = best_configs(per_fold, metric)
    friedman_rows, vs_best = [], []
    for model, folds in per_fold.groupby("model", sort=False):
        if folds["config_id"].nunique() < 2:
            continue
        friedman_rows.append({"model": model, **stats.friedman(folds, "config_id", metric)})
        vs_best.append(stats.best_vs_rest(folds, "config_id", metric).assign(model=model))

    top = best_folds(per_fold, best)
    return {
        "cv_summary": summary,
        "cv_best_configs": best,
        "cv_configs_friedman": pd.DataFrame(friedman_rows),
        "cv_configs_wilcoxon_vs_best": pd.concat(vs_best, ignore_index=True) if vs_best else pd.DataFrame(),
        "cv_models_friedman": pd.DataFrame([stats.friedman(top, "model", metric)]),
        "cv_models_wilcoxon": stats.all_pairs(top, "model", metric),
    }


def test_tables(test_results: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Resultado direto de cada modelo no teste (métricas), McNemar par a par e matrizes de confusão."""
    if test_results.empty:
        return {}
    predictions = {row.model: load_predictions(row.directory) for row in test_results.itertuples()}
    return {
        "test_results": test_results.drop(columns="directory").sort_values(PRIMARY_METRIC, ascending=False),
        "test_mcnemar": stats.mcnemar_pairs(predictions),
        "test_confusion": confusion_table(predictions),
    }


def confusion_table(predictions: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Matriz de confusão de cada modelo em formato longo: model, y_true, y_pred, n (contagem)."""
    labels = sorted(set().union(*[set(p["y_true"]) for p in predictions.values()]))
    rows = []
    for model, pred in predictions.items():
        matrix = confusion_matrix(pred["y_true"], pred["y_pred"], labels=labels)  # classe nunca prevista = coluna de zeros
        rows += [{"model": model, "y_true": t, "y_pred": p, "n": int(matrix[i, j])}
                 for i, t in enumerate(labels) for j, p in enumerate(labels)]
    return pd.DataFrame(rows)


def save_tables(tables: dict[str, pd.DataFrame], directory: Path) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, table in tables.items():
        path = directory / f"{name}.csv"
        table.to_csv(path, index=False, float_format="%.6g")
        paths.append(path)
    return paths
