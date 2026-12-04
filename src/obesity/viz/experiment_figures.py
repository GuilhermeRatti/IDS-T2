"""Boxplots dos experimentos, salvos nos dois temas (reports/experiments/<conjunto>/figures/{light,dark}/).

  cv_<modelo>.png  intra-modelo: F1 macro por fold de cada configuração do modelo
  cv_<modelo>__<hiperparâmetro>.png  só em grades grandes: efeito de cada hiperparâmetro (todas as configs juntas)
  models.png       inter-modelo: a melhor configuração de cada modelo (folds da validação cruzada)
  test_confusion.png  teste (um resultado por modelo, sem folds): matriz de confusão de cada modelo
  test_f1.png         teste: F1 macro de cada modelo (resultado direto)
  shap_<modelo>.png   SHAP no teste: média de |SHAP| por variável, empilhada por classe (um por modelo final)
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from obesity.evaluation.metrics import METRIC_LABELS, PRIMARY_METRIC
from obesity.models.estimators import MODEL_LABELS, MODELS
from obesity.models.grids import GRIDS, config_id
from obesity.viz import plots
from obesity.viz import style as st

# Acima disto, o boxplot por configuração fica com rótulos girados e ganha um boxplot por hiperparâmetro
MANY_CONFIGS = 20
CLASS3_SHORT = {"Normal_or_Under": "Normal/abaixo", "Overweight": "Sobrepeso", "Obesity": "Obesidade"}
FACTOR_LABELS = {
    "optimizer": "otimizador", "init": "inicialização", "warmup_epochs": "épocas de warmup", "scheduler": "scheduler",
}


def _save_both_themes(make, name: str, directory: Path) -> list[Path]:
    paths = []
    for theme in ("light", "dark"):
        with st.use_theme(theme):
            paths.append(st.save_fig(make(), directory / theme / f"{name}.png", dpi=150))
    return paths


def _config_order(model: str, present: list[str]) -> list[str]:
    """Ordem da grade (`GRIDS`); configurações que saíram da grade vão para o fim."""
    grid = [config_id(p) for p in GRIDS.get(model, [])]
    return [c for c in grid if c in present] + [c for c in present if c not in grid]


def _save_factor_figures(folds: pd.DataFrame, model: str, metric: str, ylabel: str, directory: Path) -> list[Path]:
    """Um boxplot por hiperparâmetro: cada caixa junta todos os folds de todas as configs com aquele valor."""
    params = folds["params"].map(json.loads)
    paths = []
    for name in params.iloc[0]:
        values = params.map(lambda p, name=name: str(p.get(name)))
        if values.nunique() < 2:
            continue
        data = folds.assign(level=values.to_numpy())
        order = list(dict.fromkeys(str(p[name]) for p in GRIDS.get(model, []))) or sorted(values.unique())
        order = [o for o in order if o in set(values)]
        means = data.groupby("level")[metric].mean()
        paths += _save_both_themes(
            lambda data=data, order=order, name=name, means=means: plots.score_boxplot(
                data, group="level", metric=metric, order=order, highlight=means.idxmax(),
                title=f"{MODEL_LABELS.get(model, model)} · {FACTOR_LABELS.get(name, name)}", ylabel=ylabel,
            ),
            f"cv_{model}__{name}",
            directory,
        )
    return paths


def save_experiment_figures(
    per_fold: pd.DataFrame,
    best: pd.DataFrame,
    directory: Path,
    metric: str = PRIMARY_METRIC,
) -> list[Path]:
    ylabel = METRIC_LABELS[metric]
    paths: list[Path] = []
    best_by_model = best.set_index("model")["config_id"]

    for model, folds in per_fold.groupby("model", sort=False):
        configs = list(dict.fromkeys(folds["config_id"]))
        if len(configs) < 2:
            continue
        many = len(configs) > MANY_CONFIGS
        labels = dict(zip(folds["config_id"], folds["label"].str.replace("\n", " · ") if many else folds["label"]))
        paths += _save_both_themes(
            lambda folds=folds, model=model, configs=configs, labels=labels, many=many: plots.score_boxplot(
                folds, group="config_id", metric=metric, order=_config_order(model, configs), labels=labels,
                highlight=best_by_model[model], title=MODEL_LABELS.get(model, model), ylabel=ylabel, rotate=many,
            ),
            f"cv_{model}",
            directory,
        )
        if many:
            paths += _save_factor_figures(folds, model, metric, ylabel, directory)

    top = per_fold.merge(best[["model", "config_id"]], on=["model", "config_id"])
    order = [m for m in MODELS if m in set(top["model"])] + sorted(set(top["model"]) - set(MODELS))
    means = top.groupby("model")[metric].mean()
    paths += _save_both_themes(
        lambda: plots.score_boxplot(
            top, group="model", metric=metric, order=order, labels=MODEL_LABELS, highlight=means.idxmax(), ylabel=ylabel,
        ),
        "models",
        directory,
    )
    return paths


def save_shap_figures(importance: pd.DataFrame, labels: dict[str, str], directory: Path, top: int = 20) -> list[Path]:
    """Uma figura por modelo a partir da tabela de `explain.importance` (de todos os modelos concatenados)."""
    paths = []
    for model, table in importance.groupby("model", sort=False):
        output = table["output"].iloc[0]
        paths += _save_both_themes(
            lambda table=table, model=model, output=output: plots.shap_importance(
                table, labels, top=top, title=f"{MODEL_LABELS.get(model, model)} · SHAP no teste",
                xlabel=f"média de |SHAP| (saída: {output})",
            ),
            f"shap_{model}",
            directory,
        )
    return paths


def save_test_figures(tables: dict[str, pd.DataFrame], classes: list[str], directory: Path,
                      metric: str = PRIMARY_METRIC) -> list[Path]:
    """Figuras do teste a partir das tabelas de `analysis.test_tables` (nada é recalculado nem retreinado)."""
    if "test_confusion" not in tables:
        return []
    confusion = tables["test_confusion"]
    present = list(dict.fromkeys(confusion["model"]))
    order = [m for m in MODELS if m in present] + [m for m in present if m not in MODELS]
    matrices = {
        MODEL_LABELS.get(m, m): confusion[confusion["model"] == m].pivot(index="y_true", columns="y_pred", values="n").to_numpy()
        for m in order
    }
    short = [CLASS3_SHORT.get(c, c) for c in classes]
    results = tables["test_results"].assign(label=lambda t: t["model"].map(lambda m: MODEL_LABELS.get(m, m)))
    paths = _save_both_themes(lambda: plots.confusion_matrices(matrices, short), "test_confusion", directory)
    paths += _save_both_themes(
        lambda: plots.score_bars(results, metric=metric, xlabel=f"{METRIC_LABELS[metric]} no teste"), "test_f1", directory
    )
    return paths
