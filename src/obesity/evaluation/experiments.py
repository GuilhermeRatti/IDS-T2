"""Executor dos experimentos: validação cruzada nos folds salvos e treino final da melhor configuração.

Fluxo (alvo: uma tarefa de `targets.TARGET_TASKS`, padrão 3 classes; IMC, peso e altura nunca entram em X, veja `load_dataset`):
  1. `run_cv_config`: para cada fold da divisão salva, ajusta o pré-processamento (imputação, one-hot e
     StandardScaler) e o modelo SÓ no treino do fold, aplica-os na validação e guarda tudo.
  2. `best_configs`: a melhor configuração de cada modelo pela média do F1 macro nos folds.
  3. `run_final`: retreina essa configuração nos 70% de treino inteiros (novo pré-processamento, ajustado
     só neles) e avalia uma única vez nos 30% de teste.

Cada conjunto de variáveis (`spec.FEATURE_SETS`) é uma bateria independente, com a mesma divisão e a mesma grade.
Artefatos (em `data/experiments/<conjunto>/`; nunca a divisão em si, que está só em `data/splits/`):
  cv/<modelo>/<config>/config.json                   modelo, parâmetros, dispositivo, divisão usada, versões
  cv/<modelo>/<config>/fold_<k>/preprocessor.joblib  imputação + one-hot + StandardScaler ajustados no treino do fold
  cv/<modelo>/<config>/fold_<k>/model.joblib         classificador treinado
  cv/<modelo>/<config>/fold_<k>/predictions.parquet  SEQN, classe real e prevista na validação
  cv/<modelo>/<config>/fold_<k>/metrics.json         métricas e tempos (gravado por último: marca o fold como pronto)
  test/<modelo>/<config>/...                         o mesmo, para o treino final (70%) e o teste (30%)
"""

from __future__ import annotations

import importlib.metadata
import json
import shutil
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from obesity.data import spec
from obesity.data.dataset import load_dataset
from obesity.data.targets import DEFAULT_TASK, TARGET_3, TARGET_TASKS
from obesity.evaluation import split as splitting
from obesity.evaluation.metrics import PRIMARY_METRIC, compute_metrics, encode_target, summarize
from obesity.models.estimators import make_pipeline, resolve_model_device
from obesity.models.grids import GRIDS, config_id, config_label

_COMPRESS = 3  # joblib: a floresta de 500 árvores cai de ~150-420 MB para ~40-75 MB por fold (+1-3 s para gravar)


@dataclass(frozen=True)
class ExperimentData:
    X: pd.DataFrame
    y: np.ndarray  # classes 0..k-1, na ordem de `classes`
    classes: list[str]
    seqn: np.ndarray
    split: pd.DataFrame  # alinhada às linhas de X
    split_hash: str
    feature_set: str = spec.DEFAULT_FEATURE_SET  # chave de spec.FEATURE_SETS (quais colunas estão em X)
    task: str = DEFAULT_TASK  # chave de targets.TARGET_TASKS (qual alvo e quais classes)


def battery_name(feature_set: str = spec.DEFAULT_FEATURE_SET, task: str = DEFAULT_TASK) -> str:
    """Nome da bateria (pasta em data/experiments e reports/experiments). O alvo de 3 classes mantém o nome antigo
    (só o conjunto de variáveis: "full", "controllable"); as outras tarefas ganham sufixo: "full__6_extremes"."""
    if task not in TARGET_TASKS:
        raise KeyError(f"Tarefa desconhecida: {task} (opções: {', '.join(TARGET_TASKS)})")
    return feature_set if task == DEFAULT_TASK else f"{feature_set}__{task}"


def load_experiment_data(feature_set: str = spec.DEFAULT_FEATURE_SET, task: str = DEFAULT_TASK) -> ExperimentData:
    """Dataset (X sem IMC/peso/altura) + alvo da tarefa + divisão salva, alinhados linha a linha.

    A divisão é a MESMA para todas as tarefas: quem é teste continua teste, e cada fold continua o mesmo. Tarefas com
    só algumas classes (ex.: "6_extremes") apenas deixam de fora as pessoas das outras classes.
    """
    t = TARGET_TASKS[task]
    ds = load_dataset(feature_set=feature_set)
    raw_split = splitting.load_split()
    aligned = splitting.align(raw_split, ds.meta["SEQN"])
    y = (ds.y3 if t.column == TARGET_3 else ds.y6).reset_index(drop=True)
    keep = y.isin(t.classes).to_numpy()
    y = y[keep].cat.remove_unused_categories()  # mantém a ordem (menor -> maior IMC); códigos 0..k-1
    return ExperimentData(
        X=ds.X.reset_index(drop=True)[keep].reset_index(drop=True),
        y=encode_target(y),
        classes=[str(c) for c in y.cat.categories],
        seqn=ds.meta["SEQN"].to_numpy()[keep],
        split=aligned[keep].reset_index(drop=True),
        split_hash=splitting.split_hash(raw_split),
        feature_set=feature_set,
        task=task,
    )


# ---------------------------------------------------------------------------------------------
# Um treino (usado tanto em cada fold quanto no treino final)
# ---------------------------------------------------------------------------------------------


def _versions(device: str) -> dict[str, str]:
    packages = ["scikit-learn", "numpy", "pandas"] + (["cuml-cu12"] if device == "gpu" else [])
    out = {}
    for name in packages:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = "?"
    return out


def _fit_and_save(
    data: ExperimentData, model: str, params: Mapping, device: str, train: np.ndarray, evaluate: np.ndarray, out: Path
) -> dict:
    """Ajusta pré-processamento + modelo em `train`, prevê `evaluate` e grava os artefatos em `out` (atomicamente)."""
    pipe = make_pipeline(model, params, data.X.columns, device)
    start = time.perf_counter()
    pipe.fit(data.X.iloc[train], data.y[train])
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    y_pred = np.asarray(pipe.predict(data.X.iloc[evaluate])).astype(np.int64)
    predict_seconds = time.perf_counter() - start

    record = {
        **compute_metrics(data.y[evaluate], y_pred),
        "n_train": int(len(train)),
        "n_eval": int(len(evaluate)),
        "fit_seconds": round(fit_seconds, 3),
        "predict_seconds": round(predict_seconds, 3),
    }
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    joblib.dump(pipe.named_steps["preprocess"], tmp / "preprocessor.joblib", compress=_COMPRESS)
    joblib.dump(pipe.named_steps["model"], tmp / "model.joblib", compress=_COMPRESS)
    pd.DataFrame({"SEQN": data.seqn[evaluate], "y_true": data.y[evaluate], "y_pred": y_pred}).to_parquet(
        tmp / "predictions.parquet", index=False
    )
    (tmp / "metrics.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    return record


def _write_config(directory: Path, data: ExperimentData, model: str, params: Mapping, device: str, **extra) -> None:
    config = {
        "model": model,
        "params": dict(params),
        "config_id": config_id(params),
        "device": device,
        "target": TARGET_TASKS[data.task].column,
        "task": data.task,
        "classes": data.classes,
        "split_hash": data.split_hash,
        "feature_set": data.feature_set,
        "features": list(data.X.columns),
        "preprocessing": "imputação (mediana/moda) + indicadores de ausente + one-hot + StandardScaler, ajustados só no treino",
        "seed": None,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "versions": _versions(device),
        **extra,
    }
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _feature_set_of(config: Mapping) -> str:
    # A bateria original (anterior aos conjuntos de variáveis) não gravava o campo e usava todas as variáveis
    return config.get("feature_set", spec.DEFAULT_FEATURE_SET)


def _task_of(config: Mapping) -> str:
    # Baterias anteriores às tarefas não gravavam o campo e eram todas de 3 classes
    return config.get("task", DEFAULT_TASK)


def _check_same_split(directory: Path, data: ExperimentData) -> None:
    config_path = directory / "config.json"
    if not config_path.exists():
        return
    config = _read_json(config_path)
    if config["split_hash"] != data.split_hash:
        raise RuntimeError(
            f"{directory} foi gerado com outra divisão ({config['split_hash']} ≠ {data.split_hash}). "
            "Apague os resultados antigos ou use --force."
        )
    if _feature_set_of(config) != data.feature_set:
        raise RuntimeError(f"{directory} é do conjunto de variáveis {_feature_set_of(config)}, não {data.feature_set}")
    if _task_of(config) != data.task:
        raise RuntimeError(f"{directory} é da tarefa {_task_of(config)}, não {data.task}")


# ---------------------------------------------------------------------------------------------
# Validação cruzada
# ---------------------------------------------------------------------------------------------


def cv_config_dir(model: str, params: Mapping, root: Path) -> Path:
    return root / model / config_id(params)


def is_cv_complete(directory: Path, n_folds: int) -> bool:
    return (directory / "config.json").exists() and all(
        (directory / f"fold_{k}" / "metrics.json").exists() for k in range(1, n_folds + 1)
    )


def run_cv_config(
    data: ExperimentData,
    model: str,
    params: Mapping,
    *,
    root: Path,
    device: str = "auto",
    force: bool = False,
) -> pd.DataFrame | None:
    """Treina e avalia uma configuração em todos os folds. Devolve as métricas por fold, ou None se já existia.

    Idempotente: uma configuração completa não é refeita (sem seed, refazer daria outro resultado); uma
    incompleta (execução interrompida) recomeça do zero. `force=True` refaz mesmo se completa.
    """
    directory = cv_config_dir(model, params, root)
    folds = list(splitting.fold_indices(data.split))
    if not force:
        _check_same_split(directory, data)
        if is_cv_complete(directory, len(folds)):
            return None
    shutil.rmtree(directory, ignore_errors=True)
    device = resolve_model_device(model, device)
    _write_config(directory, data, model, params, device, n_folds=len(folds))

    rows = []
    for k, train, val in folds:
        record = _fit_and_save(data, model, params, device, train, val, directory / f"fold_{k}")
        rows.append({"model": model, "config_id": config_id(params), "fold": k, **record})
    return pd.DataFrame(rows)


def collect_cv_results(root: Path, split_hash: str | None = None) -> pd.DataFrame:
    """Uma linha por (modelo, configuração, fold), lida dos `metrics.json`. Ignora configurações incompletas.

    Se `split_hash` vier, exige que todos os resultados sejam dessa divisão.
    """
    rows = []
    for config_path in sorted(root.glob("*/*/config.json")):
        config = _read_json(config_path)
        fold_files = sorted(config_path.parent.glob("fold_*/metrics.json"))
        if len(fold_files) != config["n_folds"]:
            continue
        if split_hash is not None and config["split_hash"] != split_hash:
            raise RuntimeError(f"{config_path.parent} é de outra divisão ({config['split_hash']} ≠ {split_hash})")
        for fold_file in fold_files:
            rows.append(
                {
                    "model": config["model"],
                    "config_id": config["config_id"],
                    "label": config_label(config["params"]),
                    "params": json.dumps(config["params"]),
                    "device": config["device"],
                    "split_hash": config["split_hash"],
                    "feature_set": _feature_set_of(config),
                    "task": _task_of(config),
                    "fold": int(fold_file.parent.name.removeprefix("fold_")),
                    **_read_json(fold_file),
                }
            )
    results = pd.DataFrame(rows)
    if not results.empty and results["split_hash"].nunique() > 1:
        raise RuntimeError(f"Resultados de divisões diferentes em {root}: {sorted(results['split_hash'].unique())}")
    for column, what in (("feature_set", "Conjuntos de variáveis"), ("task", "Tarefas (alvos)")):
        if not results.empty and results[column].nunique() > 1:
            raise RuntimeError(f"{what} misturados em {root}: {sorted(results[column].unique())}")
    return results


def summarize_cv(per_fold: pd.DataFrame) -> pd.DataFrame:
    """Média ± desvio por (modelo, configuração), mais o tempo médio de treino por fold."""
    out = summarize(per_fold, ["model", "config_id", "label", "params"])
    fit = per_fold.groupby(["model", "config_id"], sort=False)["fit_seconds"].mean().rename("fit_seconds_mean")
    return out.merge(fit, on=["model", "config_id"])


def best_configs(per_fold: pd.DataFrame, metric: str = PRIMARY_METRIC) -> pd.DataFrame:
    """Uma linha por modelo: a configuração de maior média de `metric` nos folds (empate: menor desvio)."""
    summary = summarize_cv(per_fold)
    ranked = summary.sort_values([f"{metric}_mean", f"{metric}_std"], ascending=[False, True])
    return ranked.groupby("model", sort=False).head(1).reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# Treino final (70%) e teste (30%)
# ---------------------------------------------------------------------------------------------


# Acordo da equipe: o teste é usado UMA vez, no fim do pipeline inteiro (usá-lo para decidir algo seria
# overfitting indireto). Este arquivo marca que a avaliação no teste já aconteceu; depois dele, `obesity test` recusa.
TEST_LOCK_NAME = "test_done.json"


def final_test_lock_path(root: Path) -> Path:
    return root / TEST_LOCK_NAME


def missing_cv_configs(per_fold: pd.DataFrame, grids: Mapping[str, list] | None = None) -> list[str]:
    """Configurações da grade sem validação cruzada completa (`modelo/config`)."""
    done = set(zip(per_fold["model"], per_fold["config_id"])) if not per_fold.empty else set()
    return [f"{m}/{config_id(p)}" for m, configs in (grids or GRIDS).items() for p in configs if (m, config_id(p)) not in done]


def final_test_blockers(per_fold: pd.DataFrame, root: Path, grids: Mapping[str, list] | None = None) -> list[str]:
    """Motivos para NÃO rodar o teste agora (lista vazia = pode rodar)."""
    problems = []
    if final_test_lock_path(root).exists():
        lock = _read_json(final_test_lock_path(root))
        problems.append(f"o teste já foi usado em {lock['finished_at']} (o acordo é usá-lo uma única vez; veja {final_test_lock_path(root)})")
    missing = missing_cv_configs(per_fold, grids)
    if missing:
        problems.append(f"{len(missing)} configuração(ões) da grade sem validação cruzada completa: {', '.join(missing[:5])}"
                        + (" ..." if len(missing) > 5 else ""))
    return problems


def write_final_test_lock(best: pd.DataFrame, split_hash_: str, root: Path, feature_set: str = spec.DEFAULT_FEATURE_SET,
                          task: str = DEFAULT_TASK) -> Path:
    lock = {
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "split_hash": split_hash_,
        "feature_set": feature_set,
        "task": task,
        "configs": dict(zip(best["model"], best["config_id"])),
    }
    path = final_test_lock_path(root)
    path.write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def run_final(
    data: ExperimentData,
    model: str,
    params: Mapping,
    *,
    root: Path,
    device: str = "auto",
    force: bool = False,
    selected_by: dict | None = None,
) -> dict | None:
    """Retreina `params` nos 70% de treino e avalia nos 30% de teste. Devolve as métricas, ou None se já existia."""
    directory = final_dir(model, params, root)
    if not force:
        _check_same_split(directory, data)
        if (directory / "config.json").exists():
            return None
    device = resolve_model_device(model, device)
    train, test = splitting.train_test_indices(data.split)
    record = _fit_and_save(data, model, params, device, train, test, directory)
    _write_config(directory, data, model, params, device, selected_by=selected_by or {})  # por último: marca como pronto
    return record


def final_dir(model: str, params: Mapping, root: Path) -> Path:
    return root / model / config_id(params)


def collect_test_results(root: Path, split_hash: str | None = None) -> pd.DataFrame:
    """Uma linha por modelo avaliado no teste (com a pasta dos artefatos, para ler as predições)."""
    rows = []
    for config_path in sorted(root.glob("*/*/config.json")):
        config = _read_json(config_path)
        if split_hash is not None and config["split_hash"] != split_hash:
            raise RuntimeError(f"{config_path.parent} é de outra divisão ({config['split_hash']} ≠ {split_hash})")
        rows.append(
            {
                "model": config["model"],
                "config_id": config["config_id"],
                "label": config_label(config["params"]),
                "device": config["device"],
                "directory": str(config_path.parent),
                **_read_json(config_path.parent / "metrics.json"),
            }
        )
    return pd.DataFrame(rows)


def load_predictions(directory: Path | str) -> pd.DataFrame:
    return pd.read_parquet(Path(directory) / "predictions.parquet")
