"""Explicação dos modelos finais (treinados nos 70%) com SHAP: quais variáveis pesam na classificação do IMC.

Método único para todos os modelos, para que as figuras sejam comparáveis:
  - `shap.PermutationExplainer` sobre o PIPELINE inteiro (pré-processamento + classificador). Assim os valores saem nas
    variáveis originais da spec (ex.: 55 no conjunto `full`), e não nas colunas internas (one-hot, indicadores de ausente).
    Um valor de SHAP é quanto aquela variável empurrou a saída da classe c para longe da média do fundo.
  - Saída explicada: probabilidade de cada classe (`predict_proba`). O SVM foi treinado sem probabilidades (retreiná-lo
    mudaria o modelo final), então nele explica-se a classe prevista em one-hot (0/1), na mesma escala.
  - Fundo (background, a "pessoa média" de referência): amostra do treino (70%). Linhas explicadas: amostra do teste (30%),
    nos modelos já avaliados por `obesity test` (o SHAP só lê os modelos; não treina, ajusta nem escolhe nada).
  - Sem seed (regra da equipe): as amostras mudam a cada execução; os SEQN usados são gravados junto com os valores.

O Dummy fica de fora: ele não olha X, então todo SHAP dele é zero (ou ruído do chute).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from obesity.evaluation.experiments import ExperimentData

SKIP_MODELS = ("dummy",)
OUTPUT_PROBA = "probabilidade"
OUTPUT_LABEL = "classe prevista (one-hot)"


@dataclass(frozen=True)
class ShapResult:
    model: str
    output: str  # OUTPUT_PROBA ou OUTPUT_LABEL
    values: np.ndarray  # (linhas explicadas, variáveis, classes)
    base_values: np.ndarray  # (linhas explicadas, classes)
    seqn: np.ndarray  # SEQN das linhas explicadas
    features: list[str]
    classes: list[str]


def load_final_pipeline(directory: Path | str) -> Pipeline:
    """Pré-processamento + classificador do treino final, como foram salvos por `run_final`."""
    directory = Path(directory)
    return Pipeline(
        [("preprocess", joblib.load(directory / "preprocessor.joblib")), ("model", joblib.load(directory / "model.joblib"))]
    )


def output_function(pipe: Pipeline, columns: list[str], n_classes: int, probe: pd.DataFrame):
    """Função numpy -> (n, classes) que o SHAP explica, e o nome da saída (probabilidade ou classe prevista)."""

    def as_frame(a: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(a, columns=columns)

    try:
        pipe.predict_proba(probe)
    except (AttributeError, NotImplementedError, ValueError, RuntimeError):
        def predicted_one_hot(a: np.ndarray) -> np.ndarray:
            pred = np.asarray(pipe.predict(as_frame(a))).astype(np.int64)
            return np.eye(n_classes)[pred]

        return predicted_one_hot, OUTPUT_LABEL

    def proba(a: np.ndarray) -> np.ndarray:
        return np.asarray(pipe.predict_proba(as_frame(a)), dtype=np.float64)

    return proba, OUTPUT_PROBA


def sample_rows(data: ExperimentData, partition: str, n: int) -> np.ndarray:
    """Índices (posições em `data.X`) de até `n` linhas sorteadas da partição, sem seed."""
    idx = np.flatnonzero(data.split["partition"].to_numpy() == partition)
    return np.sort(np.random.default_rng().choice(idx, size=min(n, len(idx)), replace=False))


def explain_model(
    data: ExperimentData,
    model: str,
    directory: Path | str,
    explain_idx: np.ndarray,
    background_idx: np.ndarray,
    permutations: int = 2,
) -> ShapResult:
    """Valores de SHAP de um modelo final nas linhas `explain_idx` (fundo: `background_idx`)."""
    import shap  # dependência opcional (extra "explain")

    columns = list(data.X.columns)
    pipe = load_final_pipeline(directory)
    background = data.X.iloc[background_idx]
    f, output = output_function(pipe, columns, len(data.classes), background.iloc[:2])
    masker = shap.maskers.Independent(background.to_numpy(dtype=np.float64), max_samples=len(background))
    explainer = shap.PermutationExplainer(f, masker, feature_names=columns)
    # cada permutação (ida e volta) custa 2·M+1 avaliações por linha; o SHAP exige pelo menos isso
    explanation = explainer(
        data.X.iloc[explain_idx].to_numpy(dtype=np.float64), max_evals=permutations * (2 * len(columns) + 1), silent=True
    )
    return ShapResult(
        model=model,
        output=output,
        values=np.asarray(explanation.values),
        base_values=np.asarray(explanation.base_values),
        seqn=data.seqn[explain_idx],
        features=columns,
        classes=list(data.classes),
    )


def to_long(result: ShapResult) -> pd.DataFrame:
    """Formato longo para gravar: SEQN, feature, class, shap (uma linha por pessoa × variável × classe)."""
    n, m, c = result.values.shape
    return pd.DataFrame(
        {
            "SEQN": np.repeat(result.seqn, m * c),
            "feature": np.tile(np.repeat(result.features, c), n),
            "class": np.tile(result.classes, n * m),
            "shap": result.values.reshape(-1),
        }
    )


def importance(result: ShapResult) -> pd.DataFrame:
    """Importância global: média de |SHAP| por variável e classe (+ total somando as classes), maior primeiro."""
    mean_abs = np.abs(result.values).mean(axis=0)  # (variáveis, classes)
    table = pd.DataFrame(mean_abs, index=result.features, columns=result.classes)
    table["total"] = table.sum(axis=1)
    table = table.sort_values("total", ascending=False)
    long = table.drop(columns="total").reset_index(names="feature").melt("feature", var_name="class", value_name="mean_abs_shap")
    rank = {name: i + 1 for i, name in enumerate(table.index)}
    return long.assign(model=result.model, output=result.output, rank=long["feature"].map(rank),
                       total=long["feature"].map(table["total"]))


def additivity_error(result: ShapResult, data: ExperimentData, directory: Path | str, explain_idx: np.ndarray) -> float:
    """Maior |base + soma dos SHAP − saída do modelo| (deve ser ~0: os valores de SHAP somam a previsão)."""
    pipe = load_final_pipeline(directory)
    f, _ = output_function(pipe, list(data.X.columns), len(data.classes), data.X.iloc[explain_idx[:2]])
    out = f(data.X.iloc[explain_idx].to_numpy(dtype=np.float64))
    return float(np.abs(result.base_values + result.values.sum(axis=1) - out).max())


def save_result(result: ShapResult, directory: Path, info: dict) -> Path:
    """Grava `<modelo>.parquet` (valores em formato longo) e `<modelo>.json` (amostras, saída, base) em `directory`."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{result.model}.parquet"
    to_long(result).to_parquet(path, index=False)
    meta = {"model": result.model, "output": result.output, "classes": result.classes,
            "base_value_mean": result.base_values.mean(axis=0).tolist(), "seed": None, **info}
    (directory / f"{result.model}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return path

