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



def load_values(directory: Path, model: str) -> tuple[pd.DataFrame, dict]:
    """Valores gravados por `save_result`: (formato longo SEQN/feature/class/shap, metadados do json)."""
    meta = json.loads((directory / f"{model}.json").read_text(encoding="utf-8"))
    return pd.read_parquet(directory / f"{model}.parquet"), meta


def imc_direction(long: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    """SHAP na direção do IMC: efeito de cada variável na CLASSE DE IMC ESPERADA (Σ índice da classe × saída da classe).

    Com as classes ordenadas (Normal/abaixo = 0, Sobrepeso = 1, Obesidade = 2), a classe esperada é P(Sobrepeso) +
    2·P(Obesidade). Como o SHAP é aditivo na saída, o SHAP dessa combinação é a mesma combinação dos SHAP por classe.
    Positivo = a variável empurra a pessoa para um IMC maior; negativo, para um IMC menor. Devolve SEQN, feature, shap_imc.
    """
    weights = {c: i for i, c in enumerate(classes)}
    out = long.assign(shap_imc=long["shap"] * long["class"].map(weights))
    return out.groupby(["SEQN", "feature"], as_index=False, sort=False)["shap_imc"].sum()


# --- Cor do gráfico de SHAP: valor da própria variável (frio = baixo, quente = alto) -------------------------------------
# "Alto" precisa significar "mais daquilo que a pergunta mede", e os códigos do CDC nem sempre seguem essa ordem.
NOMINAL_FOR_COLOR = ("RIAGENDR", "RIDRETH1", "DMDMARTL", "DR1DRSTZ")  # sem ordem natural: pontos cinza
COLOR_RECODE = {
    "DBQ700": {1: 4, 2: 3, 3: 2, 4: 1, 5: 0},  # 1=excelente ... 5=ruim -> alto = dieta mais saudável
    "SMQ040": {1: 2, 2: 1, 3: 0},  # todo dia > alguns dias > não fuma -> alto = fuma mais
    "DIQ010": {2: 0, 3: 1, 1: 2},  # não < limítrofe < sim -> alto = diabetes
    "DBQ197": {0: 0, 1: 1, 2: 2, 3: 3},  # frequência de leite; 4 = "variou" não tem lugar na escala -> cinza
}
YES_NO = {1: 1, 2: 0}  # binárias do CDC: 1 = Sim, 2 = Não -> alto = Sim


def color_values(X: pd.DataFrame) -> pd.DataFrame:
    """Valor de cada variável na escala 0 (baixo) .. 1 (alto) para colorir o SHAP; NaN = sem cor (cinza).

    Recodifica antes (veja `COLOR_RECODE`, `YES_NO`) e escala por variável entre os percentis 5 e 95 (valores além
    disso saturam), para um extremo raro não deixar todo o resto da mesma cor.
    """
    from obesity.data import spec

    out = {}
    for name in X.columns:
        col = X[name].astype(float)
        if name in NOMINAL_FOR_COLOR:
            col = col * np.nan
        elif name in COLOR_RECODE:
            col = col.map(COLOR_RECODE[name])
        elif (var := spec.get_variable(name)) is not None and var.kind == spec.KIND_BINARY:
            col = col.map(YES_NO)
        valid = col.dropna()
        if valid.empty:
            out[name] = col
            continue
        lo, hi = valid.quantile(0.05), valid.quantile(0.95)
        if hi <= lo:
            lo, hi = valid.min(), valid.max()
        out[name] = ((col - lo) / (hi - lo)).clip(0, 1) if hi > lo else col * 0 + 0.5
    return pd.DataFrame(out, index=X.index)


# --- SHAP por categoria: onde o gráfico principal fica cinza --------------------------------------------------------------
MISSING_LABEL = "sem resposta"
PRESENT_LABEL = "com valor"


def top_features(values: pd.DataFrame, top: int = 20) -> list[str]:
    """Variáveis de maior média de |SHAP na direção do IMC|, da maior para a menor (`values`: feature, shap_imc)."""
    return values.groupby("feature")["shap_imc"].apply(lambda s: s.abs().mean()).sort_values(ascending=False).index[:top].tolist()


def category_panels(values: pd.DataFrame, X: pd.DataFrame, seqn, book: dict, features: list[str],
                    min_missing: float = 0.05, max_panels: int = 8) -> list[tuple[str, pd.DataFrame, list[str]]]:
    """Painéis do SHAP por categoria para as variáveis de `features` que ficam cinza no gráfico principal:
    sem ordem natural (`NOMINAL_FOR_COLOR`) ou com pelo menos `min_missing` de ausentes entre as pessoas explicadas.

    Categoria de cada pessoa: o rótulo oficial do código (codebook) nas variáveis não numéricas, "com valor" nas numéricas
    e "sem resposta" nos ausentes (para o modelo, a ausência é uma coluna própria: imputação + indicador).
    Devolve [(variável, DataFrame com category e shap_imc, ordem das categorias)].
    """
    from obesity.data import codebook, spec

    raw = X.set_axis(pd.Index(seqn, name="SEQN"))
    panels = []
    for name in features:
        sub = values[values["feature"] == name]
        x = raw.loc[sub["SEQN"].to_numpy(), name].to_numpy(dtype=float)
        missing = np.isnan(x)
        if name not in NOMINAL_FOR_COLOR and missing.mean() < min_missing:
            continue
        var = spec.get_variable(name)
        if var is not None and var.kind != spec.KIND_NUMERIC:
            names = codebook.value_labels(book.get(name))
            codes = sorted(set(x[~missing]))
            label = {c: (names.get(c) or f"{c:g}")[:30] for c in codes}
            order = list(dict.fromkeys(label[c] for c in codes))
            category = [MISSING_LABEL if np.isnan(v) else label[v] for v in x]
        else:
            order = [PRESENT_LABEL]
            category = np.where(missing, MISSING_LABEL, PRESENT_LABEL)
        if missing.any():
            order.append(MISSING_LABEL)
        panels.append((name, pd.DataFrame({"category": category, "shap_imc": sub["shap_imc"].to_numpy()}), order))
        if len(panels) == max_panels:
            break
    return panels
