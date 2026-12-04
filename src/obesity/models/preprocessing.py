"""Pré-processamento por tipo de variável (`spec.kind`), para uso DENTRO de um `sklearn.Pipeline`.

Nada aqui é ajustado fora do fold: o `ColumnTransformer` só aprende (medianas, categorias) quando o
`Pipeline` completo é treinado no conjunto de treino de cada fold.

Ausentes não são ignorados: `add_indicator=True` guarda *quem* estava ausente, porque em vários casos o NaN
carrega informação (skip pattern de SMQ040/ALQ130, DBD900 e BPQ080 ausentes por ciclo).
"""

from __future__ import annotations

from collections.abc import Iterable

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from obesity.data import spec

# Categoria própria para "sem resposta" nas variáveis categóricas (os códigos reais do CDC são >= 1).
MISSING_CATEGORY = -1


def columns_by_kind(columns: Iterable[str]) -> dict[str, list[str]]:
    """Agrupa colunas pelo `kind` declarado na spec (mantém a ordem de `columns`)."""
    groups: dict[str, list[str]] = {}
    for name in columns:
        var = spec.get_variable(name)
        if var is None:
            raise KeyError(f"{name} não está na spec; declare-a em obesity.data.spec")
        groups.setdefault(var.kind, []).append(name)
    return groups


def build_preprocessor(columns: Iterable[str]) -> ColumnTransformer:
    """Imputação + codificação conforme o tipo; sem escalonamento (florestas não precisam).

    numeric      mediana + indicador de ausente
    binary/ordinal  moda + indicador de ausente (os códigos 1/2, 1..5 já são ordenáveis)
    categorical  NaN vira categoria própria + one-hot (categorias novas em teste são ignoradas)
    """
    groups = columns_by_kind(columns)
    transformers = []

    if spec.KIND_NUMERIC in groups:
        transformers.append(
            ("numeric", SimpleImputer(strategy="median", add_indicator=True), groups[spec.KIND_NUMERIC])
        )

    discrete = groups.get(spec.KIND_BINARY, []) + groups.get(spec.KIND_ORDINAL, [])
    if discrete:
        transformers.append(
            ("discrete", SimpleImputer(strategy="most_frequent", add_indicator=True), discrete)
        )

    if spec.KIND_CATEGORICAL in groups:
        categorical = Pipeline(
            [
                ("impute", SimpleImputer(strategy="constant", fill_value=MISSING_CATEGORY)),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(("categorical", categorical, groups[spec.KIND_CATEGORICAL]))

    # sparse_threshold=0: saída sempre densa (o one-hot sairia esparso e a floresta em GPU exige matriz densa).
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0, verbose_feature_names_out=False)


def build_normalized_preprocessor(columns: Iterable[str]) -> Pipeline:
    """Imputação/codificação (`build_preprocessor`) seguida do StandardScaler (média 0, desvio 1).

    É o pré-processamento de TODOS os experimentos. Média e desvio vêm só do conjunto em que ele é ajustado
    (treino do fold, ou os 70% no treino final) e são aplicados, sem reajuste, na validação/teste. Por isso
    valores da validação/teste podem cair fora da faixa vista no treino, e isso é esperado.
    """
    return Pipeline([("encode", build_preprocessor(columns)), ("scale", StandardScaler())])
