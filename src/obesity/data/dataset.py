"""Interface de leitura do dataset processado para a fase de modelagem.

Toda a modelagem deve obter os dados por `load_dataset()`. Ele garante, em um só lugar, a regra
central do projeto: IMC, peso e altura NÃO entram em X (senão o modelo só reconstrói o IMC = peso/altura²).
  - X          indicadores comportamentais/demográficos/clínicos (o "modelo principal")
  - X_ceiling  peso e altura; SOMENTE para o modelo-teto de referência
  - y6 / y3    alvos ordenados (6 classes OMS / 3 classes clínicas)
  - meta       SEQN, CYCLE e IMC (para análises, nunca como feature)

`feature_set` escolhe as colunas de X (`spec.FEATURE_SETS`): "full" (todas) ou "controllable" (só hábitos).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from obesity.data import spec
from obesity.data.targets import TARGET_3, TARGET_6
from obesity.paths import DATASET_PATH

_FORBIDDEN_IN_X = {"SEQN", "CYCLE", "BMXBMI", "BMXWT", "BMXHT", TARGET_6, TARGET_3}


@dataclass(frozen=True)
class Dataset:
    X: pd.DataFrame
    y6: pd.Series
    y3: pd.Series
    X_ceiling: pd.DataFrame
    meta: pd.DataFrame

    @property
    def cycles(self) -> pd.Series:
        return self.meta["CYCLE"]


def split_dataset(df: pd.DataFrame, feature_set: str = spec.DEFAULT_FEATURE_SET) -> Dataset:
    features = spec.feature_set_names(feature_set)
    leaked = _FORBIDDEN_IN_X & set(features)
    if leaked:
        raise AssertionError(f"Vazamento: {sorted(leaked)} está marcado como feature na spec")
    if not df["SEQN"].is_unique:
        raise AssertionError("SEQN duplicado no dataset")
    if df[[TARGET_6, TARGET_3]].isna().any().any():
        raise AssertionError("Alvo com valores ausentes")

    return Dataset(
        X=df[features].copy(),
        y6=df[TARGET_6].copy(),
        y3=df[TARGET_3].copy(),
        X_ceiling=df[spec.names_with_role(spec.ROLE_CEILING)].copy(),
        meta=df[["SEQN", "CYCLE", "BMXBMI"]].copy(),
    )


def load_processed(path: Path = DATASET_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} não existe. Rode `obesity build`.")
    return pd.read_parquet(path)


def load_dataset(path: Path = DATASET_PATH, feature_set: str = spec.DEFAULT_FEATURE_SET) -> Dataset:
    return split_dataset(load_processed(path), feature_set)
