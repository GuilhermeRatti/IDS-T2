"""Divisão única treino/teste (70/30) + K-fold (k=5) no treino, sorteada SEM seed e salva em disco.

Metodologia da equipe:
  1. Sorteio aleatório (não estratificado, sem seed) de 30% das pessoas para o TESTE. Ele só é usado no fim,
     com a melhor configuração de cada modelo.
  2. Os 70% restantes (TREINO) são divididos em k folds (aleatório, não estratificado, sem seed).
  3. A divisão é feita UMA única vez e salva em `data/splits/split.csv`; todos os experimentos usam a mesma.
     Como não há seed, sortear de novo daria outra divisão: por isso `save_split` se recusa a sobrescrever.

O arquivo guarda só a partição de cada `SEQN` (não repete os dados): os conjuntos são reconstruídos juntando-o
com `nhanes_adults.parquet`. `split_hash` identifica a divisão, e cada resultado de experimento o registra.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split

from obesity.paths import SPLIT_INFO_PATH, SPLIT_PATH

TRAIN, TEST = "train", "test"
TEST_SIZE = 0.30
N_FOLDS = 5


def make_split(seqn: pd.Series, *, test_size: float = TEST_SIZE, n_folds: int = N_FOLDS) -> pd.DataFrame:
    """Sorteia teste e folds. Devolve uma linha por SEQN: `partition` (train/test) e `fold` (1..k; vazio no teste).

    `random_state=None` de propósito: cada chamada usa entropia nova do sistema (nenhuma seed fixa).
    """
    seqn = pd.Series(seqn).to_numpy()
    if len(np.unique(seqn)) != len(seqn):
        raise ValueError("SEQN duplicado")
    train_ids, test_ids = train_test_split(seqn, test_size=test_size, shuffle=True, random_state=None)
    fold = pd.Series(pd.NA, index=train_ids, dtype="Int64")
    for k, (_, val_pos) in enumerate(KFold(n_folds, shuffle=True, random_state=None).split(train_ids), start=1):
        fold.iloc[val_pos] = k

    split = pd.concat(
        [
            pd.DataFrame({"SEQN": train_ids, "partition": TRAIN, "fold": fold.to_numpy()}),
            pd.DataFrame({"SEQN": test_ids, "partition": TEST, "fold": pd.array([pd.NA] * len(test_ids), dtype="Int64")}),
        ]
    )
    return split.sort_values("SEQN", ignore_index=True)


def split_info(split: pd.DataFrame, y: pd.Series | None = None) -> dict:
    """Resumo legível da divisão (tamanhos e, se `y` vier alinhado a `split`, a proporção das classes)."""
    info = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "split_hash": split_hash(split),
        "n_total": len(split),
        "n_train": int((split["partition"] == TRAIN).sum()),
        "n_test": int((split["partition"] == TEST).sum()),
        "n_per_fold": {int(k): int(n) for k, n in split["fold"].value_counts().sort_index().items()},
    }
    if y is not None:
        parts = split["fold"].astype("string").fillna(TEST).to_numpy()
        info["class_share"] = {
            str(part): {str(c): round(float(s), 4) for c, s in y[parts == part].value_counts(normalize=True, sort=False).items()}
            for part in [TEST, *[str(k) for k in sorted(info["n_per_fold"])]]
        }
    return info


def split_hash(split: pd.DataFrame) -> str:
    """Impressão digital da divisão (12 hex). Independe da ordem das linhas."""
    canon = split.sort_values("SEQN")[["SEQN", "partition", "fold"]].astype("string").fillna("")
    return hashlib.sha256(canon.to_csv(index=False).encode()).hexdigest()[:12]


def save_split(split: pd.DataFrame, info: dict, path: Path = SPLIT_PATH, info_path: Path = SPLIT_INFO_PATH) -> Path:
    """Grava a divisão. Recusa sobrescrever: sem seed, um novo sorteio invalidaria todos os resultados já obtidos."""
    if path.exists():
        raise FileExistsError(
            f"{path} já existe. A divisão é sorteada uma única vez; para refazê-la (e invalidar os experimentos), apague o arquivo à mão."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    split.to_csv(tmp, index=False)
    tmp.replace(path)  # escrita atômica: ou o arquivo inteiro existe, ou nada
    info_path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_split(path: Path = SPLIT_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} não existe. Rode `obesity split` (uma única vez).")
    return pd.read_csv(path, dtype={"SEQN": "int64", "partition": "string", "fold": "Int64"})


def align(split: pd.DataFrame, seqn: pd.Series) -> pd.DataFrame:
    """Reordena a divisão na ordem das linhas do dataset e confere que as duas cobrem exatamente as mesmas pessoas."""
    seqn = pd.Series(seqn).astype("int64")
    if len(split) != len(seqn) or set(split["SEQN"]) != set(seqn):
        raise ValueError(
            "A divisão salva não corresponde ao dataset atual (o build mudou?). "
            f"Divisão: {len(split)} SEQN; dataset: {len(seqn)} SEQN."
        )
    return split.set_index("SEQN").loc[seqn.to_numpy()].reset_index()


def fold_indices(aligned: pd.DataFrame) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """(fold, posições de treino, posições de validação) para cada fold, só dentro da partição de treino."""
    fold = aligned["fold"].to_numpy(dtype="float64", na_value=np.nan)
    for k in sorted(int(f) for f in np.unique(fold[~np.isnan(fold)])):
        yield k, np.flatnonzero(~np.isnan(fold) & (fold != k)), np.flatnonzero(fold == k)


def train_test_indices(aligned: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Posições dos 70% de treino (todos os folds) e dos 30% de teste."""
    part = aligned["partition"].to_numpy()
    return np.flatnonzero(part == TRAIN), np.flatnonzero(part == TEST)
