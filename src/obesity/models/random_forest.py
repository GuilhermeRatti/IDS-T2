"""Random forest e baselines (piso de referência) como `Pipeline` completos.

A floresta roda na GPU (cuML/RAPIDS) quando ela existe e cai para o scikit-learn na CPU caso contrário.
Em ambos os casos o pré-processamento fica na CPU, dentro do Pipeline, e é ajustado a cada fold.
"""

from __future__ import annotations

import importlib.util
import logging
import warnings
from collections.abc import Iterable

from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from obesity.models.preprocessing import build_preprocessor

log = logging.getLogger(__name__)

DEVICES = ("auto", "gpu", "cpu")


def gpu_available() -> bool:
    """True se o cuML está instalado (`pip install -e ".[gpu]"`) e há uma GPU NVIDIA visível."""
    if importlib.util.find_spec("cuml") is None or importlib.util.find_spec("cupy") is None:
        return False
    try:
        import cupy

        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:  # driver ausente/incompatível: tratamos como "sem GPU"
        return False


def resolve_device(device: str = "auto") -> str:
    """'auto' -> 'gpu' se disponível, senão 'cpu'. 'gpu' explícito sem GPU é erro (não cai em silêncio para a CPU)."""
    if device not in DEVICES:
        raise ValueError(f"device deve ser um de {DEVICES}, recebi {device!r}")
    if device == "auto":
        return "gpu" if gpu_available() else "cpu"
    if device == "gpu" and not gpu_available():
        raise RuntimeError('GPU indisponível: instale com pip install -e ".[gpu]" e confira o driver (nvidia-smi)')
    return device


def _make_forest(device: str, *, n_estimators: int, min_samples_leaf: int, random_state: int) -> BaseEstimator:
    if device == "gpu":
        from cuml.ensemble import RandomForestClassifier as GpuRandomForestClassifier

        # O nvforest (usado na predição) foi compilado com o Treelite 4.7 e o pip instala o 4.8: aviso inofensivo
        # (as predições batem com as da CPU), mas sairia a cada predict.
        warnings.filterwarnings("ignore", message=".*originated from a newer Treelite version.*")
        return GpuRandomForestClassifier(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            max_depth=16,  # medido no NHANES (1 split): 4,6 s com 16 vs 7,1 s com 32, bacc 0,508 vs 0,506
            n_bins=128,  # candidatos de corte por variável; com 256 a bacc foi 0,510 vs 0,506 (ruído de 1 split) e ~10% mais lento
            max_batch_size=32768,  # nós processados por lote; maior = menos lançamentos de kernel
            n_streams=8,  # árvores treinadas em paralelo na GPU; com 1 stream o treino foi 2,4x mais lento (13,3 s vs 5,6 s)
            random_state=random_state,
            output_type="numpy",  # o Pipeline/scorers do sklearn esperam numpy, não cupy
        )
    return RandomForestClassifier(
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
        n_jobs=-1,
    )


def make_random_forest(
    columns: Iterable[str],
    *,
    device: str = "auto",
    n_estimators: int = 500,
    min_samples_leaf: int = 5,
    random_state: int = 42,
) -> Pipeline:
    """Pré-processamento por tipo + RandomForest (GPU ou CPU). `min_samples_leaf=5` evita folhas de 1 pessoa (dado ruidoso)."""
    device = resolve_device(device)
    log.info("Random forest em %s (%d árvores)", device.upper(), n_estimators)
    forest = _make_forest(device, n_estimators=n_estimators, min_samples_leaf=min_samples_leaf, random_state=random_state)
    return Pipeline([("preprocess", build_preprocessor(columns)), ("model", forest)])


def make_dummy(strategy: str = "most_frequent", *, random_state: int = 42) -> DummyClassifier:
    """Piso do projeto: ignora X. `most_frequent` = sempre a classe majoritária; `stratified` = sorteio pela prevalência."""
    return DummyClassifier(strategy=strategy, random_state=random_state)
