"""Configurações testadas por modelo (fonte única da bateria de experimentos).

Para testar outra configuração, acrescente um dicionário à lista do modelo: `obesity cv` só treina as que
ainda não têm resultado. Os valores precisam ser serializáveis em JSON (listas, não tuplas).

Cada configuração é identificada por `config_id` (nome da pasta dos artefatos) e exibida nos gráficos por
`config_label` (curto, uma linha por parâmetro).
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import product

from obesity.models import MODELS


def _grid(**axes) -> list[dict]:
    names = list(axes)
    return [dict(zip(names, values)) for values in product(*axes.values())]


GRIDS: dict[str, list[dict]] = {
    # Piso: chute uniforme entre as 3 classes (F1 macro esperado ~0,33)
    "dummy": [{"strategy": "uniform"}],
    # 10 configs: vizinhança pequena -> grande; voto simples ou ponderado pela distância
    "knn": _grid(n_neighbors=[5, 15, 31, 51, 101], weights=["uniform", "distance"]),
    # 12 configs: tamanho da floresta, tamanho mínimo da folha (regularização) e nº de variáveis por corte
    "random_forest": _grid(n_estimators=[100, 500], min_samples_leaf=[1, 5, 20], max_features=["sqrt", 0.3]),
    # 11 configs: RBF (C × gamma) e linear (C). gamma="scale" = 1/(nº de colunas × variância) ≈ 0,008 aqui
    "svm": _grid(kernel=["rbf"], C=[0.1, 1, 10], gamma=[0.001, "scale", 0.05]) + _grid(kernel=["linear"], C=[0.1, 1]),
    # 8 configs: arquitetura × regularização L2 (alpha); adam, early stopping
    "mlp": _grid(hidden_layer_sizes=[[64], [128], [128, 64], [256, 128]], alpha=[1e-4, 1e-2]),
    # 12 configs: rede densa em PyTorch (batch norm, AdamW, lr 1e-3, lote 256, parada antecipada com paciência 15):
    # arquitetura × dropout × decaimento de pesos
    "neural_net": _grid(hidden_layer_sizes=[[128, 64], [256, 128], [512, 256, 128]], dropout=[0.1, 0.3], weight_decay=[1e-4, 1e-2]),
    # 54 configs: ResNet tabular (arquitetura fixa em estimators.RESNET_FIXED) × técnicas de treino.
    # Taxa inicial por otimizador: AdamW/RAdam 1e-3, SGD 5e-2 (momento de Nesterov 0,9). Warmup em épocas.
    "resnet": _grid(
        optimizer=["adamw", "radam", "sgd"],
        init=["default", "kaiming", "xavier"],
        warmup_epochs=[0, 3],
        scheduler=["none", "cosine", "plateau"],
    ),
}
assert set(GRIDS) == set(MODELS)

_ABBREV = {
    "n_neighbors": "k",
    "n_estimators": "árvores",
    "min_samples_leaf": "folha",
    "max_features": "mf",
    "gamma": "γ",
    "alpha": "α",
    "dropout": "drop",
    "weight_decay": "wd",
    "warmup_epochs": "warmup",
}
_HIDDEN_KEYS = {"weights", "kernel", "hidden_layer_sizes", "strategy", "optimizer", "init", "scheduler"}  # o valor já se explica sozinho


def _fmt(value) -> str:
    if isinstance(value, (list, tuple)):
        return "-".join(_fmt(v) for v in value)
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def config_id(params: Mapping) -> str:
    """Identificador estável e legível (nome de pasta): 'n_neighbors=15__weights=distance'."""
    return "__".join(f"{k}={_fmt(v)}" for k, v in params.items()) or "default"


def config_label(params: Mapping) -> str:
    """Rótulo curto para eixos: um parâmetro por linha ('k=15\\ndistance')."""
    parts = [_fmt(v) if k in _HIDDEN_KEYS else f"{_ABBREV.get(k, k)}={_fmt(v)}" for k, v in params.items()]
    return "\n".join(parts) or "padrão"


def grid_size() -> dict[str, int]:
    return {model: len(configs) for model, configs in GRIDS.items()}
