"""Fábrica dos classificadores comparados: Dummy (chute), KNN, Random Forest, SVM, MLP (scikit-learn) e rede neural (PyTorch).

Regra da equipe: NENHUMA seed. Nenhum `random_state` é passado (o padrão de sklearn e cuML é `None`, isto é,
aleatoriedade nova a cada treino). Variação entre execuções faz parte do resultado.

Cada estimador entra em um `Pipeline` com o pré-processamento normalizado (`make_pipeline`), que é ajustado só
no conjunto de treino.

Dispositivo (medido nesta base, ~18 mil linhas × 122 colunas, 1 fold): o SVM na GPU (cuML) treina de 10 a 40×
mais rápido que no scikit-learn (0,6–7 s contra 35–90 s), com acurácia igual a ±0,002; ambos usam um-contra-um
para multiclasse. KNN e floresta são mais rápidos na CPU, e o MLP do scikit-learn só roda na CPU. A rede neural
(PyTorch) usa a GPU se o torch enxergar CUDA.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import SVC

from obesity.models import MODELS
from obesity.models.device import resolve_device, torch_cuda_available
from obesity.models.preprocessing import build_normalized_preprocessor

MODEL_LABELS = {
    "dummy": "Dummy", "knn": "KNN", "random_forest": "Random Forest", "svm": "SVM", "mlp": "MLP", "neural_net": "Rede neural", "resnet": "ResNet tabular",
}
# Onde cada modelo treina com device="auto" (veja o docstring)
DEFAULT_DEVICE = {"dummy": "cpu", "knn": "cpu", "random_forest": "cpu", "svm": "auto", "mlp": "cpu", "neural_net": "auto", "resnet": "auto"}


def _dummy(params: Mapping, device: str) -> BaseEstimator:
    return DummyClassifier(strategy=params.get("strategy", "uniform"))  # uniform = chute aleatório entre as classes


def _knn(params: Mapping, device: str) -> BaseEstimator:
    return KNeighborsClassifier(n_jobs=-1, **params)


def _random_forest(params: Mapping, device: str) -> BaseEstimator:
    if device == "gpu":
        from cuml.ensemble import RandomForestClassifier as GpuRandomForestClassifier

        # O nvforest foi compilado com o Treelite 4.7 e o pip instala o 4.8: aviso inofensivo a cada predict.
        warnings.filterwarnings("ignore", message=".*originated from a newer Treelite version.*")
        return GpuRandomForestClassifier(output_type="numpy", n_streams=8, **params)
    return RandomForestClassifier(n_jobs=-1, **params)


def _svm(params: Mapping, device: str) -> BaseEstimator:
    if device == "gpu":
        from cuml.svm import SVC as GpuSVC

        return GpuSVC(output_type="numpy", cache_size=2000, **params)  # output_type: os scorers do sklearn esperam numpy
    return SVC(cache_size=2000, **params)


def _mlp(params: Mapping, device: str) -> BaseEstimator:
    params = dict(params)
    if "hidden_layer_sizes" in params:  # o JSON da config guarda listas; o sklearn espera tupla
        params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
    # early_stopping separa 10% do treino do fold (nunca a validação) para decidir quando parar
    defaults = {"early_stopping": True, "n_iter_no_change": 10, "max_iter": 500}
    return MLPClassifier(**{**defaults, **params})


def _neural_net(params: Mapping, device: str) -> BaseEstimator:
    from obesity.models.neural_net import TorchMLPClassifier  # PyTorch só é exigido por este modelo (extra "nn")

    params = dict(params)
    if "hidden_layer_sizes" in params:
        params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
    return TorchMLPClassifier(device=device, **params)


# ResNet tabular: arquitetura e orçamento fixos; a grade varia otimizador, inicialização, warmup e scheduler.
# Piloto (1 fold, orçamento de 40 épocas): a melhor época saiu entre a 3ª e a 15ª, então 20 épocas bastam e deixam o
# cosseno esfriar a taxa enquanto a rede ainda está no ponto bom. Sem parada antecipada (o cosseno precisa do orçamento
# inteiro); o checkpoint da menor perda de validação interna é restaurado no fim.
RESNET_FIXED = {
    "architecture": "resnet", "width": 128, "n_blocks": 2, "activation": "gelu", "dropout": 0.3,
    "weight_decay": 1e-4, "batch_size": 256, "max_epochs": 20, "patience": None,
}


def _resnet(params: Mapping, device: str) -> BaseEstimator:
    from obesity.models.neural_net import TorchMLPClassifier

    return TorchMLPClassifier(device=device, **{**RESNET_FIXED, **params})


_FACTORIES = {
    "dummy": _dummy, "knn": _knn, "random_forest": _random_forest, "svm": _svm, "mlp": _mlp, "neural_net": _neural_net,
    "resnet": _resnet,
}
_TORCH_MODELS = ("neural_net", "resnet")
_CUML_MODELS = ("random_forest", "svm")
assert tuple(_FACTORIES) == MODELS and set(MODEL_LABELS) == set(MODELS)


def resolve_model_device(model: str, device: str = "auto") -> str:
    """Dispositivo efetivo de um modelo: 'auto' segue `DEFAULT_DEVICE`; modelos sem versão GPU sempre usam a CPU."""
    if model not in _FACTORIES:
        raise ValueError(f"modelo deve ser um de {MODELS}, recebi {model!r}")
    wanted = DEFAULT_DEVICE[model] if device == "auto" else device
    if model in _TORCH_MODELS:  # GPU pelo PyTorch, não pelo cuML
        if wanted == "cpu":
            return "cpu"
        if wanted == "gpu" and not torch_cuda_available():
            raise RuntimeError("GPU pedida, mas o PyTorch não enxerga CUDA")
        return "gpu" if torch_cuda_available() else "cpu"
    if model not in _CUML_MODELS:
        return "cpu"
    return resolve_device(wanted)


def _to_float32(X):
    return np.asarray(X, dtype=np.float32)


def make_estimator(model: str, params: Mapping, device: str = "cpu") -> BaseEstimator:
    """Só o classificador. `device` já resolvido ('cpu' ou 'gpu').

    Na GPU, o classificador recebe float32: placas de consumo (RTX) são muito lentas em float64. Medido no SVM
    linear, 1 fold: 48,6 s em float64 contra 6,7 s em float32, com acurácia 0,5164 contra 0,5156.
    """
    if model not in _FACTORIES:
        raise ValueError(f"modelo deve ser um de {MODELS}, recebi {model!r}")
    estimator = _FACTORIES[model](params, device)
    if device == "gpu" and model in _CUML_MODELS:
        return Pipeline([("float32", FunctionTransformer(_to_float32)), ("estimator", estimator)])
    return estimator


def make_pipeline(model: str, params: Mapping, columns: Iterable[str], device: str = "cpu") -> Pipeline:
    """Pré-processamento normalizado (imputação, one-hot, StandardScaler) + classificador."""
    return Pipeline(
        [("preprocess", build_normalized_preprocessor(columns)), ("model", make_estimator(model, params, device))]
    )
