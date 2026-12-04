"""Detecção de GPU (cuML/RAPIDS) e escolha do dispositivo de treino."""

from __future__ import annotations

import importlib.util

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


def torch_cuda_available() -> bool:
    """True se o PyTorch está instalado (`pip install -e ".[nn]"`) e enxerga uma GPU CUDA."""
    if importlib.util.find_spec("torch") is None:
        return False
    import torch

    return torch.cuda.is_available()


def resolve_device(device: str = "auto") -> str:
    """'auto' -> 'gpu' se disponível, senão 'cpu'. 'gpu' explícito sem GPU é erro (não cai em silêncio para a CPU)."""
    if device not in DEVICES:
        raise ValueError(f"device deve ser um de {DEVICES}, recebi {device!r}")
    if device == "auto":
        return "gpu" if gpu_available() else "cpu"
    if device == "gpu" and not gpu_available():
        raise RuntimeError('GPU indisponível: instale com pip install -e ".[gpu]" e confira o driver (nvidia-smi)')
    return device
