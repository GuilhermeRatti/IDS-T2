"""Redes neurais em PyTorch com interface do scikit-learn (fit/predict/predict_proba).

Duas arquiteturas, mesmo treinador:
  - "mlp"     rede densa: [Linear -> BatchNorm -> ReLU -> Dropout] × camadas -> Linear (modelo "neural_net")
  - "resnet"  ResNet tabular (Gorishniy et al., 2021, "Revisiting Deep Learning Models for Tabular Data"):
              Linear(entrada -> d) -> n blocos residuais [Norm -> Linear(d -> 2d) -> ativação -> Dropout -> Linear(2d -> d)
              -> Dropout] + atalho -> Norm -> ativação -> Linear(d -> classes)          (modelo "resnet")

Treino (o que a grade do modelo "resnet" varia):
  - otimizador: AdamW, RAdam (decaimento desacoplado) ou SGD com momento de Nesterov;
  - inicialização dos pesos das camadas lineares: padrão do PyTorch (Kaiming uniforme com a=√5), Kaiming/He normal
    ou Xavier/Glorot uniforme (vieses zerados nas duas últimas);
  - warmup: taxa de aprendizado subindo linearmente nos primeiros `warmup_epochs` (por passo);
  - scheduler: constante, cosseno até 0 ao fim do orçamento de épocas (por passo) ou redução por platô
    (×0,5 após `plateau_patience` épocas sem melhora da perda de validação interna).
A taxa de aprendizado é calculada à mão a cada passo (warmup × scheduler), sem empilhar schedulers do PyTorch.

Checkpoint: guarda os pesos da época com a menor perda numa fatia interna (10% do TREINO do fold, nunca a
validação do fold) e os restaura no fim. `patience=None` treina o orçamento inteiro (necessário com cosseno, que
só termina de esfriar a taxa no fim); um inteiro para cedo.

Sem seed (regra da equipe): esta versão do PyTorch já começa cada processo com uma seed sorteada.
Depois do treino a rede vai para a CPU: o arquivo salvo não depende de GPU.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from torch import nn

ARCHITECTURES = ("mlp", "resnet")
OPTIMIZERS = ("adamw", "radam", "sgd")
INITS = ("default", "kaiming", "xavier")
SCHEDULERS = ("none", "cosine", "plateau")
ACTIVATIONS = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}
# Taxa inicial padrão por otimizador (SGD precisa de uma bem maior que os adaptativos)
DEFAULT_LR = {"adamw": 1e-3, "radam": 1e-3, "sgd": 5e-2}


class _ResidualBlock(nn.Module):
    def __init__(self, width: int, hidden: int, activation: type[nn.Module], dropout: float):
        super().__init__()
        self.body = nn.Sequential(
            nn.BatchNorm1d(width),
            nn.Linear(width, hidden),
            activation(),
            nn.Dropout(dropout),
            nn.Linear(hidden, width),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.body(x)


class TorchMLPClassifier(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        architecture: str = "mlp",
        hidden_layer_sizes=(256, 128),  # "mlp"
        width: int = 128,  # "resnet": largura do caminho residual
        n_blocks: int = 2,  # "resnet"
        activation: str = "relu",
        dropout: float = 0.2,
        batch_norm: bool = True,  # "mlp" ("resnet" sempre usa batch norm dentro dos blocos)
        optimizer: str = "adamw",
        learning_rate: float | None = None,  # None: DEFAULT_LR do otimizador
        weight_decay: float = 1e-4,
        init: str = "default",
        warmup_epochs: int = 0,
        scheduler: str = "none",
        plateau_patience: int = 4,
        batch_size: int = 256,
        max_epochs: int = 200,
        patience: int | None = 15,
        validation_fraction: float = 0.1,
        device: str = "cpu",
    ):
        self.architecture = architecture
        self.hidden_layer_sizes = hidden_layer_sizes
        self.width = width
        self.n_blocks = n_blocks
        self.activation = activation
        self.dropout = dropout
        self.batch_norm = batch_norm
        self.optimizer = optimizer
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.init = init
        self.warmup_epochs = warmup_epochs
        self.scheduler = scheduler
        self.plateau_patience = plateau_patience
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.device = device

    # ----------------------------------------------------------------------------------------- rede

    def _build(self, n_inputs: int, n_classes: int) -> nn.Module:
        act = ACTIVATIONS[self.activation]
        if self.architecture == "resnet":
            net = nn.Sequential(
                nn.Linear(n_inputs, self.width),
                *[_ResidualBlock(self.width, 2 * self.width, act, self.dropout) for _ in range(self.n_blocks)],
                nn.BatchNorm1d(self.width),
                act(),
                nn.Linear(self.width, n_classes),
            )
        elif self.architecture == "mlp":
            layers: list[nn.Module] = []
            previous = n_inputs
            for width in self.hidden_layer_sizes:
                layers.append(nn.Linear(previous, width))
                if self.batch_norm:
                    layers.append(nn.BatchNorm1d(width))
                layers.append(act())
                if self.dropout > 0:
                    layers.append(nn.Dropout(self.dropout))
                previous = width
            layers.append(nn.Linear(previous, n_classes))
            net = nn.Sequential(*layers)
        else:
            raise ValueError(f"architecture deve ser uma de {ARCHITECTURES}")
        self._initialize(net)
        return net

    def _initialize(self, net: nn.Module) -> None:
        if self.init == "default":
            return
        if self.init not in INITS:
            raise ValueError(f"init deve ser um de {INITS}")
        for module in net.modules():
            if isinstance(module, nn.Linear):
                if self.init == "kaiming":
                    nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                else:
                    nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def _make_optimizer(self, params) -> torch.optim.Optimizer:
        lr = self.learning_rate or DEFAULT_LR[self.optimizer]
        if self.optimizer == "adamw":
            return torch.optim.AdamW(params, lr=lr, weight_decay=self.weight_decay)
        if self.optimizer == "radam":
            return torch.optim.RAdam(params, lr=lr, weight_decay=self.weight_decay, decoupled_weight_decay=True)
        if self.optimizer == "sgd":
            return torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True, weight_decay=self.weight_decay)
        raise ValueError(f"optimizer deve ser um de {OPTIMIZERS}")

    def _lr_factor(self, step: int, steps_per_epoch: int, plateau_scale: float) -> float:
        """Multiplicador da taxa no passo `step` (0-based): warmup linear × scheduler."""
        warmup = self.warmup_epochs * steps_per_epoch
        if step < warmup:
            return (step + 1) / warmup
        if self.scheduler == "cosine":
            total = self.max_epochs * steps_per_epoch - warmup
            return 0.5 * (1 + math.cos(math.pi * min(step - warmup, total) / max(total, 1)))
        if self.scheduler == "plateau":
            return plateau_scale
        if self.scheduler == "none":
            return 1.0
        raise ValueError(f"scheduler deve ser um de {SCHEDULERS}")

    def _torch_device(self) -> torch.device:
        if self.device == "gpu":
            if not torch.cuda.is_available():
                raise RuntimeError("GPU pedida, mas o PyTorch não enxerga CUDA (confira a instalação do torch)")
            return torch.device("cuda")
        return torch.device("cpu")

    # ----------------------------------------------------------------------------------------- treino

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        y_idx = np.searchsorted(self.classes_, y)
        self.n_features_in_ = X.shape[1]

        train, val = train_test_split(
            np.arange(len(y)), test_size=self.validation_fraction, stratify=y_idx, random_state=None
        )
        dev = self._torch_device()
        X_t = torch.from_numpy(X).to(dev)
        y_t = torch.from_numpy(y_idx.astype(np.int64)).to(dev)
        train_t = torch.from_numpy(train).to(dev)
        val_t = torch.from_numpy(val).to(dev)

        net = self._build(X.shape[1], len(self.classes_)).to(dev)
        optimizer = self._make_optimizer(net.parameters())
        base_lr = optimizer.param_groups[0]["lr"]
        loss_fn = nn.CrossEntropyLoss()
        steps_per_epoch = math.ceil(len(train) / self.batch_size)

        best_loss, best_state, best_epoch, waited = math.inf, None, 0, 0
        plateau_scale, plateau_best, plateau_wait = 1.0, math.inf, 0
        self.loss_curve_, self.val_loss_curve_, self.lr_curve_ = [], [], []
        step = 0
        for epoch in range(1, self.max_epochs + 1):
            net.train()
            order = train_t[torch.randperm(len(train_t), device=dev)]
            total = 0.0
            for start in range(0, len(order), self.batch_size):
                batch = order[start : start + self.batch_size]
                lr = base_lr * self._lr_factor(step, steps_per_epoch, plateau_scale)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                step += 1
                if len(batch) < 2:  # batch norm não treina com 1 exemplo
                    continue
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(net(X_t[batch]), y_t[batch])
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * len(batch)
            self.loss_curve_.append(total / len(order))
            self.lr_curve_.append(lr)

            net.eval()
            with torch.no_grad():
                val_loss = float(loss_fn(net(X_t[val_t]), y_t[val_t]))
            self.val_loss_curve_.append(val_loss)

            if not math.isfinite(val_loss):
                break  # divergiu: fica com o melhor checkpoint até aqui
            if val_loss < best_loss - 1e-4:
                best_loss, best_epoch, waited = val_loss, epoch, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                waited += 1
            if self.scheduler == "plateau" and epoch > self.warmup_epochs:
                if val_loss < plateau_best - 1e-4:
                    plateau_best, plateau_wait = val_loss, 0
                else:
                    plateau_wait += 1
                    if plateau_wait >= self.plateau_patience:
                        plateau_scale, plateau_wait = plateau_scale * 0.5, 0
            if self.patience is not None and waited >= self.patience:
                break

        if best_state is not None:
            net.load_state_dict(best_state)
        self.model_ = net.cpu().eval()
        self.n_epochs_ = epoch
        self.best_epoch_ = best_epoch
        self.best_val_loss_ = best_loss
        return self

    def predict_proba(self, X) -> np.ndarray:
        X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        with torch.no_grad():
            return torch.softmax(self.model_(X), dim=1).numpy()

    def predict(self, X) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
