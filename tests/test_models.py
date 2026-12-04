"""Pré-processamento, estimadores e grade de configurações. Tudo offline, com dados sintéticos."""

import numpy as np
import pandas as pd
import pytest

from obesity.data import spec
from obesity.models import MODELS, device, estimators, grids, preprocessing

COLUMNS = ["RIDAGEYR", "INDFMPIR", "RIAGENDR", "DMDEDUC2", "RIDRETH1", "SMQ040"]


@pytest.fixture
def frame() -> pd.DataFrame:
    """Uma coluna de cada tipo da spec; RIDAGEYR carrega o sinal do alvo; INDFMPIR e SMQ040 têm ausentes."""
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame(
        {
            "RIDAGEYR": rng.uniform(20, 80, n),
            "INDFMPIR": rng.uniform(0, 5, n),
            "RIAGENDR": rng.integers(1, 3, n).astype(float),
            "DMDEDUC2": rng.integers(1, 6, n).astype(float),
            "RIDRETH1": rng.integers(1, 6, n).astype(float),
            "SMQ040": rng.choice([1.0, 2.0, 3.0, np.nan], n),
        }
    )
    df.loc[::7, "INDFMPIR"] = np.nan
    return df


@pytest.fixture
def target(frame) -> pd.Series:
    codes = pd.cut(frame["RIDAGEYR"], [0, 40, 60, 100], labels=False).to_numpy()
    return pd.Series(pd.Categorical.from_codes(codes, ["a", "b", "c"], ordered=True))


def test_columns_by_kind_follows_the_spec():
    groups = preprocessing.columns_by_kind(COLUMNS)
    assert groups[spec.KIND_NUMERIC] == ["RIDAGEYR", "INDFMPIR"]
    assert groups[spec.KIND_BINARY] == ["RIAGENDR"]
    assert groups[spec.KIND_ORDINAL] == ["DMDEDUC2"]
    assert groups[spec.KIND_CATEGORICAL] == ["RIDRETH1", "SMQ040"]


def test_unknown_column_is_rejected():
    with pytest.raises(KeyError, match="NAO_EXISTE"):
        preprocessing.columns_by_kind(["NAO_EXISTE"])


def test_preprocessor_output_is_dense_without_nan(frame):
    out = preprocessing.build_preprocessor(COLUMNS).fit_transform(frame)
    assert isinstance(out, np.ndarray)
    assert not np.isnan(out).any()


def test_preprocessor_keeps_missingness_as_signal(frame):
    out = preprocessing.build_preprocessor(COLUMNS).fit(frame)
    names = out.get_feature_names_out()
    assert any(n.startswith("missingindicator_INDFMPIR") for n in names)
    assert any(n.startswith("SMQ040_") and n.endswith("-1.0") for n in names)  # NaN = categoria própria


def test_preprocessor_learns_statistics_only_from_the_fit_data():
    train = pd.DataFrame({"RIDAGEYR": [10.0, 20.0, 30.0]})
    test = pd.DataFrame({"RIDAGEYR": [np.nan, 1000.0]})
    out = preprocessing.build_preprocessor(["RIDAGEYR"]).fit(train).transform(test)
    assert out[0, 0] == 20.0  # mediana do treino; a do teste (1000) não vaza


def test_normalized_preprocessor_scales_with_training_statistics_only():
    train = pd.DataFrame({"RIDAGEYR": [10.0, 20.0, 30.0]})
    test = pd.DataFrame({"RIDAGEYR": [20.0, 1000.0]})
    prep = preprocessing.build_normalized_preprocessor(["RIDAGEYR"]).fit(train)
    out = prep.transform(test)
    assert out[0, 0] == pytest.approx(0.0)  # 20 = média do treino
    assert out[1, 0] > 50  # fora da faixa do treino: esperado, o scaler não é reajustado
    np.testing.assert_allclose(prep.named_steps["scale"].mean_, [20.0])


@pytest.mark.parametrize("model", MODELS)
def test_every_model_has_no_seed(model):
    params = grids.GRIDS[model][0]
    est = estimators.make_estimator(model, params, "cpu")
    assert getattr(est, "random_state", None) is None


@pytest.mark.parametrize("model", MODELS)
def test_every_grid_config_builds_and_predicts(model, frame, target):
    y = target.cat.codes.to_numpy()
    for params in grids.GRIDS[model]:
        if model == "random_forest":
            params = {**params, "n_estimators": 10}
        pred = estimators.make_pipeline(model, params, COLUMNS, "cpu").fit(frame, y).predict(frame)
        assert set(np.unique(pred)) <= {0, 1, 2}, params


@pytest.mark.parametrize(
    "model, params",
    [("knn", {"n_neighbors": 5}), ("random_forest", {"n_estimators": 30}), ("svm", {"kernel": "rbf", "C": 10}),
     ("mlp", {"hidden_layer_sizes": [32], "early_stopping": False, "max_iter": 1000})],
)
def test_models_learn_the_signal(model, params, frame, target):
    y = target.cat.codes.to_numpy()
    pipe = estimators.make_pipeline(model, params, COLUMNS, "cpu").fit(frame, y)
    assert (pipe.predict(frame) == y).mean() > 0.65  # idade determina a classe; o chute daria ~0,33


def test_config_ids_are_unique_and_labels_short():
    for model, configs in grids.GRIDS.items():
        ids = [grids.config_id(p) for p in configs]
        assert len(ids) == len(set(ids)), model
        assert all("/" not in i and " " not in i for i in ids)
    assert grids.config_id({"n_neighbors": 15, "weights": "distance"}) == "n_neighbors=15__weights=distance"
    assert grids.config_label({"hidden_layer_sizes": [128, 64], "alpha": 0.01}) == "128-64\nα=0.01"


def test_mlp_accepts_json_lists():
    est = estimators.make_estimator("mlp", {"hidden_layer_sizes": [8, 4]})
    assert est.hidden_layer_sizes == (8, 4)


def test_resolve_device_validates(monkeypatch):
    with pytest.raises(ValueError):
        device.resolve_device("tpu")
    monkeypatch.setattr(device, "gpu_available", lambda: False)
    assert device.resolve_device("auto") == "cpu"
    with pytest.raises(RuntimeError):  # pedir GPU sem ter não pode cair em silêncio para a CPU
        device.resolve_device("gpu")


def test_models_without_gpu_version_always_use_cpu():
    assert estimators.resolve_model_device("knn", "auto") == "cpu"
    assert estimators.resolve_model_device("mlp", "auto") == "cpu"


@pytest.mark.skipif(not device.gpu_available(), reason="sem GPU/cuML")
def test_svm_gpu_learns_the_signal(frame, target):
    y = target.cat.codes.to_numpy()
    pipe = estimators.make_pipeline("svm", {"kernel": "rbf", "C": 1.0}, COLUMNS, "gpu").fit(frame, y)
    assert (np.asarray(pipe.predict(frame)) == y).mean() > 0.8


torch = pytest.importorskip("torch")


def test_neural_net_learns_and_restores_best_epoch(frame, target):
    y = target.cat.codes.to_numpy()
    pipe = estimators.make_pipeline(
        "neural_net", {"hidden_layer_sizes": [32], "dropout": 0.1, "max_epochs": 60, "patience": 60}, COLUMNS, "cpu"
    ).fit(frame, y)
    net = pipe.named_steps["model"]
    assert (pipe.predict(frame) == y).mean() > 0.65
    assert 1 <= net.best_epoch_ <= net.n_epochs_ == 60
    assert net.predict_proba(pipe.named_steps["preprocess"].transform(frame)).sum(axis=1) == pytest.approx(1.0)


def test_neural_net_is_picklable_and_predicts_on_cpu(frame, target, tmp_path):
    import joblib

    y = target.cat.codes.to_numpy()
    dev = "gpu" if device.torch_cuda_available() else "cpu"
    pipe = estimators.make_pipeline("neural_net", {"hidden_layer_sizes": [16], "max_epochs": 5}, COLUMNS, dev).fit(frame, y)
    joblib.dump(pipe, tmp_path / "p.joblib")
    again = joblib.load(tmp_path / "p.joblib")
    assert (again.predict(frame) == pipe.predict(frame)).all()


def test_lr_factor_warmup_then_cosine_and_plateau():
    from obesity.models.neural_net import TorchMLPClassifier

    net = TorchMLPClassifier(warmup_epochs=2, scheduler="cosine", max_epochs=10)
    spe = 5  # passos por época
    assert net._lr_factor(0, spe, 1.0) == pytest.approx(1 / 10)  # warmup linear: 10 passos
    assert net._lr_factor(9, spe, 1.0) == pytest.approx(1.0)
    assert net._lr_factor(10, spe, 1.0) == pytest.approx(1.0)  # início do cosseno
    assert net._lr_factor(10 + 20, spe, 1.0) == pytest.approx(0.5)  # meio dos 40 passos restantes
    assert net._lr_factor(49, spe, 1.0) < 0.01
    plateau = TorchMLPClassifier(scheduler="plateau")
    assert plateau._lr_factor(3, spe, 0.25) == 0.25
    assert TorchMLPClassifier()._lr_factor(7, spe, 0.25) == 1.0  # "none" ignora o platô


@pytest.mark.parametrize("optimizer", ["adamw", "radam", "sgd"])
@pytest.mark.parametrize("init", ["default", "kaiming", "xavier"])
def test_resnet_variants_train(optimizer, init, frame, target):
    y = target.cat.codes.to_numpy()
    # lote 32: ~9 passos por época (o RAdam é conservador nos primeiros passos; com 2 passos/época não aprende)
    params = {"optimizer": optimizer, "init": init, "warmup_epochs": 1, "scheduler": "cosine", "max_epochs": 30, "batch_size": 32}
    pipe = estimators.make_pipeline("resnet", params, COLUMNS, "cpu").fit(frame, y)
    net = pipe.named_steps["model"]
    assert net.architecture == "resnet" and net.n_epochs_ == 30  # sem parada antecipada: orçamento inteiro
    assert (pipe.predict(frame) == y).mean() > 0.6


def test_resnet_plateau_halves_lr(frame, target):
    from obesity.models.neural_net import TorchMLPClassifier

    y = target.cat.codes.to_numpy()
    X = preprocessing.build_normalized_preprocessor(COLUMNS).fit_transform(frame)
    net = TorchMLPClassifier(architecture="resnet", scheduler="plateau", plateau_patience=1, max_epochs=40, patience=None,
                             learning_rate=0.05, optimizer="sgd").fit(X, y)
    assert min(net.lr_curve_) < 0.05  # a perda estabiliza e a taxa cai pela metade ao menos uma vez
