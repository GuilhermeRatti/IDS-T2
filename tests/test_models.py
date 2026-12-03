"""Pré-processamento, random forest e validação cruzada. Tudo offline, com dados sintéticos."""

import numpy as np
import pandas as pd
import pytest

from obesity.data import spec
from obesity.evaluation import cv
from obesity.models import preprocessing, random_forest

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


def test_encode_target_uses_category_order():
    y = pd.Series(pd.Categorical(["b", "a", "c"], categories=["a", "b", "c"], ordered=True))
    assert cv.encode_target(y).tolist() == [1, 0, 2]


def test_encode_target_rejects_unordered():
    with pytest.raises(TypeError):
        cv.encode_target(pd.Series(["a", "b"]))


def test_random_forest_cpu_learns_the_signal(frame, target):
    model = random_forest.make_random_forest(COLUMNS, device="cpu", n_estimators=50)
    folds = cv.cross_validate_model(model, frame, target, n_splits=3)
    assert len(folds) == 3
    assert set(cv.SCORERS) <= set(folds.columns)
    assert folds["accuracy"].mean() > 0.8  # idade determina a classe; o baseline daria ~0,4


def test_cross_validation_is_reproducible(frame, target):
    model = random_forest.make_random_forest(COLUMNS, device="cpu", n_estimators=20)
    first = cv.cross_validate_model(model, frame, target, n_splits=3, random_state=1)
    again = cv.cross_validate_model(model, frame, target, n_splits=3, random_state=1)
    pd.testing.assert_frame_equal(first.drop(columns="fit_seconds"), again.drop(columns="fit_seconds"))


def test_dummy_is_the_floor(frame, target):
    folds = cv.cross_validate_model(random_forest.make_dummy(), frame, target, n_splits=3)
    assert folds["balanced_accuracy"].mean() == pytest.approx(1 / 3)
    assert folds["mcc"].abs().max() < 1e-9


def test_summarize_has_mean_and_std(frame, target):
    folds = cv.cross_validate_model(random_forest.make_dummy(), frame, target, n_splits=3)
    summary = cv.summarize(folds)
    assert {"accuracy_mean", "accuracy_std", "qwk_mean", "qwk_std"} <= set(summary.index)


def test_resolve_device_validates(monkeypatch):
    with pytest.raises(ValueError):
        random_forest.resolve_device("tpu")
    monkeypatch.setattr(random_forest, "gpu_available", lambda: False)
    assert random_forest.resolve_device("auto") == "cpu"
    with pytest.raises(RuntimeError):  # pedir GPU sem ter não pode cair em silêncio para a CPU
        random_forest.resolve_device("gpu")


@pytest.mark.skipif(not random_forest.gpu_available(), reason="sem GPU/cuML")
def test_random_forest_gpu_learns_the_signal(frame, target):
    model = random_forest.make_random_forest(COLUMNS, device="gpu", n_estimators=50)
    folds = cv.cross_validate_model(model, frame, target, n_splits=3)
    assert folds["accuracy"].mean() > 0.8
