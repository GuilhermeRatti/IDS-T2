"""Executor dos experimentos em dados sintéticos: artefatos, ausência de vazamento, idempotência e análise."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from obesity.evaluation import analysis, experiments, stats
from obesity.evaluation import split as splitting
from obesity.evaluation.metrics import METRICS

COLUMNS = ["RIDAGEYR", "INDFMPIR", "RIAGENDR", "DMDEDUC2"]


@pytest.fixture
def data() -> experiments.ExperimentData:
    rng = np.random.default_rng()
    n = 400
    X = pd.DataFrame(
        {
            "RIDAGEYR": rng.uniform(20, 80, n),
            "INDFMPIR": rng.uniform(0, 5, n),
            "RIAGENDR": rng.integers(1, 3, n).astype(float),
            "DMDEDUC2": rng.integers(1, 6, n).astype(float),
        }
    )
    X.loc[::9, "INDFMPIR"] = np.nan
    y = pd.cut(X["RIDAGEYR"], [0, 40, 60, 100], labels=False).to_numpy().astype(np.int64)
    seqn = np.arange(50_000, 50_000 + n)
    raw = splitting.make_split(pd.Series(seqn))
    return experiments.ExperimentData(
        X=X, y=y, classes=["a", "b", "c"], seqn=seqn, split=splitting.align(raw, pd.Series(seqn)),
        split_hash=splitting.split_hash(raw),
    )


def _run(data, root, model="knn", params=None, **kw):
    return experiments.run_cv_config(data, model, params or {"n_neighbors": 5}, root=root, **kw)


def test_cv_saves_every_artifact(data, tmp_path):
    folds = _run(data, tmp_path)
    assert len(folds) == 5 and set(METRICS) <= set(folds.columns)
    directory = tmp_path / "knn" / "n_neighbors=5"
    config = json.loads((directory / "config.json").read_text())
    assert config["split_hash"] == data.split_hash and config["seed"] is None
    for k in range(1, 6):
        fold_dir = directory / f"fold_{k}"
        assert {p.name for p in fold_dir.iterdir()} == {"preprocessor.joblib", "model.joblib", "predictions.parquet", "metrics.json"}
    assert folds["f1_macro"].mean() > 0.7  # idade determina a classe


def test_scaler_is_fitted_on_fold_train_only(data, tmp_path):
    _run(data, tmp_path)
    directory = tmp_path / "knn" / "n_neighbors=5"
    for k, train, val in splitting.fold_indices(data.split):
        prep = joblib.load(directory / f"fold_{k}" / "preprocessor.joblib")
        expected = data.X.iloc[train]["RIDAGEYR"].mean()
        assert prep.named_steps["scale"].mean_[0] == pytest.approx(expected)  # média só do treino do fold
        preds = pd.read_parquet(directory / f"fold_{k}" / "predictions.parquet")
        assert sorted(preds["SEQN"]) == sorted(data.seqn[val])  # predições = exatamente a validação do fold


def test_cv_is_idempotent_and_detects_other_split(data, tmp_path):
    _run(data, tmp_path)
    assert _run(data, tmp_path) is None  # já completo: não refaz
    other = experiments.ExperimentData(**{**data.__dict__, "split_hash": "outra"})
    with pytest.raises(RuntimeError, match="outra divisão"):
        _run(other, tmp_path)


def test_cv_refuses_other_feature_set_in_same_folder(data, tmp_path):
    _run(data, tmp_path)
    config = json.loads((tmp_path / "knn" / "n_neighbors=5" / "config.json").read_text())
    assert config["feature_set"] == data.feature_set and config["features"] == list(data.X.columns)
    other = experiments.ExperimentData(**{**data.__dict__, "feature_set": "controllable"})
    with pytest.raises(RuntimeError, match="conjunto de variáveis"):
        _run(other, tmp_path)


def test_incomplete_config_is_redone(data, tmp_path):
    _run(data, tmp_path)
    (tmp_path / "knn" / "n_neighbors=5" / "fold_3" / "metrics.json").unlink()
    assert experiments.collect_cv_results(tmp_path).empty  # incompleta não entra na análise
    assert _run(data, tmp_path) is not None


def test_best_config_final_and_analysis(data, tmp_path):
    cv_root, test_root = tmp_path / "cv", tmp_path / "test"
    for k in (1, 5, 15):
        _run(data, cv_root, params={"n_neighbors": k})
    _run(data, cv_root, model="dummy", params={"strategy": "uniform"})
    per_fold = experiments.collect_cv_results(cv_root, split_hash=data.split_hash)
    assert len(per_fold) == 4 * 5

    best = experiments.best_configs(per_fold)
    assert set(best["model"]) == {"knn", "dummy"}
    for row in best.itertuples():
        record = experiments.run_final(data, row.model, json.loads(row.params), root=test_root)
        assert record["n_eval"] == (data.split["partition"] == "test").sum()
    test_results = experiments.collect_test_results(test_root)
    assert len(test_results) == 2

    tables = {**analysis.cv_tables(per_fold), **analysis.test_tables(test_results)}
    assert len(tables["cv_configs_wilcoxon_vs_best"]) == 2  # melhor k contra os outros dois
    assert len(tables["cv_models_wilcoxon"]) == 1
    assert set(tables) >= {"test_results", "test_mcnemar", "test_confusion"} and not any("bootstrap" in t for t in tables)

    from obesity.viz.experiment_figures import save_experiment_figures

    paths = save_experiment_figures(per_fold, tables["cv_best_configs"], directory=tmp_path / "fig")
    assert {p.name for p in paths} == {"cv_knn.png", "models.png"} and len(paths) == 4  # 2 figuras × 2 temas

    from obesity.viz.experiment_figures import save_test_figures

    paths = save_test_figures(tables, data.classes, directory=tmp_path / "fig")
    assert {p.name for p in paths} == {"test_confusion.png", "test_f1.png"}
    confusion = tables["test_confusion"]
    n_test = (data.split["partition"] == "test").sum()
    assert (confusion.groupby("model")["n"].sum() == n_test).all() and len(confusion) == 2 * 9  # 3×3 por modelo
    mcn = tables["test_mcnemar"]
    assert len(mcn) == 1 and 0 <= mcn.loc[0, "p_value"] <= 1


def test_mcnemar_counts_discordant_pairs():
    y = np.array([0, 1, 2, 0, 1, 2, 0, 1])
    a = pd.DataFrame({"SEQN": range(8), "y_true": y, "y_pred": y})  # acerta tudo
    b = pd.DataFrame({"SEQN": range(8), "y_true": y, "y_pred": np.where(np.arange(8) < 6, (y + 1) % 3, y)})  # erra 6
    res = stats.mcnemar_pairs({"a": a, "b": b})
    assert (res.loc[0, "only_a"], res.loc[0, "only_b"]) == (6, 0)
    assert res.loc[0, "p_value"] == pytest.approx(2 * 0.5**6)  # binomial exata bilateral


def test_holm_and_wilcoxon_floor():
    np.testing.assert_allclose(stats.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    folds = pd.DataFrame({"fold": [1, 2, 3, 4, 5] * 2, "g": ["a"] * 5 + ["b"] * 5,
                          "f1_macro": [0.6, 0.61, 0.62, 0.63, 0.64, 0.1, 0.1, 0.1, 0.1, 0.1]})
    res = stats.wilcoxon_pairs(folds, "g", [("a", "b")])
    assert res.loc[0, "p_value"] == pytest.approx(0.0625)  # menor p possível com 5 folds
    assert res.loc[0, "wins_a"] == 5


def test_final_test_is_blocked_until_grid_is_done_and_after_it_ran(data, tmp_path):
    cv_root, test_root = tmp_path / "cv", tmp_path / "test"
    grid = {"knn": [{"n_neighbors": 5}, {"n_neighbors": 15}]}
    _run(data, cv_root, params={"n_neighbors": 5})
    per_fold = experiments.collect_cv_results(cv_root)
    blockers = experiments.final_test_blockers(per_fold, test_root, grid)
    assert len(blockers) == 1 and "knn/n_neighbors=15" in blockers[0]  # grade incompleta

    _run(data, cv_root, params={"n_neighbors": 15})
    per_fold = experiments.collect_cv_results(cv_root)
    assert experiments.final_test_blockers(per_fold, test_root, grid) == []
    test_root.mkdir()
    experiments.write_final_test_lock(experiments.best_configs(per_fold), data.split_hash, test_root)
    blockers = experiments.final_test_blockers(per_fold, test_root, grid)
    assert len(blockers) == 1 and "uma única vez" in blockers[0]  # já usado


def test_shap_explains_final_pipeline_in_original_columns(data, tmp_path):
    pytest.importorskip("shap")
    from obesity.evaluation import explain
    from obesity.viz.experiment_figures import save_shap_figures

    experiments.run_final(data, "knn", {"n_neighbors": 15}, root=tmp_path / "test")
    directory = tmp_path / "test" / "knn" / "n_neighbors=15"
    rows, background = explain.sample_rows(data, "test", 30), explain.sample_rows(data, "train", 20)
    assert set(data.split["partition"].iloc[rows]) == {"test"} and set(data.split["partition"].iloc[background]) == {"train"}

    result = explain.explain_model(data, "knn", directory, rows, background, permutations=1)
    assert result.values.shape == (30, len(COLUMNS), 3) and result.output == explain.OUTPUT_PROBA
    assert explain.additivity_error(result, data, directory, rows) < 1e-6  # base + soma dos SHAP = probabilidade

    table = explain.importance(result)
    assert table.loc[table["rank"] == 1, "feature"].iloc[0] == "RIDAGEYR"  # a idade define a classe
    assert len(explain.to_long(result)) == 30 * len(COLUMNS) * 3
    explain.save_result(result, tmp_path / "shap", {})
    assert {p.name for p in (tmp_path / "shap").iterdir()} == {"knn.parquet", "knn.json"}
    paths = save_shap_figures(table, {c: c for c in COLUMNS}, tmp_path / "fig")
    assert [p.name for p in paths] == ["shap_knn.png"] * 2  # dois temas
