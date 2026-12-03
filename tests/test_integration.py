"""Testes que dependem dos dados locais (rode `obesity build` antes). São pulados se não existirem."""

import pytest

from obesity.data import codebook, spec
from obesity.paths import CODEBOOK_PATH, DATASET_PATH

needs_data = pytest.mark.skipif(not DATASET_PATH.exists(), reason="rode `obesity build` primeiro")


@needs_data
def test_dataset_has_no_leakage_and_clean_target():
    from obesity.data.dataset import load_dataset

    ds = load_dataset()
    assert not {"BMXBMI", "BMXWT", "BMXHT", "SEQN", "CYCLE"} & set(ds.X.columns)
    assert list(ds.X_ceiling.columns) == ["BMXWT", "BMXHT"]
    assert len(ds.X) == len(ds.y6) == len(ds.y3) == len(ds.meta)
    assert ds.X.shape[1] == len(spec.feature_names())
    assert (ds.meta["BMXBMI"] > 0).all() and ds.cycles.nunique() == len(spec.CYCLES)


@needs_data
def test_no_sas_zero_artifacts_left():
    from obesity.data.dataset import load_processed

    num = load_processed().select_dtypes("number")
    assert not ((num.abs() > 0) & (num.abs() < 1e-30)).any().any()


@pytest.mark.skipif(not CODEBOOK_PATH.exists(), reason="rode `obesity build` primeiro")
def test_spec_missing_codes_match_official_codebook():
    assert codebook.audit_missing_codes(codebook.load_codebook()) == []
