"""Divisão treino/teste + folds: tamanhos, disjunção, ausência de seed e proteção contra re-sorteio."""

import numpy as np
import pandas as pd
import pytest

from obesity.evaluation import split as splitting


@pytest.fixture
def seqn() -> pd.Series:
    return pd.Series(np.arange(1000, 2000))  # 1.000 pessoas


def test_sizes_and_partitions(seqn):
    s = splitting.make_split(seqn)
    assert len(s) == 1000 and s["SEQN"].is_unique
    assert (s["partition"] == "test").sum() == 300
    train = s[s["partition"] == "train"]
    assert train["fold"].notna().all() and s.loc[s["partition"] == "test", "fold"].isna().all()
    sizes = train["fold"].value_counts()
    assert sorted(sizes.index) == [1, 2, 3, 4, 5] and sizes.max() - sizes.min() <= 1


def test_folds_cover_train_and_never_touch_test(seqn):
    aligned = splitting.align(splitting.make_split(seqn), seqn)
    train_pos, test_pos = splitting.train_test_indices(aligned)
    seen_val = []
    for k, tr, va in splitting.fold_indices(aligned):
        assert not set(tr) & set(va)
        assert not (set(tr) | set(va)) & set(test_pos)
        assert len(tr) + len(va) == len(train_pos)
        seen_val.extend(va)
    assert sorted(seen_val) == sorted(train_pos)  # cada pessoa do treino é validada exatamente uma vez


def test_no_seed_two_draws_differ(seqn):
    a, b = splitting.make_split(seqn), splitting.make_split(seqn)
    assert splitting.split_hash(a) != splitting.split_hash(b)


def test_align_follows_dataset_order_and_detects_mismatch(seqn):
    s = splitting.make_split(seqn)
    shuffled = seqn.sample(frac=1).reset_index(drop=True)
    assert splitting.align(s, shuffled)["SEQN"].tolist() == shuffled.tolist()
    with pytest.raises(ValueError, match="não corresponde"):
        splitting.align(s, seqn.iloc[:-1])


def test_hash_ignores_row_order(seqn):
    s = splitting.make_split(seqn)
    assert splitting.split_hash(s) == splitting.split_hash(s.sample(frac=1))


def test_save_refuses_to_overwrite_and_roundtrips(seqn, tmp_path):
    s = splitting.make_split(seqn)
    path, info = tmp_path / "split.csv", tmp_path / "info.json"
    splitting.save_split(s, splitting.split_info(s), path, info)
    loaded = splitting.load_split(path)
    assert splitting.split_hash(loaded) == splitting.split_hash(s)
    with pytest.raises(FileExistsError):
        splitting.save_split(splitting.make_split(seqn), {}, path, info)
    assert splitting.split_hash(splitting.load_split(path)) == splitting.split_hash(s)  # intacto
