import numpy as np

from obesity.data import clean


def test_missing_codes_become_nan_and_are_counted(blank_frame):
    df = blank_frame(4, DBQ700=[1, 7, 9, 3], DBD895=[2, 5555, 7777, 21], PAD680=[300, 7777, 9999, 0])
    out, replaced = clean.apply_missing_codes(df)
    assert out["DBQ700"].isna().tolist() == [False, True, True, False]
    assert out["DBD895"].isna().tolist() == [False, True, True, False]
    assert replaced["DBQ700"] == 2 and replaced["DBD895"] == 2 and replaced["PAD680"] == 2
    assert df["DBQ700"].tolist() == [1, 7, 9, 3]  # não altera o original


def test_legitimate_values_are_kept(blank_frame):
    # 7 é "Refused" em DBQ700 (escala 1-5), mas é valor legítimo em uma variável contínua como ALQ130
    df = blank_frame(2, DBQ700=[5, 5], ALQ130=[7, 12])
    out, _ = clean.apply_missing_codes(df)
    assert out["ALQ130"].tolist() == [7, 12]


def test_dbq197_uses_codes_7_and_9_not_77_99(blank_frame):
    df = blank_frame(3, DBQ197=[0, 7, 9])
    out, _ = clean.apply_missing_codes(df)
    assert out["DBQ197"].isna().tolist() == [False, True, True]


def test_filter_population_funnel(blank_frame):
    df = blank_frame(
        5,
        RIDAGEYR=[19, 25, 40, 60, 33],
        BMXBMI=[22, np.nan, 30, 27, 31],
        RIDEXPRG=[np.nan, np.nan, 1, 2, np.nan],
    )
    out, funnel = clean.filter_population(df)
    assert out["SEQN"].tolist() == [4, 5]
    assert [s["n"] for s in funnel] == [5, 4, 3, 2]
    assert [s.get("dropped") for s in funnel] == [None, 1, 1, 1]
    keep, _ = clean.filter_population(df, exclude_pregnant=False)
    assert keep["SEQN"].tolist() == [3, 4, 5]
