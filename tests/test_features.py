import numpy as np
import pytest

from obesity.data import features, spec


def test_sleep_prefers_new_variable_and_falls_back(blank_frame):
    df = blank_frame(3, SLD012=[7.5, np.nan, np.nan], SLD010H=[np.nan, 6.0, np.nan])
    out = features.add_features(df)
    assert out["SLEEP_HRS"].tolist()[:2] == [7.5, 6.0]
    assert np.isnan(out["SLEEP_HRS"].iloc[2])


def test_weekly_minutes_no_answer_means_zero_not_nan(blank_frame):
    df = blank_frame(
        3,
        PAQ635=[1, 2, 1], PAQ640=[3, np.nan, np.nan], PAD645=[20, np.nan, 30],  # deslocamento
    )
    out = features.add_features(df)
    assert out["MIN_TRANS_WK"].iloc[0] == 60.0  # 3 dias x 20 min
    assert out["MIN_TRANS_WK"].iloc[1] == 0.0  # respondeu "Não": zero, não NaN
    assert np.isnan(out["MIN_TRANS_WK"].iloc[2])  # "Sim" sem dias informados: desconhecido


def test_work_minutes_sum_vigorous_and_moderate(blank_frame):
    df = blank_frame(1, PAQ605=1, PAQ610=2, PAD615=30, PAQ620=1, PAQ625=5, PAD630=60)
    assert features.add_features(df)["MIN_WORK_WK"].iloc[0] == 2 * 30 + 5 * 60


def test_macro_fractions_and_zero_kcal(blank_frame):
    df = blank_frame(2, DR1TKCAL=[2000.0, 0.0], DR1TCARB=[250.0, 0.0], DR1TPROT=[75.0, 0.0],
                     DR1TTFAT=[77.77, 0.0], DR1TSUGR=[100.0, 0.0], DR1TFIBE=[28.0, 0.0])
    out = features.add_features(df)
    assert out["PCT_CARB"].iloc[0] == pytest.approx(0.5)
    assert out["PCT_PROT"].iloc[0] == pytest.approx(0.15)
    assert out["PCT_FAT"].iloc[0] == pytest.approx(0.35, abs=1e-3)
    assert out["FIBER_DENSITY"].iloc[0] == pytest.approx(14.0)
    assert out[["PCT_CARB", "PCT_PROT", "PCT_FAT", "PCT_SUGR", "FIBER_DENSITY"]].iloc[1].isna().all()  # kcal = 0 -> NaN


def test_phq9_needs_at_least_seven_answers(blank_frame):
    items = {f"DPQ0{i}0": [1, 1] for i in range(1, 10)}
    for i in (1, 2, 3):  # segunda linha: só 6 respondidos
        items[f"DPQ0{i}0"] = [1, np.nan]
    out = features.add_features(blank_frame(2, **items))
    assert out["PHQ9_SCORE"].iloc[0] == 9
    assert np.isnan(out["PHQ9_SCORE"].iloc[1])


def test_intermediates_dropped_and_all_derived_created(blank_frame):
    out = features.add_features(blank_frame(2))
    assert not set(spec.names_with_role(spec.ROLE_INTERMEDIATE)) & set(out.columns)
    assert {v.name for v in spec.DERIVED} <= set(out.columns)
    assert "DPQ050" in out.columns  # feature mantida
