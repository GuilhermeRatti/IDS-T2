from obesity.data import spec
from obesity.data.build import final_columns
from obesity.data.dataset import _FORBIDDEN_IN_X


def test_variable_names_are_unique():
    names = [v.name for v in (*spec.VARIABLES, *spec.DERIVED)]
    assert len(names) == len(set(names))


def test_groups_and_modules_are_documented():
    assert all(v.group in spec.GROUP_LABELS for v in (*spec.VARIABLES, *spec.DERIVED))
    assert set(spec.module_names()) == set(spec.MODULE_LABELS)


def test_demo_is_first_module_and_every_module_has_seqn():
    assert spec.module_names()[0] == "DEMO"  # DEMO é a base do merge
    assert all(spec.columns_for(m)[0] == "SEQN" for m in spec.module_names())


def test_no_leakage_columns_are_features():
    assert not _FORBIDDEN_IN_X & set(spec.feature_names())


def test_ceiling_and_target_source_roles():
    assert spec.names_with_role(spec.ROLE_CEILING) == ["BMXWT", "BMXHT"]
    assert spec.names_with_role(spec.ROLE_TARGET_SOURCE) == ["BMXBMI"]


def test_final_columns_are_unique():
    cols = final_columns()
    assert len(cols) == len(set(cols))


def test_feature_sets_are_subsets_and_declared_groups_exist():
    assert spec.feature_set_names("full") == spec.feature_names()
    for fs in spec.FEATURE_SETS.values():
        assert set(spec.feature_set_names(fs.name)) <= set(spec.feature_names())
        assert all(g in spec.GROUP_LABELS for g in fs.groups or ())
        assert all(spec.get_variable(n) is not None for n in fs.exclude)


def test_controllable_set_keeps_only_habits():
    cols = spec.feature_set_names("controllable")
    groups = {spec.get_variable(n).group for n in cols}
    assert groups == {"habitos_alimentares", "nutrientes_dia1", "atividade_fisica", "sono", "substancias"}
    # nada que a pessoa não escolhe: sexo, idade, raça, renda, histórico familiar, diagnósticos, depressão
    for name in ("RIAGENDR", "RIDAGEYR", "RIDRETH1", "INDFMPIR", "MCQ300C", "DIQ010", "PHQ9_SCORE", "DR1DRSTZ", "HIQ011"):
        assert name not in cols
    assert {"DR1TKCAL", "MIN_LEISURE_WK", "SLEEP_HRS", "SMQ040", "DBD900"} <= set(cols)
