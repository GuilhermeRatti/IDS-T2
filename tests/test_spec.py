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
