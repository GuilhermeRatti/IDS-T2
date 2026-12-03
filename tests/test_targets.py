import pandas as pd

from obesity.data import targets


def _classes(bmis):
    df = targets.add_targets(pd.DataFrame({"BMXBMI": bmis}))
    return df[targets.TARGET_6].astype(str).tolist(), df[targets.TARGET_3].astype(str).tolist()


def test_who_boundaries_are_lower_inclusive():
    six, three = _classes([18.4, 18.5, 24.9, 25.0, 29.9, 30.0, 34.9, 35.0, 39.9, 40.0, 70.0])
    assert six == ["Insufficient_Weight", "Normal_Weight", "Normal_Weight", "Overweight", "Overweight", "Obesity_I",
                   "Obesity_I", "Obesity_II", "Obesity_II", "Obesity_III", "Obesity_III"]
    assert three == ["Normal_or_Under", "Normal_or_Under", "Normal_or_Under", "Overweight", "Overweight", "Obesity",
                     "Obesity", "Obesity", "Obesity", "Obesity", "Obesity"]


def test_targets_are_ordered_categoricals():
    df = targets.add_targets(pd.DataFrame({"BMXBMI": [20.0, 33.0]}))
    assert df[targets.TARGET_6].cat.ordered and df[targets.TARGET_3].cat.ordered
    assert list(df[targets.TARGET_6].cat.categories) == targets.LABELS_6
