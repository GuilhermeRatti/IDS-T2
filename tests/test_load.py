import numpy as np
import pandas as pd

from obesity.data.load import normalize_sas_zeros

SAS_ZERO = 5.397605346934028e-79  # o "0" do SAS lido de um .xpt


def test_sas_zero_artifact_becomes_exact_zero():
    df = pd.DataFrame({"SEQN": [1, 2, 3], "X": [SAS_ZERO, 0.25, np.nan], "S": ["a", "b", "c"]})
    out = normalize_sas_zeros(df)
    assert out["X"].iloc[0] == 0.0 and out["X"].iloc[1] == 0.25 and np.isnan(out["X"].iloc[2])
    assert out["S"].tolist() == ["a", "b", "c"]
    assert df["X"].iloc[0] == SAS_ZERO  # não altera o original
