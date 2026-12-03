"""Fixtures compartilhadas. Os testes unitários são offline e não dependem de data/."""

import numpy as np
import pandas as pd
import pytest

from obesity.data import spec


@pytest.fixture
def blank_frame():
    """Fábrica de DataFrames com TODAS as colunas da spec (NaN), sobrescrevíveis por coluna."""

    def make(n: int = 3, **cols) -> pd.DataFrame:
        df = pd.DataFrame({v.name: np.full(n, np.nan) for v in spec.VARIABLES})
        df["SEQN"] = np.arange(1, n + 1)
        df["CYCLE"] = "2017-2018"
        for name, values in cols.items():
            df[name] = values
        return df

    return make
