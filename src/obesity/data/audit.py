"""Auditoria de qualidade do dataset processado (usada no relatório e no log do build)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from obesity.data import spec


def missing_by_cycle(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """% de NaN de cada variável por ciclo (linhas = variáveis, colunas = ciclos)."""
    return (df.groupby("CYCLE")[columns].apply(lambda g: g.isna().mean() * 100)).T.round(1)


def variable_profile(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Uma linha por variável: grupo, tipo, % ausente, nº de valores distintos e estatísticas básicas."""
    rows = []
    for col in columns:
        var = spec.get_variable(col)
        s = df[col]
        row = {
            "variable": col,
            "group": spec.GROUP_LABELS.get(var.group, var.group) if var else "",
            "kind": var.kind if var else "",
            "missing_%": round(s.isna().mean() * 100, 2),
            "n_unique": int(s.nunique()),
        }
        if pd.api.types.is_numeric_dtype(s):
            row.update(min=s.min(), median=s.median(), p99=s.quantile(0.99), max=s.max())
        rows.append(row)
    return pd.DataFrame(rows).set_index("variable")


# (descrição, função que devolve a máscara dos registros suspeitos)
_DOMAIN_CHECKS = (
    ("Sedentário > 24h/dia (PAD680 > 1440 min)", lambda d: d["PAD680"] > 1440),
    ("Sono fora de [2, 20] h (SLEEP_HRS)", lambda d: (d["SLEEP_HRS"] < 2) | (d["SLEEP_HRS"] > 20)),
    ("Ingestão > 15.000 kcal/dia (DR1TKCAL)", lambda d: d["DR1TKCAL"] > 15000),
    ("Soma de macros > 130% das kcal (PCT_CARB+PCT_PROT+PCT_FAT)", lambda d: (d["PCT_CARB"] + d["PCT_PROT"] + d["PCT_FAT"]) > 1.30),
    ("Deslocamento > 10 h/dia (MIN_TRANS_WK > 4200 min/sem)", lambda d: d["MIN_TRANS_WK"] > 4200),
    ("Idade no top-code (RIDAGEYR = 80, '80 ou mais')", lambda d: d["RIDAGEYR"] == 80),
    ("Renda/pobreza no top-code (INDFMPIR = 5, '5 ou mais')", lambda d: d["INDFMPIR"] == 5),
)


def domain_checks(df: pd.DataFrame) -> pd.DataFrame:
    """Contagem de registros fisiologicamente implausíveis ou top-codificados. Não remove nada."""
    rows = [{"check": desc, "n_records": int(fn(df).sum())} for desc, fn in _DOMAIN_CHECKS]
    out = pd.DataFrame(rows)
    out["%"] = (out["n_records"] / len(df) * 100).round(2)
    return out


def bmi_consistency(df: pd.DataFrame) -> float:
    """Maior diferença |IMC medido - peso/altura²| em kg/m². Valida peso/altura (X_ceiling) e o IMC."""
    hw = df[["BMXWT", "BMXHT"]].dropna()
    calc = hw["BMXWT"] / (hw["BMXHT"] / 100.0) ** 2
    return float(np.abs(calc - df.loc[hw.index, "BMXBMI"]).max())
