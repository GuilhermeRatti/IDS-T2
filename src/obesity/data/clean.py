"""Limpeza: códigos especiais do CDC -> NaN e filtro da população de estudo."""

from __future__ import annotations

import numpy as np
import pandas as pd

from obesity.data import spec

MIN_AGE = 20  # adultos: DMDEDUC2 (escolaridade) e vários módulos só se aplicam a 20+
PREGNANT_CODE = 1  # RIDEXPRG: 1 = grávida no exame (o IMC dela não reflete adiposidade)


def apply_missing_codes(
    df: pd.DataFrame, variables=spec.VARIABLES
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Troca por NaN os códigos 'Refused'/'Don't know'/top-codes declarados em spec.missing_codes.

    Retorna (df novo, {variável: nº de células trocadas}) - útil para o log do build.
    """
    out = df.copy()
    replaced: dict[str, int] = {}
    for var in variables:
        if var.missing_codes and var.name in out.columns:
            mask = out[var.name].isin(var.missing_codes)
            if mask.any():
                replaced[var.name] = int(mask.sum())
                out[var.name] = out[var.name].mask(mask, np.nan)
    return out, replaced


def filter_population(
    df: pd.DataFrame, *, min_age: int = MIN_AGE, exclude_pregnant: bool = True
) -> tuple[pd.DataFrame, list[dict]]:
    """Aplica os filtros de elegibilidade e devolve também o 'funil' (n restante após cada passo)."""
    funnel = [{"step": "Participantes (DEMO, 6 ciclos)", "n": len(df)}]

    df = df[df["RIDAGEYR"] >= min_age]
    funnel.append({"step": f"Idade >= {min_age} anos", "n": len(df)})

    df = df[df["BMXBMI"].notna()]
    funnel.append({"step": "IMC medido (BMXBMI não nulo)", "n": len(df)})

    if exclude_pregnant:
        df = df[df["RIDEXPRG"] != PREGNANT_CODE]
        funnel.append({"step": "Exclui gestantes (RIDEXPRG = 1)", "n": len(df)})

    for prev, cur in zip(funnel, funnel[1:]):
        cur["dropped"] = prev["n"] - cur["n"]
    return df.copy(), funnel
