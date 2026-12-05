"""Engenharia de atributos determinística (linha a linha, sem aprender nada dos dados).

Tudo aqui é seguro de aplicar ANTES do K-fold: não há estatística ajustada no conjunto inteiro
(nada de médias, imputação ou escalonamento - isso fica nos pipelines de modelagem, dentro de cada fold).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from obesity.data import spec

# (pergunta-filtro, dias/semana, minutos/dia)
_WORK_VIGOROUS = ("PAQ605", "PAQ610", "PAD615")
_WORK_MODERATE = ("PAQ620", "PAQ625", "PAD630")
_TRANSPORT = ("PAQ635", "PAQ640", "PAD645")
_LEISURE_VIGOROUS = ("PAQ650", "PAQ655", "PAD660")
_LEISURE_MODERATE = ("PAQ665", "PAQ670", "PAD675")

_PHQ9_ITEMS = [f"DPQ0{i}0" for i in range(1, 10)]
_PHQ9_MIN_ANSWERED = 7


def _weekly_minutes(df: pd.DataFrame, flag: str, days: str, mins: str) -> pd.Series:
    """dias/semana x minutos/dia. Quem respondeu 'Não' (2) na pergunta-filtro tem 0 min (não NaN)."""
    return (df[days] * df[mins]).mask(df[flag] == 2, 0.0)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # Sono: SLD010H (2007-2014, horas inteiras) e SLD012 (2015-2018, decimal) medem a mesma coisa.
    out["SLEEP_HRS"] = out["SLD012"].fillna(out["SLD010H"])

    # Atividade física: minutos semanais por domínio (trabalho, deslocamento, lazer)
    out["MIN_WORK_WK"] = _weekly_minutes(out, *_WORK_VIGOROUS) + _weekly_minutes(out, *_WORK_MODERATE)
    out["MIN_TRANS_WK"] = _weekly_minutes(out, *_TRANSPORT)
    out["MIN_LEISURE_WK"] = _weekly_minutes(out, *_LEISURE_VIGOROUS) + _weekly_minutes(out, *_LEISURE_MODERATE)

    # Composição da dieta: proporção de kcal por macronutriente (independe do tamanho da porção).
    # 4 kcal/g para carboidrato, proteína e açúcar; 9 kcal/g para gordura.
    kcal = out["DR1TKCAL"].replace(0, np.nan)
    out["PCT_CARB"] = out["DR1TCARB"] * 4.0 / kcal
    out["PCT_PROT"] = out["DR1TPROT"] * 4.0 / kcal
    out["PCT_FAT"] = out["DR1TTFAT"] * 9.0 / kcal
    out["PCT_SUGR"] = out["DR1TSUGR"] * 4.0 / kcal
    out["FIBER_DENSITY"] = out["DR1TFIBE"] * 1000.0 / kcal  # g de fibra por 1000 kcal

    # PHQ-9: soma dos 9 itens (0-27), exigindo ao menos 7 respondidos. DPQ050 (apetite) segue como feature.
    answered = out[_PHQ9_ITEMS].notna().sum(axis=1)
    out["PHQ9_SCORE"] = out[_PHQ9_ITEMS].sum(axis=1).where(answered >= _PHQ9_MIN_ANSWERED)

    drop = [c for c in spec.names_with_role(spec.ROLE_INTERMEDIATE) if c in out.columns]
    return out.drop(columns=drop)
