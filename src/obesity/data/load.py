"""Leitura dos .xpt brutos e junção (merge por SEQN) em um DataFrame único, ciclos empilhados.

Aqui NÃO há limpeza nem filtros: só leitura + seleção das colunas da spec. Colunas que não
existem no arquivo de um ciclo viram NaN, e isso fica registrado na tabela de cobertura
(variável x ciclo), que também aparece no relatório.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from obesity.data import spec
from obesity.data.download import raw_path
from obesity.paths import RAW_DIR

log = logging.getLogger(__name__)


# Conversão IBM->IEEE do XPT: o "0" do SAS chega como 16**-65 = 5.397605346934028e-79 (o menor float
# IBM positivo). Sem corrigir, `x == 0` e `.replace(0, nan)` falham em silêncio (ex.: kcal = 0).
_SAS_ZERO_THRESHOLD = 1e-30


def normalize_sas_zeros(df: pd.DataFrame) -> pd.DataFrame:
    """Troca os 'quase zeros' do XPT por 0.0 exato (nenhum dado real do NHANES é tão pequeno)."""
    num = df.select_dtypes("number")
    tiny = (num.abs() > 0) & (num.abs() < _SAS_ZERO_THRESHOLD)
    out = df.copy()
    out[num.columns] = num.mask(tiny, 0.0)
    return out


def read_module(cycle: spec.Cycle, module: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Lê o .xpt completo de um módulo/ciclo (todas as colunas do CDC)."""
    path = raw_path(cycle, module, "xpt", raw_dir)
    if not path.exists():
        raise FileNotFoundError(f"{path} não existe. Rode `obesity download`.")
    df = pd.read_sas(path, format="xport", encoding="ISO-8859-1")
    if not df["SEQN"].is_unique:  # um merge com chave repetida multiplicaria linhas em silêncio
        raise ValueError(f"SEQN duplicado em {path.name}")
    return normalize_sas_zeros(df)


def load_cycle(cycle: spec.Cycle, raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, dict[str, bool]]:
    """Junta os módulos de um ciclo. DEMO é a base (todos os participantes); o resto entra por left join.

    Retorna (df, presença) onde presença[var] diz se a coluna existia no arquivo do CDC.
    """
    present: dict[str, bool] = {}
    merged: pd.DataFrame | None = None
    for module in spec.module_names():
        raw = read_module(cycle, module, raw_dir)
        cols = spec.columns_for(module)
        for col in cols:
            present[col] = col in raw.columns
        tbl = raw.reindex(columns=cols)  # coluna ausente no arquivo -> NaN
        merged = tbl if merged is None else merged.merge(tbl, on="SEQN", how="left", validate="one_to_one")

    assert merged is not None
    absent = [c for c, ok in present.items() if not ok]
    if absent:
        log.info("ciclo %s: colunas ausentes no CDC (viram NaN): %s", cycle.label, absent)
    merged["SEQN"] = merged["SEQN"].astype("int64")
    merged["CYCLE"] = cycle.label
    return merged, present


def load_raw(
    cycles=spec.CYCLES, raw_dir: Path = RAW_DIR
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Empilha todos os ciclos. Retorna (df, cobertura).

    cobertura: índice = variável, colunas = ciclos, valor = True se a coluna existe no arquivo do CDC.
    """
    frames, coverage = [], {}
    for cycle in cycles:
        df, present = load_cycle(cycle, raw_dir)
        frames.append(df)
        coverage[cycle.label] = present
    out = pd.concat(frames, ignore_index=True)
    if not out["SEQN"].is_unique:
        raise ValueError("SEQN duplicado entre ciclos")
    cov = pd.DataFrame(coverage)
    cov.index.name = "variable"
    return out, cov

