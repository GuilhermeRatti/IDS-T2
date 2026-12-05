"""Orquestra o pipeline completo: download -> leitura -> filtro -> limpeza -> features -> alvos -> parquet.

    obesity build            # baixa o que faltar e (re)monta data/processed/
    obesity build --force    # refaz também o download

Saídas em data/processed/:
    nhanes_adults.parquet   o dataset final (1 linha por adulto)
    codebook.json           dicionário de dados (rótulos e códigos oficiais do CDC)
    coverage.csv            variável x ciclo: a coluna existia no arquivo do CDC?
    build_log.json          funil de filtros, trocas de códigos especiais, auditoria, contagens
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

from obesity.data import audit, clean, codebook, download, features, load, spec, targets
from obesity.data.dataset import split_dataset
from obesity.paths import BUILD_LOG_PATH, COVERAGE_PATH, DATASET_PATH, PROCESSED_DIR

log = logging.getLogger(__name__)


def final_columns() -> list[str]:
    """Ordem das colunas do parquet: ids, features, referências (IMC/peso/altura), alvos."""
    return [
        "SEQN",
        "CYCLE",
        *spec.feature_names(),
        *spec.names_with_role(spec.ROLE_TARGET_SOURCE),
        *spec.names_with_role(spec.ROLE_CEILING),
        targets.TARGET_6,
        targets.TARGET_3,
    ]


def build(*, download_missing: bool = True, force_download: bool = False, exclude_pregnant: bool = True) -> dict:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    if download_missing or force_download:
        download.download_all(force=force_download)

    log.info("Lendo e juntando os módulos de %d ciclos...", len(spec.CYCLES))
    raw, coverage = load.load_raw()
    n_by_cycle_raw = raw["CYCLE"].value_counts().sort_index().to_dict()

    df, funnel = clean.filter_population(raw, exclude_pregnant=exclude_pregnant)
    df, replaced = clean.apply_missing_codes(df)
    df = features.add_features(df)
    df = targets.add_targets(df)
    df = df[final_columns()].reset_index(drop=True)

    split_dataset(df)  # valida: sem vazamento em X, SEQN único, alvos completos
    df.to_parquet(DATASET_PATH, index=False)
    coverage.to_csv(COVERAGE_PATH)

    book = codebook.build_codebook()
    codebook.save_codebook(book)
    problems = codebook.audit_missing_codes(book)
    for p in problems:
        log.warning("AUDITORIA missing_codes: %s", p)

    log_data = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_rows": len(df),
        "n_columns": df.shape[1],
        "n_features": len(spec.feature_names()),
        "participants_by_cycle_raw": n_by_cycle_raw,
        "adults_by_cycle": df["CYCLE"].value_counts().sort_index().to_dict(),
        "funnel": funnel,
        "missing_codes_replaced": replaced,
        "columns_absent_in_cdc_files": {
            c: [v for v, ok in coverage[c].items() if not ok] for c in coverage.columns if not coverage[c].all()
        },
        "bmi_vs_weight_height_max_abs_diff": round(audit.bmi_consistency(df), 4),
        "codebook_audit_problems": problems,
    }
    BUILD_LOG_PATH.write_text(json.dumps(log_data, indent=1, ensure_ascii=False), encoding="utf-8")
    log.info("Dataset: %d adultos x %d colunas -> %s", len(df), df.shape[1], DATASET_PATH)
    return log_data

