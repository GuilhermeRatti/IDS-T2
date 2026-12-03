"""Caminhos centralizados do projeto. Nenhum outro módulo deve montar caminhos "na mão"."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Dá para mover os dados para outro disco: export OBESITY_DATA_DIR=/caminho/para/dados
DATA_DIR = Path(os.environ.get("OBESITY_DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw" / "nhanes"  # <ciclo>/<MODULO>_<sufixo>.xpt|.htm (cópia fiel do CDC)
PROCESSED_DIR = DATA_DIR / "processed"  # artefatos gerados pelo `obesity build`

REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Artefatos de saída do build
DATASET_PATH = PROCESSED_DIR / "nhanes_adults.parquet"
CODEBOOK_PATH = PROCESSED_DIR / "codebook.json"
COVERAGE_PATH = PROCESSED_DIR / "coverage.csv"
BUILD_LOG_PATH = PROCESSED_DIR / "build_log.json"
REPORT_PATH = REPORTS_DIR / "data_overview.html"

# Resultados por fold dos experimentos de modelagem (insumo de boxplots e testes estatísticos)
CV_RESULTS_DIR = REPORTS_DIR / "cv"
