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

# Divisão treino/teste + folds: sorteada UMA vez (sem seed) e reaproveitada por todos os experimentos
SPLITS_DIR = DATA_DIR / "splits"
SPLIT_PATH = SPLITS_DIR / "split.csv"  # SEQN -> partição (train/test) e fold (1..k, só no treino)
SPLIT_INFO_PATH = SPLITS_DIR / "split_info.json"  # quando foi sorteada, tamanhos, proporção das classes

# Experimentos: uma "bateria" por conjunto de variáveis (`spec.FEATURE_SETS`: full, controllable...), cada uma
# com sua validação cruzada, seu teste (e sua trava de uso único) e seus relatórios. A divisão é a mesma para todas.
EXPERIMENTS_DIR = DATA_DIR / "experiments"  # <conjunto>/{cv,test}/
EXPERIMENTS_REPORT_DIR = REPORTS_DIR / "experiments"  # <conjunto>/{tables,figures}/


def cv_runs_dir(feature_set: str) -> Path:
    """<modelo>/<config>/fold_<k>/... (validação cruzada nos 5 folds)"""
    return EXPERIMENTS_DIR / feature_set / "cv"


def test_runs_dir(feature_set: str) -> Path:
    """<modelo>/<config>/... (melhor config, treino nos 70%, teste nos 30%) + test_done.json"""
    return EXPERIMENTS_DIR / feature_set / "test"


def shap_dir(feature_set: str) -> Path:
    """<modelo>.parquet (valores de SHAP no teste, formato longo) + <modelo>.json (amostras, saída explicada)"""
    return EXPERIMENTS_DIR / feature_set / "shap"


def experiments_report_dir(feature_set: str) -> Path:
    """tables/*.csv e figures/{light,dark}/*.png de uma bateria"""
    return EXPERIMENTS_REPORT_DIR / feature_set
