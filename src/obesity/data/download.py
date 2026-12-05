"""Download dos arquivos brutos do CDC para data/raw/nhanes/<ciclo>/.

Para cada (ciclo, módulo) baixamos:
  - <MODULO>_<sufixo>.xpt  dados (SAS Transport)
  - <MODULO>_<sufixo>.htm  documentação oficial (usada para montar o codebook)

O download é idempotente: arquivos já presentes e válidos são pulados (use force=True para refazer).
Guardamos o módulo INTEIRO (todas as colunas); a seleção de colunas é feita depois, em load.py.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from obesity.data import spec
from obesity.paths import RAW_DIR

log = logging.getLogger(__name__)

_XPT_MAGIC = b"HEADER RECORD*******LIBRARY HEADER RECORD"
_USER_AGENT = "ids-t2-obesity-academic-project/0.1"


@dataclass(frozen=True)
class RawFile:
    cycle: spec.Cycle
    module: str
    ext: str  # "xpt" | "htm"

    @property
    def url(self) -> str:
        return spec.CDC_BASE_URL.format(
            pub_year=self.cycle.pub_year, file=spec.file_stem(self.module, self.cycle), ext=self.ext
        )

    @property
    def path(self) -> Path:
        return raw_path(self.cycle, self.module, self.ext)


def raw_path(cycle: spec.Cycle, module: str, ext: str, raw_dir: Path = RAW_DIR) -> Path:
    return raw_dir / cycle.label / f"{spec.file_stem(module, cycle)}.{ext}"


def _is_valid(path: Path, ext: str) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    with path.open("rb") as fh:
        head = fh.read(len(_XPT_MAGIC))
    if ext == "xpt":
        return head == _XPT_MAGIC  # o CDC às vezes devolve uma página HTML de erro com status 200
    return True


def _session() -> requests.Session:
    s = requests.Session()
    retry = Retry(total=4, backoff_factor=1.5, status_forcelist=(429, 500, 502, 503, 504))
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.headers["User-Agent"] = _USER_AGENT
    return s


def _fetch(session: requests.Session, f: RawFile, force: bool) -> str:
    """Baixa um arquivo. Retorna 'cached' | 'downloaded'. Levanta RuntimeError se falhar."""
    if not force and _is_valid(f.path, f.ext):
        return "cached"
    f.path.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.path.with_suffix(f.path.suffix + ".part")
    try:
        with session.get(f.url, timeout=60, stream=True) as r:
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code} em {f.url}")
            with tmp.open("wb") as fh:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    fh.write(chunk)
        if not _is_valid(tmp, f.ext):
            raise RuntimeError(f"Conteúdo inválido (não é {f.ext.upper()}) em {f.url}")
        tmp.replace(f.path)  # escrita atômica: nunca fica arquivo pela metade
    finally:
        tmp.unlink(missing_ok=True)
    return "downloaded"


def plan(
    cycles=spec.CYCLES, modules: list[str] | None = None, docs: bool = True
) -> list[RawFile]:
    modules = modules or spec.module_names()
    exts = ("xpt", "htm") if docs else ("xpt",)
    return [RawFile(c, m, e) for c in cycles for m in modules for e in exts]


def download_all(
    cycles=spec.CYCLES,
    modules: list[str] | None = None,
    *,
    docs: bool = True,
    force: bool = False,
    workers: int = 4,
) -> dict[str, int]:
    """Baixa tudo o que a spec exige. Retorna contagem {'cached': n, 'downloaded': n}."""
    files = plan(cycles, modules, docs)
    todo = [f for f in files if force or not _is_valid(f.path, f.ext)]
    log.info("%d arquivos na spec, %d a baixar (%d já em cache)", len(files), len(todo), len(files) - len(todo))

    if not todo:
        return {"cached": len(files), "downloaded": 0}

    session = _session()

    def work(f: RawFile) -> str | None:
        """Retorna None se ok, ou a mensagem de erro."""
        name = f"{f.cycle.label}/{spec.file_stem(f.module, f.cycle)}.{f.ext}"
        try:
            _fetch(session, f, force)
            log.info("  ok  %s", name)
            return None
        except Exception as exc:  # noqa: BLE001 - agregamos e reportamos no final
            return f"{name}: {exc}"

    with ThreadPoolExecutor(max_workers=workers) as pool:  # poucos workers: somos gentis com o CDC
        errors = [e for e in pool.map(work, todo) if e]

    if errors:
        raise RuntimeError("Falha ao baixar:\n  " + "\n  ".join(sorted(errors)))
    return {"cached": len(files) - len(todo), "downloaded": len(todo)}
