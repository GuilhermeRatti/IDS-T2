"""Codebook: dicionário de dados extraído da documentação oficial (.htm) do CDC.

Substitui o `explain_tag` do notebook de playground, mas sem depender de rede e cobrindo todos
os ciclos. Serve para:
  - traduzir códigos numéricos em rótulos legíveis nos gráficos (1 -> "Male");
  - auditar os `missing_codes` declarados em spec.py contra a documentação (audit_missing_codes);
  - consulta rápida pela CLI:  obesity explain DBQ700
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from bs4 import BeautifulSoup

from obesity.data import spec
from obesity.data.download import raw_path
from obesity.paths import CODEBOOK_PATH, RAW_DIR

log = logging.getLogger(__name__)

_WS = re.compile(r"\s+")
_NOT_ANSWERED = re.compile(r"refused|don'?t\s*know|dont\s*know", re.IGNORECASE)


def _clean(text: str) -> str:
    return _WS.sub(" ", text.replace("\xa0", " ")).strip()


# ---------------------------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------------------------


def parse_doc(html: str) -> dict[str, dict]:
    """Lê uma página de documentação do CDC (um módulo de um ciclo) -> {variável: entrada}."""
    soup = BeautifulSoup(html, "lxml")
    out: dict[str, dict] = {}
    for h3 in soup.find_all("h3", class_="vartitle"):
        name = h3.get("id") or _clean(h3.get_text()).split(" - ")[0]
        block = h3.find_parent("div")
        if block is None:
            continue

        fields: dict[str, str] = {}
        key = None
        for tag in block.find_all(["dt", "dd"]):
            if tag.name == "dt":
                key = _clean(tag.get_text()).rstrip(":")
            elif key is not None:
                fields.setdefault(key, _clean(tag.get_text()))
                key = None

        values = []
        table = block.find("table")
        if table is not None:
            for tr in table.find_all("tr"):
                tds = tr.find_all("td")
                if len(tds) >= 2:
                    values.append({"code": _clean(tds[0].get_text()), "description": _clean(tds[1].get_text())})

        out[name] = {
            "name": name,
            "label": fields.get("SAS Label", ""),
            "question": fields.get("English Text", ""),
            "target": fields.get("Target", ""),
            "values": values,
        }
    return out


def build_codebook(raw_dir: Path = RAW_DIR, cycles=spec.CYCLES, modules: list[str] | None = None) -> dict[str, dict]:
    """Consolida a documentação de todos os ciclos/módulos baixados em um único dicionário.

    Vale o texto do ciclo MAIS RECENTE; códigos que só existiam em ciclos antigos são acrescentados.
    """
    modules = modules or spec.module_names()
    book: dict[str, dict] = {}
    for cycle in reversed(cycles):  # do mais novo para o mais antigo
        for module in modules:
            path = raw_path(cycle, module, "htm", raw_dir)
            if not path.exists():
                log.warning("Documentação ausente: %s", path)
                continue
            for name, entry in parse_doc(path.read_text(encoding="utf-8", errors="replace")).items():
                if name not in book:
                    book[name] = {**entry, "module": module, "cycles": [cycle.label]}
                else:
                    known = {v["code"] for v in book[name]["values"]}
                    book[name]["values"] += [v for v in entry["values"] if v["code"] not in known]
                    book[name]["cycles"].append(cycle.label)
    for entry in book.values():
        entry["cycles"].sort()
    return book


def save_codebook(book: dict[str, dict], path: Path = CODEBOOK_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(book, ensure_ascii=False, indent=1), encoding="utf-8")


def load_codebook(path: Path = CODEBOOK_PATH) -> dict[str, dict]:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------
# Consultas
# ---------------------------------------------------------------------------------------------


def _as_number(code: str) -> float | None:
    try:
        return float(code)
    except ValueError:
        return None


def value_labels(entry: dict | None) -> dict[float, str]:
    """{código numérico: descrição}. Ignora faixas ('0 to 79') e o '.' de ausente."""
    if not entry:
        return {}
    labels = {}
    for v in entry["values"]:
        num = _as_number(v["code"])
        if num is not None:
            labels[num] = v["description"]
    return labels


def audit_missing_codes(book: dict[str, dict], variables=spec.VARIABLES) -> list[str]:
    """Compara os `missing_codes` da spec com a documentação oficial. Retorna lista de problemas.

    Pega dois tipos de erro: (1) código declarado que não existe na doc (ex.: 77 onde a doc usa 7);
    (2) código 'Refused'/"Don't know" documentado e não tratado (vira valor numérico falso).
    """
    problems = []
    for var in variables:
        entry = book.get(var.name)
        if entry is None:
            problems.append(f"{var.name}: sem entrada no codebook (módulo {var.module})")
            continue
        labels = value_labels(entry)
        declared = set(var.missing_codes)
        for code in sorted(declared - set(labels)):
            problems.append(f"{var.name}: código {code:g} declarado em missing_codes não existe na documentação")
        for code, desc in sorted(labels.items()):
            if _NOT_ANSWERED.search(desc) and code not in declared:
                problems.append(f"{var.name}: código {code:g} ('{desc}') não está em missing_codes")
    return problems


def label_for(name: str, book: dict[str, dict]) -> str:
    """Rótulo curto de uma variável: SAS Label do CDC, ou a descrição própria se for derivada."""
    entry = book.get(name)
    if entry and entry["label"]:
        return entry["label"]
    var = spec.get_variable(name)
    return var.description if var and var.description else name


def explain(name: str, book: dict[str, dict]) -> str:
    """Texto legível sobre uma variável (substitui o explain_tag do notebook)."""
    entry = book.get(name.upper())
    if entry is None:
        var = spec.get_variable(name.upper())
        if var is not None and var.module == "derived":
            return (f"{var.name}  |  atributo DERIVADO (calculado em obesity/data/features.py)\n"
                    f"Descrição: {var.description}\nGrupo: {spec.GROUP_LABELS[var.group]}, tipo={var.kind}")
        return f"Variável '{name}' não encontrada no codebook."
    var = spec.get_variable(entry["name"])
    lines = [
        "=" * 78,
        f"{entry['name']}  |  módulo {entry['module']}  |  ciclos: {', '.join(entry['cycles'])}",
        "=" * 78,
        f"Rótulo : {entry['label']}",
        f"Pergunta: {entry['question']}",
        f"Público : {entry['target']}",
    ]
    if var:
        lines.append(f"No projeto: grupo={spec.GROUP_LABELS[var.group]}, tipo={var.kind}, papel={var.role}"
                     + (f", códigos->NaN={list(var.missing_codes)}" if var.missing_codes else ""))
    else:
        lines.append("No projeto: não usada (fora da spec)")
    lines.append("Valores :")
    lines += [f"   {v['code']:>14}  {v['description']}" for v in entry["values"]]
    return "\n".join(lines)
