"""Monta o relatório HTML autocontido (reports/data_overview.html) a partir do dataset processado.

Um único arquivo, sem servidor: as figuras vão embutidas (base64) e também salvas em reports/figures/.
Qualquer pessoa do grupo abre com duplo clique. Para refazer: `obesity report`.
"""

from __future__ import annotations

import base64
import html
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from obesity.data import audit, codebook, spec, targets
from obesity.data.dataset import load_processed
from obesity.paths import BUILD_LOG_PATH, FIGURES_DIR, REPORT_PATH
from obesity.viz import plots
from obesity.viz import style as st

_CSS = """
:root, :root[data-theme="dark"] { color-scheme: dark; --ink:#efefef; --ink2:#9c9c9c; --line:#303030; --page:#0b0b0b; --card:#191919; --grp:#222222; --blue:#338ced; --code:#262626; }
:root[data-theme="light"] { color-scheme: light; --ink:#191919; --ink2:#666666; --line:#e7e7e7; --page:#f9f9f9; --card:#ffffff; --grp:#f9f9f9; --blue:#257de0; --code:#f0f0f0; }
* { box-sizing: border-box; }
body { margin:0; background:var(--page); color:var(--ink); font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif; }
main { max-width:1180px; margin:0 auto; padding:32px 24px 80px; }
a { color:var(--blue); }
h1 { font-size:28px; margin:0 0 4px; } h2 { font-size:20px; margin:44px 0 12px; scroll-margin-top:16px; }
h3 { font-size:15px; margin:22px 0 6px; }
.sub { color:var(--ink2); margin:0 0 20px; }
nav { display:flex; flex-wrap:wrap; gap:6px 18px; margin:0 0 28px; padding:10px 0; border-block:1px solid var(--line); font-size:13.5px; }
nav a { text-decoration:none; } nav a:hover { text-decoration:underline; }
.tiles { display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; margin:18px 0 8px; }
.tile { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 16px; }
.tile b { display:block; font-size:30px; line-height:1.15; } .tile span { color:var(--ink2); font-size:13px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px 18px; margin:12px 0; overflow-x:auto; }
.card img { width:100%; height:auto; display:block; }
.card img.fig-light { display:none; }
:root[data-theme="light"] .card img.fig-light { display:block; } :root[data-theme="light"] .card img.fig-dark { display:none; }
.cap { color:var(--ink2); font-size:13px; margin:8px 0 0; }
table { border-collapse:collapse; width:100%; font-size:13px; }
th, td { text-align:left; padding:5px 10px; border-bottom:1px solid var(--line); vertical-align:top; }
th { color:var(--ink2); font-weight:600; white-space:nowrap; position:sticky; top:0; background:var(--card); }
td.n, th.n { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }
tr.grp td { background:var(--grp); font-weight:600; color:var(--ink2); }
code { background:var(--code); padding:1px 5px; border-radius:4px; font-size:12.5px; }
details { margin:10px 0; } summary { cursor:pointer; font-weight:600; padding:4px 0; }
ul.notes li { margin:6px 0; }
#theme-toggle { position:fixed; top:14px; right:16px; z-index:10; background:var(--card); color:var(--ink); border:1px solid var(--line); border-radius:999px; padding:6px 14px; font:inherit; font-size:13px; cursor:pointer; }
#theme-toggle:hover { border-color:var(--blue); } #theme-toggle:focus-visible { outline:2px solid var(--blue); outline-offset:2px; }
"""

_THEME_KEY = "obesity-report-theme"

_SECTIONS = (
    ("base", "Como a base foi montada"),
    ("amostra", "Amostra de participantes"),
    ("alvo", "Alvo: classes de IMC"),
    ("catalogo", "Catálogo de variáveis"),
    ("dist", "Distribuições"),
    ("imc", "Relação com o IMC"),
    ("ausentes", "Valores ausentes"),
    ("qualidade", "Qualidade dos dados"),
    ("notas", "Pontos de atenção"),
)


# ---------------------------------------------------------------------------------------------
# Helpers de HTML
# ---------------------------------------------------------------------------------------------


def _e(x) -> str:
    return html.escape(str(x))


def _num(x, digits: int = 2) -> str:
    """Número no padrão brasileiro, sem zeros à direita: 1234.5 -> '1.234,5'."""
    if x is None or pd.isna(x):
        return "–"
    s = f"{x:,.{digits}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def _table(headers: list[str], rows: list[list], numeric_cols: set[int] = frozenset()) -> str:
    th = "".join(f'<th class="n">{_e(h)}</th>' if i in numeric_cols else f"<th>{_e(h)}</th>" for i, h in enumerate(headers))
    body = []
    for r in rows:
        if isinstance(r, str):  # linha de cabeçalho de grupo
            body.append(f'<tr class="grp"><td colspan="{len(headers)}">{_e(r)}</td></tr>')
            continue
        tds = "".join(f'<td class="n">{_e(c)}</td>' if i in numeric_cols else f"<td>{_e(c)}</td>" for i, c in enumerate(r))
        body.append(f"<tr>{tds}</tr>")
    return f"<table><thead><tr>{th}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def _figure(make, name: str, alt: str, caption: str = "") -> str:
    """Renderiza o gráfico nos dois temas (make() devolve uma Figure nova a cada chamada).

    As duas imagens vão embutidas; o CSS mostra a do tema ativo (.fig-light / .fig-dark).
    """
    imgs = []
    for theme in st.THEMES:
        with st.use_theme(theme):
            path = st.save_fig(make(), FIGURES_DIR / theme / f"{name}.png", dpi=110)
        b64 = base64.b64encode(path.read_bytes()).decode()
        imgs.append(f'<img class="fig-{theme}" alt="{_e(alt)}" src="data:image/png;base64,{b64}">')
    cap = f'<p class="cap">{caption}</p>' if caption else ""
    return f'<div class="card">{"".join(imgs)}{cap}</div>'


def _decode(value, name: str, book: dict) -> str:
    if pd.isna(value):
        return "–"
    var = spec.get_variable(name)
    if var is not None and var.kind != spec.KIND_NUMERIC:
        label = codebook.value_labels(book.get(name)).get(float(value))
        if label:
            return f"{label} ({value:g})"
    return f"{value:.4g}" if isinstance(value, (float, np.floating)) else str(value)


# ---------------------------------------------------------------------------------------------
# Seções
# ---------------------------------------------------------------------------------------------


def _tiles(df: pd.DataFrame) -> str:
    obesity = (df[targets.TARGET_3] == "Obesity").mean() * 100
    items = [
        (st.fmt_int(len(df)), "adultos (20+) na base final"),
        (str(len(spec.feature_names())), "features indicadoras (X)"),
        (f"{df['CYCLE'].min()[:4]}–{df['CYCLE'].max()[5:]}", f"{df['CYCLE'].nunique()} ciclos do NHANES"),
        (st.fmt_pct(obesity), "com obesidade (IMC ≥ 30), na amostra"),
    ]
    return '<div class="tiles">' + "".join(f'<div class="tile"><b>{_e(v)}</b><span>{_e(t)}</span></div>' for v, t in items) + "</div>"


def _section_base(log: dict) -> str:
    funnel = [[s["step"], st.fmt_int(s["n"]), ("-" + st.fmt_int(s["dropped"])) if "dropped" in s else ""] for s in log["funnel"]]
    mods = []
    for m in spec.module_names():
        cols = [v for v in spec.VARIABLES if v.module == m and v.name != "SEQN"]
        mods.append([m, spec.MODULE_LABELS[m], len(cols), ", ".join(v.name for v in cols)])
    cdc = "https://wwwn.cdc.gov/nchs/nhanes/"
    return f"""
<p>Os dados vêm do <a href="{cdc}">NHANES (CDC/EUA)</a>: cada ciclo de 2 anos publica um arquivo por questionário/exame
(<em>módulo</em>), e todos se juntam pela chave <code>SEQN</code>. Este projeto usa {len(spec.CYCLES)} ciclos (2007–2018) × {len(spec.module_names())} módulos
= {len(spec.CYCLES) * len(spec.module_names())} arquivos <code>.xpt</code>, mais a documentação oficial de cada um (que gera o codebook).</p>
<h3>Funil de elegibilidade</h3>
<div class="card">{_table(["Passo", "Participantes", "Removidos"], funnel, {1, 2})}</div>
<h3>Módulos usados</h3>
<div class="card">{_table(["Módulo", "Conteúdo", "Nº vars", "Variáveis"], mods, {2})}</div>"""


def _section_sample(df: pd.DataFrame, book: dict, n: int = 5) -> str:
    cols = spec.feature_names()
    pool = df[df[cols].isna().sum(axis=1) <= 3]  # linhas "completas", para a amostra ser informativa
    sample = pool.sample(n).reset_index(drop=True)  # sem seed (regra da equipe): a amostra muda a cada relatório
    headers = ["Variável", "Descrição", *[f"SEQN {r.SEQN}" for r in sample.itertuples()]]
    rows: list = []
    for group, label in spec.GROUP_LABELS.items():
        names = [c for c in cols if spec.get_variable(c).group == group]
        if not names:
            continue
        rows.append(label)
        for name in names:
            rows.append([name, st.shorten(codebook.label_for(name, book), 60), *[_decode(sample.loc[i, name], name, book) for i in range(n)]])
    rows.append("Referência (nunca entram em X) e alvos")
    own_labels = {targets.TARGET_6: "Classe de IMC (6 classes OMS)", targets.TARGET_3: "Classe de IMC (3 classes clínicas)"}
    for name in ["BMXBMI", "BMXWT", "BMXHT", targets.TARGET_6, targets.TARGET_3]:
        label = own_labels.get(name) or st.shorten(codebook.label_for(name, book), 60)
        rows.append([name, label, *[_decode(sample.loc[i, name], name, book) for i in range(n)]])
    rows.append("Origem")
    rows.append(["CYCLE", "Ciclo do NHANES", *sample["CYCLE"].tolist()])
    return f"""
<p>{n} participantes sorteados (semente fixa; apenas linhas com no máximo 3 features ausentes). Valores categóricos aparecem decodificados
com o rótulo oficial do CDC e o código entre parênteses; “–” é ausente.</p>
<div class="card">{_table(headers, rows)}</div>"""


def _section_target(df: pd.DataFrame) -> str:
    return (
        _figure(lambda: plots.target_distribution(df), "target_distribution", "Contagem de participantes por classe de IMC (6 e 3 classes)",
                "Classes pelas faixas da OMS aplicadas ao IMC medido. Peso insuficiente é muito raro: relevante para métricas macro e para o desbalanceamento.")
        + _figure(lambda: plots.bmi_histogram(df), "bmi_histogram", "Histograma do IMC com as faixas da OMS")
        + _figure(lambda: plots.target_by_cycle(df), "target_by_cycle", "Classes de IMC por ciclo e tendência da obesidade",
                  "Há deriva temporal: a obesidade tende a subir ao longo dos ciclos. Isso importa se um dia validarmos por tempo (treinar no passado, testar no futuro). "
                  "Percentuais da <em>amostra</em>, sem pesos amostrais.")
    )


def _section_catalog(df: pd.DataFrame, book: dict) -> str:
    cols = spec.feature_names()
    prof = audit.variable_profile(df, cols)
    out = ['<p>Tabela por grupo temático. Em “Tipo”: <em>numeric</em> (contínua/contagem), <em>binary</em> (1=Sim, 2=Não), '
           '<em>ordinal</em> (escala ordenada) e <em>categorical</em> (rótulos sem ordem).</p>']
    for group, label in spec.GROUP_LABELS.items():
        names = [c for c in cols if spec.get_variable(c).group == group]
        if not names:
            continue
        rows = []
        for n in names:
            r = prof.loc[n]
            rows.append([n, st.shorten(codebook.label_for(n, book), 70), r["kind"], _num(r["missing_%"], 1) + "%", st.fmt_int(r["n_unique"]),
                         _num(r.get("min")), _num(r.get("median")), _num(r.get("p99")), _num(r.get("max"))])
        out.append(f'<details open><summary>{_e(label)} ({len(names)})</summary><div class="card">'
                   + _table(["Variável", "Rótulo", "Tipo", "Ausente", "Distintos", "Mín", "Mediana", "p99", "Máx"], rows, {3, 4, 5, 6, 7, 8})
                   + "</div></details>")
    return "\n".join(out)


def _section_dist(df: pd.DataFrame, book: dict) -> str:
    return (
        '<h3>Variáveis numéricas</h3>'
        + _figure(lambda: plots.numeric_distributions(df, book), "numeric_distributions", "Histogramas de todas as features numéricas",
                  "Eixo x truncado no percentil 99 (a cauda de 1% fica fora do gráfico). “zeros” indica proporção de zeros quando ≥ 20% (variáveis inflacionadas em zero).")
        + '<h3>Variáveis categóricas, binárias e ordinais</h3>'
        + _figure(lambda: plots.categorical_grid(df, book, mode="share"), "categorical_share", "Distribuição das respostas das features categóricas",
                  "Percentual entre quem respondeu. Em binárias do CDC, 1 = Sim e 2 = Não.")
    )


def _section_bmi(df: pd.DataFrame, book: dict) -> str:
    return (
        '<p>Primeiro olhar sobre quais indicadores carregam sinal. Não é modelagem: são associações marginais, uma variável por vez.</p>'
        + _figure(lambda: plots.bmi_correlations(df, book), "bmi_correlations", "Correlação de Spearman das features com o IMC",
                  "Associações fracas (|ρ| &lt; 0,25): esperado, já que estamos prevendo IMC sem peso/altura. O teto de referência (peso+altura) existe justamente para contextualizar isso.")
        + _figure(lambda: plots.numeric_by_class(df, book), "numeric_by_class", "Boxplots das features numéricas mais associadas ao IMC, por classe",
                  "Caixa = quartis; bigodes = percentis 5–95; sem outliers. Cores = classes de IMC (cinza: peso insuficiente; azul mais escuro: IMC maior).")
        + _figure(lambda: plots.categorical_grid(df, book, mode="obesity_rate"), "categorical_obesity_rate", "Taxa de obesidade por categoria de cada feature categórica")
        + '<h3>Colinearidade entre features numéricas</h3>'
        + _figure(lambda: plots.correlation_heatmap(df), "correlation_heatmap", "Matriz de correlação de Spearman entre as features numéricas",
                  "O bloco de nutrientes (DR1T*) é fortemente correlacionado entre si, tudo mede, em parte, “quanto a pessoa comeu”. Relevante para escolha de modelos e regularização.")
    )


def _section_missing(df: pd.DataFrame, log: dict) -> str:
    miss = audit.missing_by_cycle(df, spec.feature_names())
    absent = log["columns_absent_in_cdc_files"]
    absent_rows = [[c, ", ".join(v)] for c, v in absent.items()]
    return (
        "<p>Mapa de calor: % de ausentes por variável e ciclo (só variáveis com mais de 0,5% em algum ciclo; células ≥ 40% numeradas).</p>"
        + _figure(lambda: plots.missingness_heatmap(miss), "missingness_heatmap", "Percentual de valores ausentes por variável e ciclo")
        + "<h3>Colunas que não existem no arquivo do CDC de certos ciclos</h3>"
        + '<div class="card">' + _table(["Ciclo", "Colunas ausentes no arquivo"], absent_rows) + "</div>"
        + '<p class="cap">Só o módulo de sono muda de nome: <code>SLD010H</code> (2007–2014) → <code>SLD012</code> (2015–2018). As duas são unificadas em <code>SLEEP_HRS</code>.</p>'
    )


def _section_quality(df: pd.DataFrame, log: dict) -> str:
    checks = audit.domain_checks(df)
    check_rows = [[r["check"], st.fmt_int(r["n_records"]), _num(r["%"], 2) + "%"] for r in checks.to_dict("records")]
    replaced = sorted(log["missing_codes_replaced"].items(), key=lambda kv: -kv[1])
    problems = log["codebook_audit_problems"]
    audit_msg = "nenhum problema" if not problems else "<br>".join(_e(p) for p in problems)
    return f"""
<h3>Checagens de domínio (não removem registros, só contam)</h3>
<div class="card">{_table(["Checagem", "Registros", "% da base"], check_rows, {1, 2})}</div>
<h3>Consistência</h3>
<div class="card"><ul class="notes">
<li>Maior diferença |IMC medido − peso/altura²|: <b>{_num(log['bmi_vs_weight_height_max_abs_diff'], 3)} kg/m²</b> (arredondamento; confirma que peso+altura reconstroem o IMC, por isso ficam fora de X).</li>
<li>Auditoria dos códigos especiais (<code>missing_codes</code> da spec × codebook oficial): <b>{audit_msg}</b>.</li>
</ul></div>
<details><summary>Códigos “Refused / Don’t know / top-code” convertidos em NaN ({len(replaced)} variáveis)</summary>
<div class="card">{_table(["Variável", "Células convertidas"], [[k, st.fmt_int(v)] for k, v in replaced], {1})}</div></details>"""


def _section_notes() -> str:
    return """
<ul class="notes">
<li><b>Ausente nem sempre é “dado faltando”.</b> <code>SMQ040</code> (fuma atualmente?) só é perguntada a quem já fumou 100+ cigarros e <code>ALQ130</code> (doses/dia) só a quem bebe:
os ~56% e ~40% de NaN são, em grande parte, “não se aplica”. Decidir como tratar (categoria própria, indicador de ausência) faz parte do pré-processamento, <b>dentro de cada fold</b> do K-fold.</li>
<li><b>Mudança de questionário entre ciclos.</b> <code>BPQ080</code> (colesterol alto) tem ~30% de ausentes em 2007–2010 e &lt;1% depois (provável mudança no fluxo de perguntas).</li>
<li><b>Top-codes.</b> <code>RIDAGEYR</code> = 80 significa “80 ou mais”; <code>INDFMPIR</code> = 5 significa “5 ou mais”. <code>DBD895/DBD900</code> (5555) e <code>DBD905/DBD910</code> (6666) são faixas “mais de N” e foram convertidos em NaN.</li>
<li><b>Causalidade reversa.</b> Condições diagnosticadas (<code>BPQ020</code> hipertensão, <code>BPQ080</code> colesterol, <code>DIQ010</code> diabetes, <code>MCQ010</code> asma) podem ser <em>consequência</em> do excesso de peso, não hábito.
Se o objetivo é relacionar hábitos/histórico familiar ao IMC, vale testar o modelo com e sem esse grupo (ablação por grupo temático: o campo <code>group</code> da spec foi pensado para isso).</li>
<li><b>Nutrientes = um único dia.</b> O recordatório de 24h (dia 1) é ruidoso como medida de dieta habitual. <code>DR1DRSTZ</code> diz se o recordatório foi confiável/completo.</li>
<li><b>Amostra complexa.</b> O NHANES super-amostra certos grupos; percentuais aqui são da amostra, não da população dos EUA (isso exigiria os pesos amostrais, que não usamos).</li>
<li><b>Gestantes excluídas</b> (<code>RIDEXPRG</code> = 1): o IMC delas reflete a gestação, não adiposidade. É um filtro configurável (<code>obesity build --keep-pregnant</code>).</li>
<li><b>Artefato do XPT corrigido.</b> Zeros do SAS chegam como 5,4e-79 na leitura; são normalizados para 0 em <code>load.normalize_sas_zeros</code>. Sem isso, <code>x == 0</code> falha em silêncio (ex.: kcal = 0 gerava razões de macronutrientes absurdas).</li>
</ul>"""


# ---------------------------------------------------------------------------------------------
# Montagem
# ---------------------------------------------------------------------------------------------


def build_report(path: Path = REPORT_PATH) -> Path:
    df = load_processed()
    book = codebook.load_codebook()
    log = json.loads(BUILD_LOG_PATH.read_text(encoding="utf-8"))

    bodies = {
        "base": _section_base(log),
        "amostra": _section_sample(df, book),
        "alvo": _section_target(df),
        "catalogo": _section_catalog(df, book),
        "dist": _section_dist(df, book),
        "imc": _section_bmi(df, book),
        "ausentes": _section_missing(df, log),
        "qualidade": _section_quality(df, log),
        "notas": _section_notes(),
    }
    nav = "".join(f'<a href="#{k}">{_e(t)}</a>' for k, t in _SECTIONS)
    sections = "".join(f'<h2 id="{k}">{_e(t)}</h2>{bodies[k]}' for k, t in _SECTIONS)
    built = datetime.fromisoformat(log["built_at"]).strftime("%d/%m/%Y %H:%M")

    page = f"""<!doctype html>
<html lang="pt-BR" data-theme="dark"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>NHANES · visão geral dos dados</title><style>{_CSS}</style>
<script>(function(){{try{{var t=localStorage.getItem("{_THEME_KEY}");if(t==="light"||t==="dark")document.documentElement.dataset.theme=t;}}catch(e){{}}}})();</script>
</head>
<body><button id="theme-toggle" type="button" aria-label="Alternar entre tema claro e escuro"></button><main>
<h1>NHANES 2007–2018 · visão geral dos dados</h1>
<p class="sub">Classificador de níveis de IMC a partir de hábitos, histórico familiar e atividade física. Base montada em {built} (UTC).</p>
{_tiles(df)}
<nav>{nav}</nav>
{sections}
</main>
<script>(function(){{var r=document.documentElement,b=document.getElementById("theme-toggle");
function label(){{b.textContent=r.dataset.theme==="dark"?"☀ Tema claro":"☾ Tema escuro";}}
b.addEventListener("click",function(){{var n=r.dataset.theme==="dark"?"light":"dark";r.dataset.theme=n;try{{localStorage.setItem("{_THEME_KEY}",n);}}catch(e){{}}label();}});label();}})();</script>
</body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path
