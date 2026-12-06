"""Gráficos de exploração do dataset processado. Cada função recebe dados e devolve uma Figure.

Nenhuma função aqui salva arquivos nem monta HTML (isso é do report.py), e nenhuma lê disco:
recebem o DataFrame e o codebook. Assim dá para reutilizá-las em outros relatórios.
"""

from __future__ import annotations

import math

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from obesity.data import codebook, spec, targets
from obesity.viz import style as st

TARGET6, TARGET3 = targets.TARGET_6, targets.TARGET_3
_SHORT6 = ["Insuf.", "Normal", "Sobrep.", "Ob. I", "Ob. II", "Ob. III"]


# ---------------------------------------------------------------------------------------------
# Seleção de variáveis (sempre a partir da spec, nunca listas manuais)
# ---------------------------------------------------------------------------------------------


def features_of_kind(df: pd.DataFrame, *kinds: str) -> list[str]:
    return [n for n in spec.feature_names() if n in df.columns and spec.get_variable(n).kind in kinds]


def _panel_header(ax, name: str, label: str, missing_pct: float | None = None) -> None:
    ax.text(0, 1.20, name, transform=ax.transAxes, fontsize=9, fontweight="bold", color=st.INK)
    ax.text(0, 1.06, st.shorten(label, 34), transform=ax.transAxes, fontsize=7, color=st.INK_2)
    if missing_pct is not None:
        ax.text(1.0, 1.20, f"ausente {missing_pct:.0f}%", transform=ax.transAxes, ha="right", fontsize=7, color=st.INK_2)


def _hide_unused(axes, used: int) -> None:
    for ax in axes.ravel()[used:]:
        ax.set_visible(False)


# ---------------------------------------------------------------------------------------------
# Alvo
# ---------------------------------------------------------------------------------------------


def target_distribution(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.3), gridspec_kw={"width_ratios": [6, 3.6]})
    specs = (
        (axes[0], TARGET6, targets.LABELS_6, st.CLASS6_COLORS, st.CLASS6_PT, "Target_6 · 6 classes OMS"),
        (axes[1], TARGET3, targets.LABELS_3, st.CLASS3_COLORS, st.CLASS3_PT, "Target_3 · 3 classes clínicas"),
    )
    for ax, col, labels, colors, pt, title in specs:
        counts = df[col].value_counts().reindex(labels)
        y = np.arange(len(labels))
        ax.barh(y, counts.values, color=[colors[l] for l in labels], height=0.62)
        ax.set_yticks(y, [pt[l] for l in labels])
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlim(0, counts.max() * 1.32)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.xaxis.set_major_formatter(lambda v, _: st.fmt_int(v))
        st.clean_axes(ax, grid="x")
        for yi, n in zip(y, counts.values):
            ax.text(n + counts.max() * 0.015, yi, f"{st.fmt_int(n)} ({st.fmt_pct(100 * n / len(df))})", va="center", fontsize=8, color=st.INK)
    fig.tight_layout()
    return fig


def bmi_histogram(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(11, 3.4))
    bmi = df["BMXBMI"].dropna()
    ax.hist(bmi, bins=np.arange(10, bmi.max() + 0.5, 0.5), color=st.BLUE, edgecolor=st.SURFACE, linewidth=0.3)
    cuts = [18.5, 25.0, 30.0, 35.0, 40.0]
    for c in cuts:
        ax.axvline(c, color=st.INK_2, linewidth=0.8)
    xmax = 65
    ax.set_xlim(12, xmax)
    n_out = int((bmi > xmax).sum())
    if n_out:
        ax.text(0.995, 0.5, f"{n_out} participantes com IMC > {xmax}\nnão aparecem no gráfico", transform=ax.transAxes, ha="right", fontsize=7.5, color=st.INK_2)
    edges = [bmi.min(), *cuts, xmax]
    names = ["Insuf.", "Normal", "Sobrepeso", "Obes. I", "Obes. II", "Obesidade III"]
    for lo, hi, name in zip(edges, edges[1:], names):
        ax.text((lo + hi) / 2, 1.02, name, transform=ax.get_xaxis_transform(), ha="center", fontsize=8, color=st.INK_2)
    ax.set_xlabel("IMC (kg/m²) - faixas da OMS")
    ax.set_ylabel("Participantes")
    ax.yaxis.set_major_formatter(lambda v, _: st.fmt_int(v))
    ax.set_title("Distribuição do IMC medido (BMXBMI)", pad=20)
    st.clean_axes(ax, grid="y")
    fig.tight_layout()
    return fig


def target_by_cycle(df: pd.DataFrame):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.5, 1]})
    cycles = sorted(df["CYCLE"].unique())
    share = pd.crosstab(df["CYCLE"], df[TARGET6], normalize="index").reindex(columns=targets.LABELS_6) * 100
    bottom = np.zeros(len(cycles))
    x = np.arange(len(cycles))
    for lab in targets.LABELS_6:
        vals = share.loc[cycles, lab].values
        ax.bar(x, vals, bottom=bottom, width=0.62, color=st.CLASS6_COLORS[lab], edgecolor=st.SURFACE, linewidth=1.2, label=st.CLASS6_PT[lab])
        bottom += vals
    ax.set_xticks(x, cycles)
    ax.set_ylim(0, 100)
    ax.set_ylabel("% dos participantes")
    ax.set_title("Classes de IMC por ciclo do NHANES")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="center left", bbox_to_anchor=(1.0, 0.5))
    st.clean_axes(ax, grid="y")

    obesity = (df[TARGET3] == "Obesity").groupby(df["CYCLE"]).mean().loc[cycles] * 100
    ax2.plot(x, obesity.values, color=st.BLUE, linewidth=2, marker="o", markersize=6, markeredgecolor=st.SURFACE, markeredgewidth=1.5)
    for i in (0, len(x) - 1):
        ax2.annotate(st.fmt_pct(obesity.values[i]), (x[i], obesity.values[i]), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.5, color=st.INK)
    ax2.set_xticks(x, [c[:4] + "-\n" + c[5:] for c in cycles], fontsize=7.5)
    ax2.set_xlim(-0.5, len(x) - 0.5)
    ax2.set_ylim(0, 50)
    ax2.set_title("% com obesidade (IMC ≥ 30)")
    st.clean_axes(ax2, grid="y")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------------------------
# Valores ausentes
# ---------------------------------------------------------------------------------------------


def missingness_heatmap(miss: pd.DataFrame):
    """miss: linhas = variáveis, colunas = ciclos, valores = % de NaN (audit.missing_by_cycle)."""
    miss = miss[miss.max(axis=1) > 0.5].copy()
    miss = miss.loc[miss.mean(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(7.2, 0.24 * len(miss) + 1.6))
    im = ax.imshow(miss.values, aspect="auto", cmap=st.SEQ_CMAP, vmin=0, vmax=100)
    ax.set_xticks(range(miss.shape[1]), miss.columns, fontsize=8)
    ax.set_yticks(range(miss.shape[0]), miss.index, fontsize=8)
    ax.xaxis.tick_top()
    ax.grid(False)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for i in range(miss.shape[0]):  # rótulo só nas células extremas (>= 40%)
        for j in range(miss.shape[1]):
            v = miss.values[i, j]
            if v >= 40:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5, color=st.CELL_TEXT_STRONG if v >= st.CELL_STRONG_FROM else st.CELL_TEXT_WEAK)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("% ausente", color=st.INK_2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=8)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------------------------
# Distribuições das features
# ---------------------------------------------------------------------------------------------


def _hist_bins(s: pd.Series, hi: float) -> np.ndarray | int:
    vals = s[s <= hi]
    if vals.nunique() <= 30 and np.allclose(vals, vals.round()):  # contagens/escalas inteiras
        return np.arange(vals.min() - 0.5, vals.max() + 1.5, 1.0)
    return 30


def numeric_distributions(df: pd.DataFrame, book: dict, ncols: int = 5):
    names = features_of_kind(df, spec.KIND_NUMERIC)
    nrows = math.ceil(len(names) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 1.75 * nrows), squeeze=False)
    for ax, name in zip(axes.ravel(), names):
        s = df[name].dropna()
        hi = s.quantile(0.99)  # corta a cauda (1%) só para o gráfico ficar legível
        ax.hist(s[s <= hi], bins=_hist_bins(s, hi), color=st.BLUE, edgecolor=st.SURFACE, linewidth=0.3)
        _panel_header(ax, name, codebook.label_for(name, book))
        ax.set_yticks([])
        ax.tick_params(length=0, labelsize=7)
        st.clean_axes(ax, grid="x")
        zeros = (s == 0).mean()
        if zeros >= 0.2:
            ax.text(0.98, 0.93, f"zeros: {zeros:.0%}", transform=ax.transAxes, ha="right", va="top", fontsize=7, color=st.INK_2)
    _hide_unused(axes, len(names))
    fig.subplots_adjust(hspace=1.0, wspace=0.12)
    return fig


def _decoded_counts(df: pd.DataFrame, name: str, book: dict) -> tuple[list[str], pd.Index]:
    labels = codebook.value_labels(book.get(name))
    codes = sorted(df[name].dropna().unique())
    text = [st.shorten(labels.get(c, f"código {c:g}"), 24) for c in codes]
    return text, pd.Index(codes)


def categorical_grid(df: pd.DataFrame, book: dict, *, mode: str, ncols: int = 4):
    """mode='share': % de respostas por categoria.  mode='obesity_rate': % com obesidade dentro da categoria."""
    assert mode in ("share", "obesity_rate")
    names = features_of_kind(df, spec.KIND_BINARY, spec.KIND_ORDINAL, spec.KIND_CATEGORICAL)
    nrows = math.ceil(len(names) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.3 * ncols, 1.45 * nrows + 0.35 * nrows), squeeze=False)
    obese = (df[TARGET3] == "Obesity")
    overall = obese.mean() * 100
    for ax, name in zip(axes.ravel(), names):
        text, codes = _decoded_counts(df, name, book)
        s = df[name]
        n = s.value_counts().reindex(codes)
        if mode == "share":
            vals = n / n.sum() * 100
            xmax = 100
        else:
            vals = obese.groupby(s).mean().reindex(codes) * 100
            vals = vals.where(n >= 100)  # categorias com poucos casos não entram (taxa instável)
            xmax = max(60, np.nanmax(vals.values) * 1.1)
        y = np.arange(len(codes))
        ax.barh(y, vals.fillna(0).values, color=st.BLUE, height=0.62)
        ax.set_yticks(y, text, fontsize=7.5)
        ax.invert_yaxis()
        ax.set_xlim(0, xmax)
        ax.xaxis.set_major_locator(MaxNLocator(3, integer=True))
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        ax.tick_params(length=0, labelsize=7)
        st.clean_axes(ax, grid="x")
        if mode == "obesity_rate":
            ax.axvline(overall, color=st.INK_2, linewidth=0.9)
        _panel_header(ax, name, codebook.label_for(name, book), missing_pct=s.isna().mean() * 100)
    _hide_unused(axes, len(names))
    fig.subplots_adjust(hspace=1.0, wspace=0.95, top=0.97, bottom=0.05)
    if mode == "obesity_rate":
        fig.text(0.5, 0.005, f"linha vertical = taxa geral de obesidade ({st.fmt_pct(overall)}); categorias com menos de 100 casos omitidas", ha="center", fontsize=8, color=st.INK_2)
    return fig


# ---------------------------------------------------------------------------------------------
# Relação com o IMC / alvo
# ---------------------------------------------------------------------------------------------


def spearman_with_bmi(df: pd.DataFrame) -> pd.Series:
    """Spearman de cada feature numérica/ordinal com o IMC, ordenada por |rho| decrescente.

    Binárias ficam de fora de propósito: o CDC codifica 1=Sim, 2=Não, então o sinal de rho sairia
    invertido (Sim -> IMC maior apareceria como rho < 0). Elas aparecem em categorical_grid(mode='obesity_rate').
    """
    cols = features_of_kind(df, spec.KIND_NUMERIC, spec.KIND_ORDINAL)
    rho = df[cols].corrwith(df["BMXBMI"], method="spearman")
    return rho.reindex(rho.abs().sort_values(ascending=False).index)


def bmi_correlations(df: pd.DataFrame, book: dict, top: int = 25):
    rho = spearman_with_bmi(df).head(top)
    fig, ax = plt.subplots(figsize=(8.5, 0.27 * len(rho) + 1.3))
    y = np.arange(len(rho))
    ax.barh(y, rho.values, color=[st.RED if r > 0 else st.BLUE for r in rho.values], height=0.62)
    ax.set_yticks(y, [f"{n}  ·  {st.shorten(codebook.label_for(n, book), 38)}" for n in rho.index], fontsize=7.8)
    ax.invert_yaxis()
    ax.axvline(0, color=st.AXIS, linewidth=0.8)
    lim = max(0.1, rho.abs().max() * 1.15)
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("Correlação de Spearman (ρ) com o IMC")
    ax.set_title(f"As {top} features numéricas/ordinais mais associadas ao IMC")
    ax.legend(handles=[Patch(color=st.RED, label="ρ > 0: IMC maior quando o valor/código sobe"), Patch(color=st.BLUE, label="ρ < 0: IMC menor quando o valor/código sobe")], loc="upper center", bbox_to_anchor=(0.4, -0.09), ncol=1)
    st.clean_axes(ax, grid="x")
    fig.tight_layout()
    return fig


def numeric_by_class(df: pd.DataFrame, book: dict, top: int = 12, ncols: int = 4):
    """Boxplots por classe de IMC das `top` features numéricas mais correlacionadas (|rho|) com o IMC."""
    numeric = set(features_of_kind(df, spec.KIND_NUMERIC))
    names = [n for n in spearman_with_bmi(df).index if n in numeric][:top]
    nrows = math.ceil(len(names) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.0 * ncols, 2.2 * nrows), squeeze=False)
    for ax, name in zip(axes.ravel(), names):
        data = [df.loc[df[TARGET6] == lab, name].dropna().values for lab in targets.LABELS_6]
        bp = ax.boxplot(data, whis=(5, 95), showfliers=False, patch_artist=True, widths=0.62,
                        medianprops={"color": st.INK, "linewidth": 1.4},
                        whiskerprops={"color": st.INK_2, "linewidth": 0.8}, capprops={"color": st.INK_2, "linewidth": 0.8},
                        boxprops={"edgecolor": st.INK_2, "linewidth": 0.8})
        for patch, lab in zip(bp["boxes"], targets.LABELS_6):
            patch.set_facecolor(st.CLASS6_COLORS[lab])
        for median in bp["medians"]:  # halo na cor do fundo: a mediana aparece em caixas claras e escuras
            median.set_path_effects([pe.withStroke(linewidth=3.2, foreground=st.SURFACE)])
        ax.set_xticks(range(1, 7), _SHORT6, fontsize=6.8, rotation=45)
        ax.tick_params(length=0, labelsize=7)
        st.clean_axes(ax, grid="y")
        _panel_header(ax, name, codebook.label_for(name, book))
    _hide_unused(axes, len(names))
    fig.subplots_adjust(hspace=1.0, wspace=0.28)
    return fig


def correlation_heatmap(df: pd.DataFrame):
    names = ["BMXBMI", *features_of_kind(df, spec.KIND_NUMERIC)]
    corr = df[names].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(10, 8.6))
    im = ax.imshow(corr.values, cmap=st.DIV_CMAP, vmin=-1, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=7.5)
    ax.set_yticks(range(len(names)), names, fontsize=7.5)
    ax.grid(False)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("Spearman (ρ)", color=st.INK_2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=8)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------------------------
# Experimentos (validação cruzada e teste)
# ---------------------------------------------------------------------------------------------


def score_boxplot(
    per_fold: pd.DataFrame,
    *,
    group: str,
    metric: str,
    order: list[str],
    labels: dict[str, str] | None = None,
    highlight: str | None = None,
    title: str = "",
    ylabel: str = "",
    rotate: bool = False,
):
    """Boxplot (seaborn) de uma métrica por grupo, com os folds como pontos.

    `rotate=True` (muitos grupos): rótulos de uma linha girados 90° e caixas mais estreitas.

    Serve aos dois usos: configurações de um modelo (intra-modelo) e melhor configuração de cada modelo
    (inter-modelo). `highlight` pinta um grupo (a maior média) de azul; os outros ficam neutros.
    `overlay` marca um valor extra por grupo (o resultado no teste) com um losango.
    """
    import seaborn as sns  # dependência da modelagem (extra "modeling"); o relatório de exploração não precisa dela

    labels = labels or {}
    colors = {g: st.BLUE if g == highlight else st.INK_2 for g in order}
    fig, ax = plt.subplots(figsize=(max(3.4, (0.3 if rotate else 0.72) * len(order) + 1.3), 3.6))
    common = {"data": per_fold, "x": group, "y": metric, "order": order, "hue": group, "hue_order": order,
              "palette": colors, "legend": False, "ax": ax}
    sns.boxplot(**common, fill=False, width=0.55, linewidth=1.1, showfliers=False)
    sns.stripplot(**common, size=3.4, jitter=0.12, alpha=0.85, zorder=3)

    if highlight is not None:
        ax.legend(handles=[Patch(facecolor="none", edgecolor=st.BLUE, label="maior média")], loc="best", handlelength=1.2)

    ax.set_xticks(range(len(order)), [labels.get(g, g) for g in order], fontsize=7 if rotate else 7.5, rotation=90 if rotate else 0)
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)
    ax.yaxis.set_major_locator(MaxNLocator(6))
    if title:
        ax.set_title(title)
    st.clean_axes(ax, grid="y")
    fig.tight_layout()
    return fig


def confusion_matrices(matrices: dict[str, np.ndarray], class_labels: list[str], ncols: int = 4):
    """Uma matriz de confusão por modelo, em % de cada classe real (linhas somam 100%).

    `matrices`: rótulo do modelo -> matriz k×k de contagens (linhas = classe real, colunas = prevista).
    """
    n = len(matrices)
    k = len(class_labels)
    ncols = min(ncols if k <= 4 else 3, n)  # com 6 classes, painéis maiores e menos por linha
    nrows = math.ceil(n / ncols)
    side = 2.55 if k <= 3 else 0.62 * k + 0.6
    cell_font = 8 if k <= 4 else 6.8
    fig, axes = plt.subplots(nrows, ncols, figsize=(side * ncols + 0.4, side * nrows + 0.3), squeeze=False)
    for idx, (ax, (name, counts)) in enumerate(zip(axes.ravel(), matrices.items())):
        pct = 100 * counts / counts.sum(axis=1, keepdims=True)
        ax.imshow(pct, cmap=st.SEQ_CMAP, vmin=0, vmax=100)
        for i in range(k):
            for j in range(k):
                color = st.CELL_TEXT_STRONG if pct[i, j] >= st.CELL_STRONG_FROM else st.CELL_TEXT_WEAK
                ax.text(j, i, f"{pct[i, j]:.0f}%", ha="center", va="center", fontsize=cell_font, color=color)
        ax.set_title(name)
        ax.grid(False)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        first_col, last_row = idx % ncols == 0, idx >= n - ncols
        ax.set_yticks(range(k), class_labels if first_col else [""] * k, fontsize=7.5)
        ax.set_xticks(range(k), class_labels if last_row else [""] * k, fontsize=7.5, rotation=30, ha="right")
        if first_col:
            ax.set_ylabel("real")
        if last_row:
            ax.set_xlabel("previsto")
    _hide_unused(axes, n)
    fig.tight_layout()
    return fig


def score_bars(table: pd.DataFrame, *, metric: str, label_col: str = "label", xlabel: str = ""):
    """Barras horizontais com o valor de cada modelo, do melhor (em cima) para o pior; o melhor em azul."""
    table = table.sort_values(metric, ascending=True, ignore_index=True)
    fig, ax = plt.subplots(figsize=(5.2, 0.42 * len(table) + 0.9))
    best = table[metric].idxmax()
    colors = [st.BLUE if i == best else st.INK_2 for i in range(len(table))]
    ax.barh(range(len(table)), table[metric], color=colors, height=0.6)
    for i, value in enumerate(table[metric]):
        ax.text(value + 0.005, i, f"{value:.3f}".replace(".", ","), va="center", fontsize=7.5, color=st.INK_2)
    ax.set_yticks(range(len(table)), table[label_col])
    ax.set_xlim(0, table[metric].max() * 1.12)
    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    st.clean_axes(ax, grid="x")
    fig.tight_layout()
    return fig


def shap_importance(table: pd.DataFrame, labels: dict[str, str], *, title: str = "", xlabel: str = "", top: int = 20):
    """Importância SHAP de um modelo: média de |SHAP| por variável, empilhada pelas 3 classes (cores das classes).

    `table`: colunas feature, class, mean_abs_shap, rank (saída de `evaluation.explain.importance`). Mostra as `top`
    variáveis mais importantes, a maior em cima; `labels` dá o rótulo legível de cada variável.
    """
    table = table[table["rank"] <= top]
    wide = table.pivot(index="feature", columns="class", values="mean_abs_shap")
    wide = wide.loc[table.drop_duplicates("feature").sort_values("rank", ascending=False)["feature"]]
    classes = [c for c in targets.LABELS_3 if c in wide.columns]
    fig, ax = plt.subplots(figsize=(7.4, 0.3 * len(wide) + 1.5))
    left = np.zeros(len(wide))
    for c in classes:
        ax.barh(range(len(wide)), wide[c], left=left, height=0.66, color=st.CLASS3_COLORS[c],
                edgecolor=st.SURFACE, linewidth=0.8, label=st.CLASS3_PT[c])
        left += wide[c].to_numpy()
    ax.set_yticks(range(len(wide)), [f"{n}  ·  {st.shorten(labels.get(n, ''), 36)}" for n in wide.index], fontsize=7.6)
    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    if title:
        ax.set_title(title, loc="left")
    ax.legend(loc="lower right", title="classe")
    st.clean_axes(ax, grid="x")
    fig.tight_layout()
    return fig


def shap_imc_direction(values: pd.DataFrame, labels: dict[str, str], *, top: int = 20, title: str = ""):
    """SHAP por pessoa na direção do IMC (seaborn): eixo x = valor de SHAP (positivo = empurra para IMC maior),
    eixo y = variáveis (as `top` de maior média de |SHAP|, a maior em cima). Cada ponto é uma pessoa do teste, colorida
    pelo VALOR DA PRÓPRIA VARIÁVEL nela: frio = baixo, quente = alto; cinza = sem valor ou variável sem ordem.
    Frio à esquerda e quente à direita = a variável se relaciona DIRETAMENTE com o IMC; o contrário, inversamente.

    `values`: colunas feature, shap_imc e color (0..1 ou NaN; veja `evaluation.explain.color_values`).
    """
    import seaborn as sns
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    from obesity.evaluation.explain import top_features

    order = top_features(values, top)
    data = values[values["feature"].isin(order)]
    fig, ax = plt.subplots(figsize=(8.0, 0.32 * len(order) + 1.3))
    ax.axvline(0, color=st.AXIS, linewidth=0.9, zorder=1)
    common = {"x": "shap_imc", "y": "feature", "order": order, "size": 2.3, "jitter": 0.3, "linewidth": 0, "ax": ax}
    gray = data[data["color"].isna()]
    if not gray.empty:
        sns.stripplot(data=gray, color=st.AXIS, alpha=0.7, zorder=2, **common)
    colored = data[data["color"].notna()]
    sns.stripplot(data=colored, hue="color", palette=st.VALUE_CMAP, hue_norm=(0, 1), legend=False, alpha=0.85, zorder=3, **common)

    bar = fig.colorbar(ScalarMappable(Normalize(0, 1), st.VALUE_CMAP), ax=ax, ticks=[0, 1], fraction=0.025, pad=0.015, aspect=40)
    bar.ax.set_yticklabels(["baixo", "alto"])
    bar.set_label("valor da variável", color=st.INK_2)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=7.5)

    ax.set_yticks(range(len(order)), [f"{n}  ·  {st.shorten(labels.get(n, ''), 34)}" for n in order], fontsize=7.6)
    ax.set_ylabel("")
    ax.set_xlabel("←  IMC menor        SHAP        IMC maior  →")
    ax.xaxis.set_major_locator(MaxNLocator(7))
    if title:
        ax.set_title(title)
    st.clean_axes(ax, grid="x")
    fig.tight_layout()
    return fig


def shap_by_category(panels: list[tuple[str, pd.DataFrame, list[str]]], labels: dict[str, str], *, title: str = "",
                     ncols: int = 2):
    """SHAP na direção do IMC separado por categoria (seaborn), um painel por variável: cada ponto é uma pessoa e o
    traço marca a média da categoria. Mostra o padrão das variáveis que ficam cinza no gráfico principal (sem ordem
    natural ou com ausentes). Eixo x compartilhado entre os painéis.

    `panels`: saída de `evaluation.explain.category_panels`.
    """
    import seaborn as sns

    n = len(panels)
    ncols = min(ncols, n)
    nrows = math.ceil(n / ncols)
    rows_h = [max(len(panels[i][2]) for i in range(r * ncols, min((r + 1) * ncols, n))) + 1.6 for r in range(nrows)]
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.6 * ncols, 0.27 * sum(rows_h) + 0.6), sharex=True, squeeze=False,
                             gridspec_kw={"height_ratios": rows_h})
    for ax, (name, data, order) in zip(axes.ravel(), panels):
        ax.axvline(0, color=st.AXIS, linewidth=0.9, zorder=1)
        sns.stripplot(data=data, x="shap_imc", y="category", order=order, color=st.BLUE, size=2.2, jitter=0.25,
                      alpha=0.55, linewidth=0, ax=ax, zorder=2)
        means = data.groupby("category")["shap_imc"].mean()
        ys = [i for i, c in enumerate(order) if c in means.index]
        ax.scatter([means[order[i]] for i in ys], ys, marker="|", s=260, linewidths=2.2, color=st.INK, zorder=3)
        ax.set_title(f"{name}  ·  {st.shorten(labels.get(name, ''), 40)}", fontsize=8.5)
        ax.set_ylabel("")
        ax.set_xlabel("")
        ax.tick_params(axis="y", labelsize=7.5)
        st.clean_axes(ax, grid="x")
    _hide_unused(axes, n)
    for ax in axes[-1]:
        ax.set_xlabel("←  IMC menor        SHAP        IMC maior  →")
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=9.5, fontweight="bold", color=st.INK)
    fig.tight_layout()
    return fig
