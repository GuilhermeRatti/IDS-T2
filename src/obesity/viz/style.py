"""Identidade visual dos gráficos (temas claro e escuro) e utilitários comuns.

Paleta e regras seguem o método do skill `dataviz`. Cada tema tem a sua própria rampa, validada com
`validate_palette.py --ordinal` contra a superfície do tema (claro: #ffffff; escuro: #191919):
  - Classes de IMC são ORDENADAS -> uma rampa azul de uma matiz só. No tema claro, mais escuro = IMC
    maior; no escuro a âncora inverte (mais claro = IMC maior), como manda o método. Peso insuficiente,
    que está do outro lado da escala e é só ~1,6% dos casos, fica em cinza (fora da rampa).
  - Série única -> um azul só. Polaridade (correlação) -> divergente azul <-> vermelho, meio cinza.
  - A cor segue a entidade: a mesma classe tem a mesma cor em TODOS os gráficos de um tema.

Uso: `with use_theme("dark"): fig = plots.target_distribution(df)`. Dentro do bloco, os atributos
deste módulo (INK, BLUE, CLASS6_COLORS, SEQ_CMAP...) valem para o tema ativo; ao sair, o tema anterior
é restaurado. As funções de plots.py leem esses atributos NA HORA da chamada (`st.INK`), então o mesmo
código gera as duas versões.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # sem janela: só gera arquivos
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from obesity.data import targets  # noqa: E402


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str  # fundo do gráfico (= fundo do cartão no relatório)
    ink: str  # texto principal
    ink_2: str  # texto secundário (eixos, legendas)
    grid: str  # grade (hairline)
    axis: str  # linha de base / eixos
    blue: str  # série única / ênfase
    red: str  # polo positivo da correlação
    ramp5: tuple[str, ...]  # rampa ordinal Normal -> Obesidade III (validada)
    gray_class: str  # peso insuficiente
    seq_colors: tuple[str, ...]  # sequencial (mapa de ausentes), "pouco" -> "muito"
    div_mid: str  # meio neutro do divergente
    cell_text_weak: str  # texto sobre célula de baixo valor
    cell_text_strong: str  # texto sobre célula de valor alto
    cell_strong_from: float  # a partir de quantos % usa cell_text_strong


THEMES: dict[str, Theme] = {
    "light": Theme(
        name="light",
        surface="#ffffff", ink="#191919", ink_2="#666666", grid="#e7e7e7", axis="#c2c2c2",
        blue="#257de0", red="#ec4647",
        ramp5=("#84b9f3", "#519ced", "#2370cd", "#1757ac", "#0e3d7e"),  # claro -> escuro
        gray_class="#a6a6a6",
        seq_colors=("#eaf3fe", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"),
        div_mid="#efefef",
        cell_text_weak="#191919", cell_text_strong="#ffffff", cell_strong_from=60,
    ),
    "dark": Theme(
        name="dark",
        surface="#191919", ink="#efefef", ink_2="#9c9c9c", grid="#303030", axis="#474747",
        blue="#338ced", red="#eb6263",
        ramp5=("#1757ac", "#2370cd", "#519ced", "#84b9f3", "#b6d5f8"),  # escuro -> claro (âncora invertida)
        gray_class="#707070",
        seq_colors=("#222c38", "#1757ac", "#338ced", "#84b9f3", "#cce3fd"),
        div_mid="#383838",
        cell_text_weak="#efefef", cell_text_strong="#0b0b0b", cell_strong_from=55,
    ),
}

CLASS6_PT = {
    "Insufficient_Weight": "Peso insuficiente",
    "Normal_Weight": "Peso normal",
    "Overweight": "Sobrepeso",
    "Obesity_I": "Obesidade I",
    "Obesity_II": "Obesidade II",
    "Obesity_III": "Obesidade III",
}
CLASS3_PT = {"Normal_or_Under": "Normal ou abaixo", "Overweight": "Sobrepeso", "Obesity": "Obesidade"}

# --- Tema ativo (preenchido por _activate) -----------------------------------------------------
THEME_NAME = "light"
SURFACE = INK = INK_2 = GRID = AXIS = BLUE = RED = GRAY_CLASS = ""
RAMP5: tuple[str, ...] = ()
CLASS6_COLORS: dict[str, str] = {}
CLASS3_COLORS: dict[str, str] = {}
SEQ_CMAP = DIV_CMAP = VALUE_CMAP = None
CELL_TEXT_WEAK = CELL_TEXT_STRONG = ""
CELL_STRONG_FROM = 0.0


def _activate(theme: Theme) -> None:
    g = globals()
    g.update(
        THEME_NAME=theme.name, SURFACE=theme.surface, INK=theme.ink, INK_2=theme.ink_2, GRID=theme.grid,
        AXIS=theme.axis, BLUE=theme.blue, RED=theme.red, RAMP5=theme.ramp5, GRAY_CLASS=theme.gray_class,
        CELL_TEXT_WEAK=theme.cell_text_weak, CELL_TEXT_STRONG=theme.cell_text_strong,
        CELL_STRONG_FROM=theme.cell_strong_from,
    )
    r = theme.ramp5
    g["CLASS6_COLORS"] = dict(zip(targets.LABELS_6, [theme.gray_class, *r]))
    g["CLASS3_COLORS"] = dict(zip(targets.LABELS_3, [r[0], r[2], r[4]]))
    g["SEQ_CMAP"] = LinearSegmentedColormap.from_list(f"seq_blue_{theme.name}", list(theme.seq_colors))
    g["DIV_CMAP"] = LinearSegmentedColormap.from_list(f"div_blue_red_{theme.name}", [theme.blue, theme.div_mid, theme.red])
    # Valor baixo -> alto (frio -> quente) SEM meio claro: o meio da escala (valores medianos) precisa continuar visível
    # sobre a superfície dos dois temas. Só interpola o azul e o vermelho do tema (nenhuma cor nova).
    g["VALUE_CMAP"] = LinearSegmentedColormap.from_list(f"value_blue_red_{theme.name}", [theme.blue, theme.red])
    plt.rcParams.update(
        {
            "figure.facecolor": theme.surface,
            "axes.facecolor": theme.surface,
            "savefig.facecolor": theme.surface,
            "font.family": "sans-serif",
            "font.size": 9,
            "text.color": theme.ink,
            "axes.labelcolor": theme.ink_2,
            "axes.edgecolor": theme.axis,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.grid": True,
            "grid.color": theme.grid,
            "grid.linewidth": 0.7,
            "grid.linestyle": "-",  # grade sólida e discreta (nada de tracejado)
            "axes.axisbelow": True,
            "xtick.color": theme.ink_2,
            "ytick.color": theme.ink_2,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "legend.labelcolor": theme.ink,
            "figure.dpi": 110,
        }
    )


def apply_style(name: str = "light") -> None:
    """Ativa um tema até alguém ativar outro. Prefira `use_theme` (restaura o anterior ao sair)."""
    _activate(THEMES[name])


@contextmanager
def use_theme(name: str):
    previous = THEME_NAME
    _activate(THEMES[name])
    try:
        yield
    finally:
        _activate(THEMES[previous])


_activate(THEMES["light"])


def clean_axes(ax, *, grid: str = "both") -> None:
    ax.grid(False)
    if grid in ("x", "both"):
        ax.xaxis.grid(True)
    if grid in ("y", "both"):
        ax.yaxis.grid(True)
    ax.tick_params(length=0)


def save_fig(fig, path: Path, dpi: int = 130) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def fmt_int(n: float) -> str:
    """12345 -> '12.345' (padrão brasileiro)."""
    return f"{int(round(n)):,}".replace(",", ".")


def fmt_pct(x: float, digits: int = 1) -> str:
    return f"{x:.{digits}f}%".replace(".", ",")


def shorten(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"
