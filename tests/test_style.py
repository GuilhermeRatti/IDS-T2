import matplotlib.pyplot as plt

from obesity.data import targets
from obesity.viz import report
from obesity.viz import style as st


def test_each_theme_colors_every_class():
    for name in st.THEMES:
        with st.use_theme(name):
            assert set(st.CLASS6_COLORS) == set(targets.LABELS_6)
            assert set(st.CLASS3_COLORS) == set(targets.LABELS_3)
            # as 5 classes da rampa (Normal -> Obesidade III) têm cores distintas entre si
            assert len({st.CLASS6_COLORS[l] for l in targets.LABELS_6[1:]}) == 5


def test_use_theme_switches_and_restores():
    before = st.THEME_NAME
    with st.use_theme("dark"):
        assert st.THEME_NAME == "dark" and st.SURFACE == st.THEMES["dark"].surface
        with st.use_theme("light"):
            assert st.SURFACE == st.THEMES["light"].surface
        assert st.SURFACE == st.THEMES["dark"].surface  # restaura o tema externo
    assert st.THEME_NAME == before


def test_themes_differ_where_it_matters():
    light, dark = st.THEMES["light"], st.THEMES["dark"]
    assert light.surface != dark.surface and light.ink != dark.ink
    assert light.ramp5 != dark.ramp5  # a rampa é reajustada por tema, não só invertida


def test_figure_is_embedded_once_per_theme(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "FIGURES_DIR", tmp_path)
    html = report._figure(lambda: plt.figure(figsize=(1, 1)), "demo", "texto alternativo", "legenda")
    assert html.count('class="fig-light"') == 1 and html.count('class="fig-dark"') == 1
    assert (tmp_path / "light" / "demo.png").exists() and (tmp_path / "dark" / "demo.png").exists()


def test_css_hides_the_inactive_theme_figure():
    # `.card img {display:block}` tem especificidade maior que `.fig-light`: o seletor precisa ser `.card img.fig-*`
    assert ".card img.fig-light { display:none; }" in report._CSS
    assert '[data-theme="light"] .card img.fig-dark { display:none; }' in report._CSS
