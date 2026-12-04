"""Testes estatísticos sobre os resultados por fold (pareados: todos os modelos usam os MESMOS folds).

  - Friedman: há diferença entre as configurações (ou modelos) como um todo? Funciona com 3+ grupos.
  - Wilcoxon pareado (bilateral, exato): compara dois grupos fold a fold. p-valores corrigidos por Holm.

LIMITE IMPORTANTE: com 5 folds, o Wilcoxon bilateral exato tem p mínimo de 2/2^5 = 0,0625. Nenhuma
comparação par a par atinge 0,05, por maior que seja a diferença; o Friedman (que junta todos os grupos) pode.

No teste (uma avaliação só por modelo) não há folds: `mcnemar_pairs` aplica o teste de McNemar exato (binomial nos
discordantes), pareado pelas mesmas pessoas. Entre as pessoas em que só um dos dois modelos acertou, o acerto se divide
50/50? É o teste clássico para dois classificadores no mesmo conjunto de teste (Dietterich, 1998). Ele compara ACERTOS
(acurácia), não o F1.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from obesity.evaluation.metrics import PRIMARY_METRIC


def holm(p_values) -> np.ndarray:
    """Correção de Holm-Bonferroni (controla o erro familiar). NaN fica NaN."""
    p = np.asarray(p_values, dtype=float)
    adjusted = np.full_like(p, np.nan)
    valid = np.flatnonzero(~np.isnan(p))
    order = valid[np.argsort(p[valid])]
    m = len(order)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(running, 1.0)
    return adjusted


def _wide(per_fold: pd.DataFrame, group: str, metric: str) -> pd.DataFrame:
    """Folds nas linhas, grupos nas colunas (só folds presentes em todos os grupos)."""
    return per_fold.pivot_table(index="fold", columns=group, values=metric, sort=False).dropna()


def _wilcoxon(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    if np.allclose(a, b):
        return np.nan, 1.0  # diferenças todas nulas: não há o que testar
    res = stats.wilcoxon(a, b, alternative="two-sided", method="exact" if len(a) <= 50 else "auto")
    return float(res.statistic), float(res.pvalue)


def friedman(per_fold: pd.DataFrame, group: str, metric: str = PRIMARY_METRIC) -> dict:
    wide = _wide(per_fold, group, metric)
    if wide.shape[1] < 3:
        return {"groups": wide.shape[1], "folds": len(wide), "statistic": np.nan, "p_value": np.nan}
    res = stats.friedmanchisquare(*[wide[c].to_numpy() for c in wide.columns])
    return {"groups": wide.shape[1], "folds": len(wide), "statistic": float(res.statistic), "p_value": float(res.pvalue)}


def wilcoxon_pairs(per_fold: pd.DataFrame, group: str, pairs, metric: str = PRIMARY_METRIC) -> pd.DataFrame:
    """Wilcoxon pareado por fold para cada par (a, b); `mean_diff` = média de a − b. Holm sobre todos os pares."""
    wide = _wide(per_fold, group, metric)
    rows = []
    for a, b in pairs:
        stat, p = _wilcoxon(wide[a].to_numpy(), wide[b].to_numpy())
        rows.append({"a": a, "b": b, "mean_diff": float((wide[a] - wide[b]).mean()), "wins_a": int((wide[a] > wide[b]).sum()),
                     "folds": len(wide), "statistic": stat, "p_value": p})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = holm(out["p_value"])
    return out


def best_vs_rest(per_fold: pd.DataFrame, group: str, metric: str = PRIMARY_METRIC) -> pd.DataFrame:
    """Melhor grupo (maior média de `metric`) contra cada um dos outros."""
    means = per_fold.groupby(group, sort=False)[metric].mean()
    best = means.idxmax()
    return wilcoxon_pairs(per_fold, group, [(best, other) for other in means.index if other != best], metric)


def all_pairs(per_fold: pd.DataFrame, group: str, metric: str = PRIMARY_METRIC) -> pd.DataFrame:
    """Todos os pares, ordenados da maior para a menor média de `metric`."""
    order = per_fold.groupby(group, sort=False)[metric].mean().sort_values(ascending=False).index
    return wilcoxon_pairs(per_fold, group, list(combinations(order, 2)), metric)


def _aligned_predictions(predictions: dict[str, pd.DataFrame]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Ordena todas as predições por SEQN e confere que são das mesmas pessoas. Devolve (y_true, modelo -> y_pred)."""
    names = list(predictions)
    base = predictions[names[0]].sort_values("SEQN", ignore_index=True)
    preds = {}
    for name in names:
        p = predictions[name].sort_values("SEQN", ignore_index=True)
        if not np.array_equal(p["SEQN"].to_numpy(), base["SEQN"].to_numpy()):
            raise ValueError(f"{name} não foi avaliado nas mesmas pessoas do teste")
        preds[name] = p["y_pred"].to_numpy()
    return base["y_true"].to_numpy(), preds


def mcnemar_pairs(predictions: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """McNemar exato para cada par de modelos; Holm sobre todos os pares.

    `only_a` = pessoas que só `a` acertou; `only_b` = só `b`. p bilateral da binomial(only_a, only_a + only_b, 1/2).
    """
    y_true, preds = _aligned_predictions(predictions)
    correct = {name: pred == y_true for name, pred in preds.items()}
    rows = []
    for a, b in combinations(preds, 2):
        only_a = int((correct[a] & ~correct[b]).sum())
        only_b = int((~correct[a] & correct[b]).sum())
        n = only_a + only_b
        p = float(stats.binomtest(only_a, n, 0.5).pvalue) if n else 1.0
        rows.append({"a": a, "b": b, "accuracy_a": float(correct[a].mean()), "accuracy_b": float(correct[b].mean()),
                     "only_a": only_a, "only_b": only_b, "p_value": p})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_value"])
    return out
