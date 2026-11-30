"""Métricas del 5.2: accuracy, Macro F1, F1 por clase, IC bootstrap, McNemar, kappa (Cohen, ponderado
lineal, Fleiss) y matrices de confusión en PNG."""
import numpy as np

SEED = 20261030
ORDINAL = {"NEG": 0, "NEU": 1, "POS": 2}


def scores(gold, pred, labels):
    from sklearn.metrics import accuracy_score, f1_score
    f1c = f1_score(gold, pred, labels=labels, average=None, zero_division=0)
    return {"accuracy": accuracy_score(gold, pred),
            "macro_f1": f1_score(gold, pred, labels=labels, average="macro", zero_division=0),
            **{f"f1_{l}": v for l, v in zip(labels, f1c)}}


def bootstrap_ci(gold, pred, labels, n_boot=1000, seed=SEED):
    """IC 95 % percentil remuestreando ítems. Devuelve {métrica: (lo, hi)} para accuracy y macro_f1."""
    from sklearn.metrics import f1_score
    g, p = np.asarray(gold), np.asarray(pred)
    rng = np.random.default_rng(seed)
    acc, mf1 = [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(g), len(g))
        acc.append(np.mean(g[i] == p[i]))
        mf1.append(f1_score(g[i], p[i], labels=labels, average="macro", zero_division=0))
    q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))  # noqa: E731
    return {"accuracy": q(acc), "macro_f1": q(mf1)}


def kappa_ci(a, b, n_boot=1000, seed=SEED, weights=None, ordinal=False):
    """Estima el intervalo de kappa remuestreando pares de etiquetas del mismo ítem."""
    from sklearn.metrics import cohen_kappa_score
    a, b = np.asarray(a), np.asarray(b)
    if ordinal:
        a, b = np.array([ORDINAL[x] for x in a]), np.array([ORDINAL[x] for x in b])
    k = cohen_kappa_score(a, b, weights=weights)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(a), len(a))
        bs.append(cohen_kappa_score(a[i], b[i], weights=weights))
    bs = np.array(bs, dtype=float)
    bs = bs[~np.isnan(bs)]
    return float(k), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def mcnemar(gold, pred_a, pred_b):
    """McNemar sobre aciertos pareados. Exacto (binomial) si hay < 25 discordantes; si no, chi² con corrección."""
    from statsmodels.stats.contingency_tables import mcnemar as _m
    g, a, b = map(np.asarray, (gold, pred_a, pred_b))
    ca, cb = a == g, b == g
    t = [[int(np.sum(ca & cb)), int(np.sum(ca & ~cb))], [int(np.sum(~ca & cb)), int(np.sum(~ca & ~cb))]]
    disc = t[0][1] + t[1][0]
    r = _m(t, exact=disc < 25, correction=True)
    return {"solo_A_acierta": t[0][1], "solo_B_acierta": t[1][0], "ambos": t[0][0], "ninguno": t[1][1],
            "estadistico": float(r.statistic), "p_valor": float(r.pvalue), "exacto": disc < 25}


def fleiss(label_matrix, categories):
    """label_matrix: lista de ítems, cada uno con la lista de etiquetas de los evaluadores (aquí, 3 pasadas)."""
    from statsmodels.stats.inter_rater import fleiss_kappa
    table = np.array([[row.count(c) for c in categories] for row in label_matrix])
    return float(fleiss_kappa(table, method="fleiss"))


def confusion_png(gold, pred, labels, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(gold, pred, labels=labels)
    rown = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(1.1 * len(labels) + 2.2, 1.0 * len(labels) + 1.8))
    ax.imshow(rown, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]}\n{rown[i, j] * 100:.0f} %", ha="center", va="center", fontsize=8,
                    color="white" if rown[i, j] > 0.55 else "#1a1a1a")
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(len(labels)), labels, fontsize=9)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Referencia")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
