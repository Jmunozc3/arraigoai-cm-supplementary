"""5.3 (1): validación en RAVDESS (vídeo sin audio, modalidad 02, 24 actores, frase 01, repetición 01 = 360 clips).

Entrada: results/5_3/raw/ravdess/{faces_<det>.csv, emb_<det>_<modelo>.npy} (generados en Colab por run_5_3_faces.py)
Salida (results/5_3/):
  ravdess_emocion.csv            accuracy, F1 macro y recall por clase, por fotograma y por clip, con IC 95 %
                                  (bootstrap por actor, 1000 réplicas); calm excluido (principal) y calm→neutral
  matriz_confusion_ravdess.png   detector retinaface, por clip, calm excluido
  ravdess_verificacion.csv       EER, AUC, TAR a FAR 1 % y 0,1 %, TAR/FAR con el umbral por defecto de DeepFace
  ravdess_verificacion_roc.png
  umbral_elegido.json            umbral fijado para el E2 (regla escrita abajo, antes de mirar la TV)

Protocolo de verificación (imita el filtro del E2): por actor, 3 referencias = fotograma central de los clips
neutral, calm normal y calm intenso (expresión neutra, como las fotos de referencia que elige el investigador).
Sondas = fotogramas a 1 fps de los otros 12 clips (emociones). Puntuación = distancia coseno mínima a las 3
referencias. Genuino: sonda del mismo actor; impostor: sonda de cada uno de los otros 23 actores.
Regla del umbral (fijada a priori): para cada detector × modelo, el umbral con FAR = 1 % en este protocolo.
Configuración recomendada: la de mayor TAR a FAR 1 %; empate (±0,5 pp) → la más barata en GPU.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, roc_curve  # noqa: E402

sys.path.insert(0, "src")
RAW = Path("results/5_3/raw/ravdess")
OUT = Path("results/5_3")
MODELOS = ["VGG-Face", "Facenet512", "ArcFace"]
DETECTORES = ["opencv", "retinaface"]
EMO7 = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
MAP = {"neutral": "neutral", "calm": "calm", "happy": "happy", "sad": "sad", "angry": "angry",
       "fearful": "fear", "disgust": "disgust", "surprised": "surprise"}
UMBRAL_DEEPFACE = {"VGG-Face": 0.68, "Facenet512": 0.30, "ArcFace": 0.68}  # deepface/config/threshold.py, 0.0.105
B, SEMILLA = 1000, 20261115


def cargar(det):
    f = pd.read_csv(RAW / f"faces_{det}.csv")
    f = f[f["face_idx"] >= 0].copy()
    # RAVDESS tiene un actor por clip. Si hay varias detecciones, nos quedamos con la cara más grande.
    f["area"] = f["w"] * f["h"]
    f = f.sort_values("area", ascending=False).drop_duplicates("archivo").sort_index()
    f["verdad"] = f["emocion"].map(MAP)
    return f


def metricas(df, pred_col, labels):
    y, p = df["verdad"], df[pred_col]
    r = {"n": len(df), "accuracy": float((y == p).mean()),
         "f1_macro": float(f1_score(y, p, labels=labels, average="macro", zero_division=0))}
    for e in labels:
        m = y == e
        r[f"recall_{e}"] = float((p[m] == e).mean()) if m.any() else np.nan
    return r


def boot_actor(df, pred_col, labels, rng):
    actores = df["actor"].unique()
    grupos = {a: g for a, g in df.groupby("actor")}
    acc, f1 = [], []
    for _ in range(B):
        s = pd.concat([grupos[a] for a in rng.choice(actores, len(actores), replace=True)])
        m = metricas(s, pred_col, labels)
        acc.append(m["accuracy"]); f1.append(m["f1_macro"])
    return np.percentile(acc, [2.5, 97.5]), np.percentile(f1, [2.5, 97.5])


def por_clip(f):
    """Voto por clip: media de las probabilidades de sus fotogramas a 1 fps (y el central si cae en otro)."""
    cols = [f"emo_{e}" for e in EMO7]
    g = f.groupby("clip").agg({**{c: "mean" for c in cols}, "actor": "first", "verdad": "first"})
    g["pred"] = g[cols].idxmax(axis=1).str.removeprefix("emo_")
    return g.reset_index()


def emocion():
    rng = np.random.default_rng(SEMILLA)
    filas, mats = [], {}
    for det in DETECTORES:
        f = cargar(det)
        f["pred"] = f["emo_dominante"]
        for unidad, d in [("fotograma_1fps", f[f["es_1fps"]]), ("fotograma_central", f[f["es_central"]]),
                          ("clip_media_prob", por_clip(f))]:
            for variante in ["calm_excluido", "calm_como_neutral"]:
                dd = d.copy()
                if variante == "calm_excluido":
                    dd = dd[dd["verdad"] != "calm"]
                else:
                    dd["verdad"] = dd["verdad"].replace("calm", "neutral")
                m = metricas(dd, "pred", EMO7)
                (alo, ahi), (flo, fhi) = boot_actor(dd, "pred", EMO7, rng)
                filas.append({"detector": det, "unidad": unidad, "variante": variante, **m,
                              "accuracy_ic95_lo": alo, "accuracy_ic95_hi": ahi,
                              "f1_macro_ic95_lo": flo, "f1_macro_ic95_hi": fhi,
                              "azar_clase_mayoritaria": float(dd["verdad"].value_counts(normalize=True).iloc[0])})
                if unidad == "clip_media_prob" and variante == "calm_excluido":
                    mats[det] = confusion_matrix(dd["verdad"], dd["pred"], labels=EMO7)
        # Contamos las predicciones de todas las sondas para ver si el modelo favorece alguna emoción.
        dist = f["pred"].value_counts(normalize=True).reindex(EMO7).fillna(0)
        filas.append({"detector": det, "unidad": "distribucion_predicha_fotogramas", "variante": "todas",
                      "n": len(f), **{f"recall_{e}": float(dist[e]) for e in EMO7}})
    df = pd.DataFrame(filas)
    df.to_csv(OUT / "ravdess_emocion.csv", index=False, float_format="%.4f")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, det in zip(axes, DETECTORES):
        cm = mats[det]
        cmn = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(EMO7)):
            for j in range(len(EMO7)):
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=8,
                        color="white" if cmn[i, j] > 0.5 else "black")
        ax.set_xticks(range(7), EMO7, rotation=45, ha="right"); ax.set_yticks(range(7), EMO7)
        ax.set_xlabel("Predicted (DeepFace)"); ax.set_ylabel("RAVDESS label")
        ax.set_title(f"{det} · per clip (n = {cm.sum()}), calm excluded")
    fig.tight_layout(); fig.savefig(OUT / "matriz_confusion_ravdess.png", dpi=200); plt.close(fig)
    return df


def puntuaciones(det, modelo):
    f = pd.read_csv(RAW / f"faces_{det}.csv")
    emb = np.load(RAW / f"emb_{det}_{modelo}.npy")
    f = f[f["face_idx"] >= 0].copy()
    f["area"] = f["w"] * f["h"]
    f = f.sort_values("area", ascending=False).drop_duplicates("archivo").sort_index()
    X = emb[f["emb_row"].to_numpy()]
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    f = f.reset_index(drop=True)
    # Usamos neutral y calm como referencia. Las demás emociones quedan para la prueba.
    es_ref = f["es_central"] & f["emocion"].isin(["neutral", "calm"])
    sonda = f["es_1fps"] & ~f["emocion"].isin(["neutral", "calm"])
    refs = {a: X[(es_ref & (f["actor"] == a)).to_numpy()] for a in sorted(f["actor"].unique())}
    P, pa = X[sonda.to_numpy()], f.loc[sonda, "actor"].to_numpy()
    filas = []
    for a, R in refs.items():
        d = 1 - P @ R.T
        dmin = d.min(axis=1)
        filas.append(pd.DataFrame({"actor_ref": a, "actor_sonda": pa, "dist": dmin, "genuino": pa == a}))
    s = pd.concat(filas, ignore_index=True)
    n_ref = {a: len(R) for a, R in refs.items()}
    return s, n_ref


def roc_stats(s):
    y, sc = s["genuino"].to_numpy(), -s["dist"].to_numpy()
    fpr, tpr, thr = roc_curve(y, sc)
    i = np.nanargmin(np.abs(fpr - (1 - tpr)))
    r = {"eer": float((fpr[i] + 1 - tpr[i]) / 2), "auc": float(roc_auc_score(y, sc))}
    for far in (0.01, 0.001):
        k = np.searchsorted(fpr, far, side="right") - 1
        r[f"tar_far{far}"] = float(tpr[k]); r[f"umbral_far{far}"] = float(-thr[k])
    return r, fpr, tpr


def verificacion(coste):
    rng = np.random.default_rng(SEMILLA)
    filas, curvas = [], {}
    for det in DETECTORES:
        for m in MODELOS:
            s, n_ref = puntuaciones(det, m)
            r, fpr, tpr = roc_stats(s)
            g, imp = s[s["genuino"]], s[~s["genuino"]]
            u = UMBRAL_DEEPFACE[m]
            r["tar_umbral_deepface"] = float((g["dist"] <= u).mean())
            r["far_umbral_deepface"] = float((imp["dist"] <= u).mean())
            actores = s["actor_sonda"].unique()
            eers, tars = [], []
            grupos = {a: x for a, x in s.groupby("actor_sonda")}
            for _ in range(B):
                bs = pd.concat([grupos[a] for a in rng.choice(actores, len(actores), replace=True)])
                rb, _, _ = roc_stats(bs)
                eers.append(rb["eer"]); tars.append(rb["tar_far0.01"])
            filas.append({"detector": det, "modelo": m, "n_genuinos": len(g), "n_impostores": len(imp),
                          "refs_por_actor": int(np.median(list(n_ref.values()))), **r,
                          "eer_ic95_lo": np.percentile(eers, 2.5), "eer_ic95_hi": np.percentile(eers, 97.5),
                          "tar_far0.01_ic95_lo": np.percentile(tars, 2.5),
                          "tar_far0.01_ic95_hi": np.percentile(tars, 97.5),
                          "umbral_deepface": u, "coste_gpu_s_por_cara": coste.get((det, m), np.nan)})
            curvas[(det, m)] = (fpr, tpr)
    df = pd.DataFrame(filas)
    df.to_csv(OUT / "ravdess_verificacion.csv", index=False, float_format="%.4f")

    fig, ax = plt.subplots(figsize=(6.4, 5))
    estilos = {"opencv": "--", "retinaface": "-"}
    colores = {"VGG-Face": "#1f77b4", "Facenet512": "#d62728", "ArcFace": "#2ca02c"}
    for (det, m), (fpr, tpr) in curvas.items():
        e = df[(df.detector == det) & (df.modelo == m)].iloc[0]
        ax.plot(fpr, tpr, estilos[det], color=colores[m], lw=1.4, label=f"{m} + {det} (EER {e.eer*100:.1f} %)")
    ax.set_xscale("log"); ax.set_xlim(1e-4, 1); ax.set_ylim(0, 1.01)
    for far in (0.01, 0.001):
        ax.axvline(far, color="grey", lw=0.6, ls=":")
    ax.set_xlabel("False accept rate (log)"); ax.set_ylabel("True accept rate")
    ax.set_title("RAVDESS identity verification (3 neutral refs, min cosine)")
    ax.legend(fontsize=7.5, loc="lower right"); fig.tight_layout()
    fig.savefig(OUT / "ravdess_verificacion_roc.png", dpi=200); plt.close(fig)

    # Aplicamos la regla de selección fijada antes de evaluar las entrevistas.
    df["coste_total"] = df["coste_gpu_s_por_cara"]
    mejor = df["tar_far0.01"].max()
    cand = df[df["tar_far0.01"] >= mejor - 0.005].sort_values("coste_total")
    e = cand.iloc[0]
    json.dump({"regla": "umbral con FAR = 1 % en el protocolo de 3 referencias (distancia coseno mínima); "
                        "configuración = mayor TAR a FAR 1 %, empate ±0,5 pp → menor coste GPU por cara",
               "elegido": {"detector": e.detector, "modelo": e.modelo, "umbral_coseno": round(e["umbral_far0.01"], 4),
                           "tar_far0.01": round(e["tar_far0.01"], 4), "eer": round(e.eer, 4)},
               "umbrales_far1pc_todas": {f"{r.detector}|{r.modelo}": round(r["umbral_far0.01"], 4)
                                         for _, r in df.iterrows()},
               "umbrales_far0.1pc_todas": {f"{r.detector}|{r.modelo}": round(r["umbral_far0.001"], 4)
                                           for _, r in df.iterrows()},
               "deepface": "0.0.105", "fuente": "results/5_3/ravdess_verificacion.csv",
               "nota": "Se fija aquí y no se reajusta con las entrevistas de TV (E2)."},
              open(OUT / "umbral_elegido.json", "w"), ensure_ascii=False, indent=1)
    return df


def coste_por_cara():
    """s/cara en GPU (T4) en RAVDESS = (detección + embedding del modelo) / nº caras, del perf_log de Colab."""
    p = pd.read_csv("results/colab_entorno/perf_log_colab_5_3.csv")
    p = p[p["archivo"] == "ravdess"]
    out = {}
    for det in DETECTORES:
        n = int(p[p.etapa == f"caras_{det}_total"]["nota"].str.extract(r"caras=(\d+)")[0].iloc[0])
        dt = float(p[p.etapa == f"caras_{det}_deteccion"]["segundos"].iloc[0])
        for m in MODELOS:
            out[(det, m)] = (dt + float(p[p.etapa == f"caras_{det}_emb_{m}"]["segundos"].iloc[0])) / n
    return out


if __name__ == "__main__":
    e = emocion()
    v = verificacion(coste_por_cara())
    pd.set_option("display.width", 200)
    print(e[e.unidad != "distribucion_predicha_fotogramas"][["detector", "unidad", "variante", "n", "accuracy",
                                                              "accuracy_ic95_lo", "accuracy_ic95_hi", "f1_macro"]])
    print(v[["detector", "modelo", "eer", "auc", "tar_far0.01", "tar_far0.001", "umbral_far0.01",
             "tar_umbral_deepface", "far_umbral_deepface", "coste_gpu_s_por_cara"]])
    print(open(OUT / "umbral_elegido.json").read())
