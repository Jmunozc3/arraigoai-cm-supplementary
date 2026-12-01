"""5.3 (2): filtrado del sujeto en las 3 entrevistas de TV (Las tres puertas, #70), frente a la verdad de referencia anotada.

Entradas:
  results/5_3/raw/<video>/{baseline_isaac.csv, faces_<det>.csv, emb_<det>_<modelo>.npy}
  config/referencias/<video>.json   (caras de referencia elegidas por el investigador; retinaface)
  results/5_3/umbral_elegido.json   (umbrales fijados en RAVDESS, FAR 1 %)
  annotation/5_3/anotacion_frames_<video>.csv  (300 fotogramas por vídeo a 0,5 fps, muestra aleatoria estratificada)

Configuraciones (una decisión por fotograma: se lee una emoción o no):
  a_isaac              línea base (opencv, enforce_detection=False): siempre da emoción, aunque no haya cara
  b_opencv / b_retina  solo detector: la cara más grande
  c_retina_<modelo>    detector retinaface + verificación con un modelo (umbral FAR 1 % de RAVDESS)
  c_opencv_ArcFace     igual con opencv (referencias = la cara opencv con más solape con cada referencia)
  d_retina_voto        retinaface + los 3 modelos: cara aceptada si ≥ 2 de 3 la aceptan (gana la de menor
                       distancia ArcFace)
  f_full_retina_<m>    (c) con el fotograma a 1280 px (scripts/fullres_5_3.py; solo fotogramas anotados y de
                       referencia). Referencias = las mismas caras, buscadas por IoU > 0,3 con la caja escalada x 1280/480.
  e_retina_<m>_seguim  (c) + seguimiento entre segundos dentro del plano (fg.seguir_sujeto: IoU ≥ 0,5 con la
                       caja del segundo vecino, sin corte de plano; cortes en raw/<video>/cortes_plano.csv)
Verdad de referencia por fotograma:
  positivo  = sujeto | sujeto_y_otros (cara del sujeto en vivo)
  intrusos  = entrevistador | otra_persona | otra_foto_pantalla | sin_cara ; aparte: sujeto_foto_pantalla
  dudoso    = se excluye. Se excluyen también los fotogramas usados como referencia.
Métricas: retención del sujeto (= recall), % de intrusos rechazados (por tipo), precisión (fotogramas aceptados
que contienen al sujeto), precisión estricta (además, la emoción se leyó sobre una cara y no sobre la imagen entera), F1; IC 95 % por bootstrap (a) por vídeo (clústeres) y (b) por fotograma estratificado.
Salidas: results/5_3/gating_metrics.csv, gating_por_tipo.csv, gating_decisiones.csv, gating_emociones.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, "src")
from arraigo import facial_gating as fg  # noqa: E402

RAW = Path("results/5_3/raw")
OUT = Path("results/5_3")
VIDEOS = ["irene_villa", "sara_baras", "garcia_montero"]
# El análisis se limita a tres entrevistas de plató de «Las tres puertas» (#70).
# También se procesaron maruja_torres, nina_pastori e ibanez, que quedan fuera de esta comparación.
GRUPOS = {"PRINCIPAL": VIDEOS}
MODELOS = ["VGG-Face", "Facenet512", "ArcFace"]
EMO7 = fg.EMOCIONES
POS = {"sujeto", "sujeto_y_otros"}
INTRUSOS = ["entrevistador", "otra_persona", "otra_foto_pantalla", "sin_cara"]
B, SEMILLA = 1000, 20261115
UMB = json.load(open(OUT / "umbral_elegido.json"))["umbrales_far1pc_todas"]


def unit(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def refs_emb(v, det, modelo, refs, caras_ret):
    caras = pd.read_csv(RAW / v / f"faces_{det}.csv")
    emb = np.load(RAW / v / f"emb_{det}_{modelo}.npy")
    filas = []
    for r in refs:
        if det == "retinaface":
            filas.append(int(r["emb_row"]))
            continue
        rr = caras_ret[(caras_ret.archivo == r["archivo"]) & (caras_ret.face_idx == r["face_idx"])].iloc[0]
        c = caras[(caras.archivo == r["archivo"]) & (caras.face_idx >= 0)]
        if c.empty:
            continue
        s = c.apply(lambda q: iou((q.x, q.y, q.w, q.h), (rr.x, rr.y, rr.w, rr.h)), axis=1)
        if s.max() > 0.3:
            filas.append(int(c.loc[s.idxmax(), "emb_row"]))
    return caras, emb, emb[filas] if filas else None


def decisiones(v):
    refs = json.load(open(f"config/referencias/{v}.json"))["referencias"]
    ret = pd.read_csv(RAW / v / "faces_retinaface.csv")
    out = {}
    base = pd.read_csv(RAW / v / "baseline_isaac.csv")
    base["acepta"] = True
    base["imagen_entera"] = (base.x == 0) & (base.y == 0) & (base.w >= 470)
    out["a_isaac"] = base
    for det, tag in [("opencv", "b_opencv"), ("retinaface", "b_retina")]:
        d = fg.decidir_solo_detector(pd.read_csv(RAW / v / f"faces_{det}.csv"))
        d["acepta"] = d["decision"] == "aceptado"
        out[tag] = d
    dist_ret = {}
    for m in MODELOS:
        caras, emb, R = refs_emb(v, "retinaface", m, refs, ret)
        d = fg.decidir_fotogramas(caras, emb, R, UMB[f"retinaface|{m}"])
        d["acepta"] = d["decision"] == "sujeto"
        out[f"c_retina_{m}"] = d
        con = caras["face_idx"] >= 0
        dd = pd.Series(np.nan, index=caras.index)
        dd[con] = fg.distancia_coseno(emb[caras.loc[con, "emb_row"].astype(int)], R).min(axis=1)
        dist_ret[m] = dd
    caras, emb, R = refs_emb(v, "opencv", "ArcFace", refs, ret)
    d = fg.decidir_fotogramas(caras, emb, R, UMB["opencv|ArcFace"])
    d["acepta"] = d["decision"] == "sujeto"
    out["c_opencv_ArcFace"] = d
    # (d) Aceptamos el fotograma si dos modelos verifican la misma cara detectada por RetinaFace.
    c = ret.copy()
    votos = sum((dist_ret[m] <= UMB[f"retinaface|{m}"]).astype(int) for m in MODELOS)
    c["votos"], c["d_arc"] = votos, dist_ret["ArcFace"]
    filas = []
    for arch, g in c.groupby("archivo", sort=False):
        ok = g[(g.face_idx >= 0) & (g.votos >= 2)]
        f = {"segundo": g.segundo.iloc[0], "archivo": arch, "acepta": not ok.empty}
        if not ok.empty:
            best = ok.loc[ok.d_arc.idxmin()]
            f.update(emo_dominante=best.emo_dominante, emo_conf=best.emo_conf, face_idx=int(best.face_idx))
        filas.append(f)
    out["d_retina_voto"] = pd.DataFrame(filas)
    # (e) Tras verificar la cara, la seguimos dentro del mismo plano.
    fc = RAW / v / "cortes_plano.csv"
    if not fc.exists():
        fg.cortes_de_plano(pd.read_csv(f"data/5_3/frames/{v}/frames.csv"), f"data/5_3/frames/{v}").to_csv(fc, index=False)
    cortes = pd.read_csv(fc)
    for m in ["ArcFace", "Facenet512"]:
        est = fg.seguir_sujeto(ret, dist_ret[m] <= UMB[f"retinaface|{m}"], cortes)
        c = ret.assign(estado=est, d=dist_ret[m])
        filas = []
        for arch, g in c.groupby("archivo", sort=False):
            ok = g[g.estado != ""]
            f = {"segundo": g.segundo.iloc[0], "archivo": arch, "acepta": not ok.empty}
            if not ok.empty:
                ver = ok[ok.estado == "verificada"]
                best = ver.loc[ver.d.idxmin()] if not ver.empty else ok.iloc[0]
                f.update(emo_dominante=best.emo_dominante, emo_conf=best.emo_conf, por_seguimiento=ver.empty,
                         face_idx=int(best.face_idx))
            filas.append(f)
        out[f"e_retina_{m}_seguim"] = pd.DataFrame(filas)
    # (f) Repetimos la verificación con los fotogramas a resolución completa.
    rf = Path("results/5_3/raw_full") / v
    if (rf / "faces_retinaface.csv").exists():
        cf = pd.read_csv(rf / "faces_retinaface.csv")
        esc = 1280 / 480
        for m in MODELOS:
            emb = np.load(rf / f"emb_retinaface_{m}.npy")
            filas_ref = []
            for r in refs:
                rr = ret[(ret.archivo == r["archivo"]) & (ret.face_idx == r["face_idx"])].iloc[0]
                caja = (rr.x * esc, rr.y * esc, rr.w * esc, rr.h * esc)
                c2 = cf[(cf.archivo == r["archivo"]) & (cf.face_idx >= 0)]
                if c2.empty:
                    continue
                sc = c2.apply(lambda q: iou((q.x, q.y, q.w, q.h), caja), axis=1)
                if sc.max() > 0.3:
                    filas_ref.append(int(c2.loc[sc.idxmax(), "emb_row"]))
            d = fg.decidir_fotogramas(cf, emb, emb[filas_ref], UMB[f"retinaface|{m}"])
            d["acepta"] = d["decision"] == "sujeto"
            d.attrs["n_refs"] = len(filas_ref)
            out[f"f_full_retina_{m}"] = d
        fh_full = rf / "hsemotion_retinaface.csv"
        if fh_full.exists():
            h = pd.read_csv(fh_full)[["archivo", "face_idx", "hse_dominante", "hse_conf"]]
            for m in MODELOS:
                out[f"f_full_retina_{m}"] = out[f"f_full_retina_{m}"].merge(h, on=["archivo", "face_idx"], how="left")
    fh = RAW / v / "hsemotion_retinaface.csv"
    if fh.exists():
        h = pd.read_csv(fh)[["archivo", "face_idx", "hse_dominante", "hse_conf"]]
        for k in out:
            if "retina" in k and not k.startswith("f_full") and "face_idx" in out[k]:
                out[k] = out[k].merge(h, on=["archivo", "face_idx"], how="left")
    return out, {r["archivo"] for r in refs}


def metricas(df):
    pos, intr = df[df.verdad.isin(POS)], df[df.verdad.isin(INTRUSOS)]
    acc = df[df.acepta]
    ret = pos.acepta.mean() if len(pos) else np.nan
    prec = acc.verdad.isin(POS).mean() if len(acc) else np.nan
    # En la precisión estricta, clasificar la imagen entera no cuenta como acierto (#65).
    entera = acc["imagen_entera"].eq(True) if "imagen_entera" in acc else pd.Series(False, index=acc.index)
    prec_e = (acc.verdad.isin(POS) & ~entera).mean() if len(acc) else np.nan
    return {"retencion_sujeto": ret, "rechazo_intrusos": 1 - intr.acepta.mean() if len(intr) else np.nan,
            "precision": prec, "precision_estricta": prec_e,
            "f1_estricta": 2 * prec_e * ret / (prec_e + ret) if prec_e + ret > 0 else np.nan, "f1": 2 * prec * ret / (prec + ret) if prec + ret > 0 else np.nan,
            "n_pos": len(pos), "n_intrusos": len(intr), "n_aceptados": len(acc)}


def ic(df, rng):
    """Calcula intervalos percentiles por vídeo y por fotograma, con estratos por vídeo en el segundo caso."""
    vids = df.video.unique()
    g = {v: x for v, x in df.groupby("video")}
    res = {"vid": [], "frm": []}
    for _ in range(B):
        res["vid"].append(metricas(pd.concat([g[v] for v in rng.choice(vids, len(vids))])))
        res["frm"].append(metricas(pd.concat([x.sample(len(x), replace=True, random_state=rng.integers(1e9))
                                              for x in g.values()])))
    out = {}
    for k, lst in res.items():
        t = pd.DataFrame(lst)
        for m in ["retencion_sujeto", "rechazo_intrusos", "precision", "precision_estricta", "f1", "f1_estricta"]:
            out[f"{m}_ic95_{k}"] = f"{np.nanpercentile(t[m], 2.5):.3f}–{np.nanpercentile(t[m], 97.5):.3f}"
    return out


def main():
    rng = np.random.default_rng(SEMILLA)
    todas = []
    for v in VIDEOS:
        an = pd.read_csv(f"annotation/5_3/anotacion_frames_{v}.csv")
        dec, refs = decisiones(v)
        an = an[(an.etiqueta != "dudoso") & ~an.archivo.isin(refs)]
        for cfg, d in dec.items():
            cols = ["archivo", "acepta"] + [c for c in ["emo_dominante", "emo_conf", "imagen_entera", "hse_dominante", "hse_conf"] if c in d]
            m = an.merge(d[cols], on="archivo", how="left")
            m["acepta"] = m["acepta"].fillna(False).astype(bool)
            m["config"], m["video"] = cfg, v
            todas.append(m.rename(columns={"etiqueta": "verdad"}))
    D = pd.concat(todas, ignore_index=True)
    D.to_csv(OUT / "gating_decisiones.csv", index=False)

    filas, tipos, emos = [], [], []
    for cfg, g in D.groupby("config", sort=False):
        grupos = [(k, g[g.video.isin(vs)]) for k, vs in GRUPOS.items()]
        for v, gv in list(g.groupby("video")) + grupos:
            r = {"config": cfg, "video": v, **metricas(gv)}
            if v in GRUPOS:
                r.update(ic(gv, rng))
            acc = gv[gv.acepta]
            r["conf_media_aceptados"] = acc.emo_conf.mean()
            filas.append(r)
        for k, gg in grupos:
            for t in INTRUSOS + ["sujeto_foto_pantalla", "sujeto", "sujeto_y_otros"]:
                x = gg[gg.verdad == t]
                tipos.append({"config": cfg, "grupo": k, "tipo": t, "n": len(x),
                              "pct_aceptado": 100 * x.acepta.mean() if len(x) else np.nan})
            dist = gg[gg.acepta].emo_dominante.value_counts(normalize=True)
            emos.append({"config": cfg, "grupo": k, "modelo_emocion": "DeepFace", "n_aceptados": int(gg.acepta.sum()),
                         **{e: 100 * dist.get(e, 0) for e in EMO7}})
            if "hse_dominante" in gg and gg[gg.acepta].hse_dominante.notna().any():
                dh = gg[gg.acepta].hse_dominante.value_counts(normalize=True)
                emos.append({"config": cfg, "grupo": k, "modelo_emocion": "HSEmotion_enet_b2_7",
                             "n_aceptados": int(gg.acepta.sum()), **{e: 100 * dh.get(e, 0) for e in EMO7}})
    pd.DataFrame(filas).to_csv(OUT / "gating_metrics.csv", index=False, float_format="%.4f")
    pd.DataFrame(tipos).to_csv(OUT / "gating_por_tipo.csv", index=False, float_format="%.1f")
    pd.DataFrame(emos).to_csv(OUT / "gating_emociones.csv", index=False, float_format="%.1f")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    M = pd.DataFrame(filas)
    print(M[M.video.isin(GRUPOS)][["video", "config", "retencion_sujeto", "rechazo_intrusos", "precision", "precision_estricta", "f1", "n_pos",
                                  "n_intrusos", "conf_media_aceptados"]].round(3).to_string())
    T = pd.DataFrame(tipos)
    print(T[T.grupo == "PRINCIPAL"].pivot(index="config", columns="tipo", values="pct_aceptado").round(1))


if __name__ == "__main__":
    main()
