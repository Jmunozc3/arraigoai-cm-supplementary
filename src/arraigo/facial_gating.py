"""Filtro visual del sujeto (target-subject gating) y sincronización multimodal — apartado 5.3.

Partes:
  1. extraer_frames        réplica de `extraer_frames` de Isaac (TFG, Anexo 8.1.1): OpenCV, 1 de cada
                           int(fps/fps_objetivo) fotogramas, ancho 480 px, JPEG calidad 85.
  2. baseline_isaac        configuración (a): DeepFace.analyze(actions=["emotion"], enforce_detection=False),
                           detector por defecto (opencv), se toma resultado[0] como Isaac.
  3. analizar_caras        TODAS las caras de cada fotograma con un detector (enforce_detection=True; sin cara
                           -> fila `sin_rostro`, no se clasifica), y para cada cara: emoción + embeddings de
                           varios modelos de reconocimiento (+ Fasnet opcional, solo para `posible_archivo`).
                           Pesado (GPU/Colab). No depende de qué persona sea el sujeto.
  4. decidir_fotogramas    filtro: distancia coseno mínima de cada cara a las referencias del sujeto;
                           `sujeto` si < umbral (la cara más cercana si hay varias), si no `otra_persona`.
                           Ligero (Mac): cambiar referencia o umbral no obliga a recalcular nada.
  5. fusion_idxmin /       sincronización con los segmentos de texto: la de Isaac (fotograma más cercano al
     fusion_intervalo      inicio del segmento) y la agregación de los fotogramas válidos dentro de
                           [inicio, fin] (±2 s si no hay ninguno; si tampoco, `sin_dato_facial`).

Equivalencia con DeepFace.verify / represent / analyze
------------------------------------------------------
`analizar_caras` llama a `DeepFace.extract_faces` UNA vez por fotograma y detector, y sobre cada cara
recortada y alineada aplica exactamente el mismo preprocesado que hacen por dentro `DeepFace.represent`
(rgb->bgr, `preprocessing.resize_image` al tamaño de entrada del modelo, `normalize_input("base")`,
`model.forward`) y `DeepFace.analyze` (rgb->bgr, `resize_image` a 224x224, `Emotion.predict`, normalizado a
%). Por tanto el embedding y la emoción de cada cara son los mismos que daría la API pública (se comprueba en
tests/test_facial_gating.py), pero la detección se hace una sola vez y no tres (verify detecta en las dos
imágenes en cada llamada). `DeepFace.verify(ref, cara)` con el mismo modelo, detector y métrica coseno
equivale a comparar `distancia_coseno(emb_ref, emb_cara) <= umbral`; aquí se usa el mínimo sobre 3–5
referencias. Solo se usa la acción "emotion": ni edad, ni género, ni etnia (decisión ética del TFG de Adrián).
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")  # igual que DeepFace: retina-face necesita tf-keras

EMOCIONES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
MODELOS = ["VGG-Face", "Facenet512", "ArcFace"]
DETECTORES = ["opencv", "retinaface"]


# ---------------------------------------------------------------- 1. fotogramas
def extraer_frames(video_path, frames_dir, fps_objetivo=1.0, ancho=480, calidad=85):
    """Réplica de `extraer_frames` de Isaac (Anexo 8.1.1). Devuelve un DataFrame (segundo, frame_num, archivo)
    y lo guarda en frames_dir/frames.csv. `archivo` es relativo a frames_dir.

    A 25 fps, 1 fps toma 1 de cada 25 fotogramas y 0,5 fps 1 de cada 50, así que los fotogramas a 0,5 fps son
    exactamente los de segundo par del conjunto a 1 fps (se usa `subconjunto_fps`)."""
    import cv2

    frames_dir = Path(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    fps_video = cap.get(cv2.CAP_PROP_FPS)
    intervalo = int(fps_video / fps_objetivo)
    filas, frame_num = [], 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_num % intervalo == 0:
            segundo = frame_num / fps_video
            alto, ancho_orig = frame.shape[:2]
            nuevo_alto = int(alto * ancho / ancho_orig)
            peq = cv2.resize(frame, (ancho, nuevo_alto))
            nombre = f"frame_{segundo:.1f}s.jpg"
            cv2.imwrite(str(frames_dir / nombre), peq, [cv2.IMWRITE_JPEG_QUALITY, calidad])
            filas.append({"segundo": round(segundo, 1), "frame_num": frame_num, "archivo": nombre})
        frame_num += 1
    cap.release()
    df = pd.DataFrame(filas)
    df.attrs.update(fps_video=fps_video, intervalo=intervalo)
    df.to_csv(frames_dir / "frames.csv", index=False)
    return df


def subconjunto_fps(frames_df, fps_objetivo, fps_base=1.0):
    """Fotogramas del conjunto a fps_base que corresponden a fps_objetivo (p. ej. 0,5 fps = 1 de cada 2)."""
    paso = int(round(fps_base / fps_objetivo))
    orden = frames_df.sort_values("frame_num").reset_index(drop=True)
    return orden.iloc[::paso].reset_index(drop=True)


# ---------------------------------------------------------------- 2. línea base (a)
def baseline_isaac(frames_df, frames_dir):
    """Configuración (a): sin filtro, enforce_detection=False, detector por defecto, resultado[0]."""
    from deepface import DeepFace

    frames_dir = Path(frames_dir)
    filas = []
    for r in frames_df.itertuples(index=False):
        fila = {"segundo": r.segundo, "archivo": r.archivo}
        try:
            res = DeepFace.analyze(img_path=str(frames_dir / r.archivo), actions=["emotion"],
                                   enforce_detection=False, silent=True)
            dom = res[0]["dominant_emotion"]
            reg = res[0].get("region", {})
            fila.update(emo_dominante=dom, emo_conf=float(res[0]["emotion"][dom]),
                        n_caras=len(res), det_conf=float(res[0].get("face_confidence", np.nan)),
                        x=reg.get("x"), y=reg.get("y"), w=reg.get("w"), h=reg.get("h"))
            fila.update({f"emo_{e}": float(res[0]["emotion"][e]) for e in EMOCIONES})
        except Exception as exc:  # Isaac: "no detectada", confianza 0
            fila.update(emo_dominante="no detectada", emo_conf=0.0, n_caras=0, error=type(exc).__name__)
        filas.append(fila)
    return pd.DataFrame(filas)


# ---------------------------------------------------------------- 3. todas las caras
def _modelos(nombres):
    from deepface.modules import modeling
    rec = {m: modeling.build_model(task="facial_recognition", model_name=m) for m in nombres}
    emo = modeling.build_model(task="facial_attribute", model_name="Emotion")
    return rec, emo


def _embedding(model, cara_bgr):
    from deepface.modules import preprocessing
    ts = model.input_shape
    img = preprocessing.resize_image(img=cara_bgr, target_size=(ts[1], ts[0]))
    img = preprocessing.normalize_input(img=img, normalization="base")
    return np.asarray(model.forward(img), dtype=np.float32).reshape(-1)


def _emocion(emo_model, cara_bgr):
    from deepface.modules import preprocessing
    img = preprocessing.resize_image(img=cara_bgr, target_size=(224, 224))
    p = np.asarray(emo_model.predict(img), dtype=np.float64).reshape(-1)
    return 100 * p / p.sum()


def analizar_caras(frames_df, frames_dir, detector, modelos=MODELOS, anti_spoofing=False, progreso=200):
    """Detecta todas las caras (enforce_detection=True) y calcula emoción + embeddings por cara.

    Devuelve (caras_df, {modelo: matriz n_caras x dim}, tiempos). caras_df tiene una fila por cara
    (face_idx >= 0, emb_row = fila en las matrices) o una fila `face_idx = -1` si el fotograma no tiene cara."""
    from deepface import DeepFace
    from deepface.modules.exceptions import FaceNotDetected

    frames_dir = Path(frames_dir)
    rec, emo = _modelos(modelos)
    filas, embs = [], {m: [] for m in modelos}
    t = {"deteccion": 0.0, "emocion": 0.0, **{f"emb_{m}": 0.0 for m in modelos}}
    extra = [c for c in frames_df.columns if c not in ("segundo", "archivo")]
    for i, r in enumerate(frames_df.itertuples(index=False)):
        base = {"segundo": r.segundo, "archivo": r.archivo, **{c: getattr(r, c) for c in extra}}
        t0 = time.perf_counter()
        try:
            objs = DeepFace.extract_faces(img_path=str(frames_dir / r.archivo), detector_backend=detector,
                                          enforce_detection=True, align=True, grayscale=False,
                                          anti_spoofing=anti_spoofing)
        except FaceNotDetected:
            objs = []
        t["deteccion"] += time.perf_counter() - t0
        objs = [o for o in objs if o["face"].shape[0] > 0 and o["face"].shape[1] > 0]
        if not objs:
            filas.append({**base, "face_idx": -1, "n_caras": 0})
        for k, o in enumerate(objs):
            cara = o["face"][:, :, ::-1]  # rgb -> bgr, igual que represent/analyze
            fa = o["facial_area"]
            t0 = time.perf_counter()
            p = _emocion(emo, cara)
            t["emocion"] += time.perf_counter() - t0
            # emb_row enlaza el CSV con la misma fila de cada matriz de embeddings de este detector.
            fila = {**base, "face_idx": k, "n_caras": len(objs), "emb_row": len(embs[modelos[0]]),
                    "x": fa["x"], "y": fa["y"], "w": fa["w"], "h": fa["h"],
                    "det_conf": float(o.get("confidence", np.nan)),
                    "emo_dominante": EMOCIONES[int(np.argmax(p))], "emo_conf": float(p.max()),
                    **{f"emo_{e}": float(v) for e, v in zip(EMOCIONES, p)}}
            if anti_spoofing:
                fila.update(is_real=bool(o.get("is_real")), antispoof_score=float(o.get("antispoof_score", np.nan)))
            for m in modelos:
                t0 = time.perf_counter()
                embs[m].append(_embedding(rec[m], cara))
                t[f"emb_{m}"] += time.perf_counter() - t0
            filas.append(fila)
        if progreso and (i + 1) % progreso == 0:
            print(f"  [{detector}] {i + 1}/{len(frames_df)} fotogramas", flush=True)
    mats = {m: (np.vstack(v) if v else np.zeros((0, 0), np.float32)) for m, v in embs.items()}
    return pd.DataFrame(filas), mats, t


# ---------------------------------------------------------------- 4. filtro
def distancia_coseno(A, B):
    """Matriz de distancias coseno (1 - similitud) entre filas de A (n x d) y B (m x d)."""
    A = np.asarray(A, np.float64)
    B = np.asarray(B, np.float64)
    A = A / np.linalg.norm(A, axis=1, keepdims=True)
    B = B / np.linalg.norm(B, axis=1, keepdims=True)
    return 1.0 - A @ B.T


def decidir_fotogramas(caras_df, emb, ref_emb, umbral):
    """Una fila por fotograma: decision in {sujeto, otra_persona, sin_rostro}, distancia mínima y, si es
    `sujeto`, la emoción de la cara elegida (la más cercana a las referencias)."""
    caras = caras_df.copy()
    con = caras["face_idx"] >= 0
    caras["dist"] = np.nan
    if con.any():
        d = distancia_coseno(emb[caras.loc[con, "emb_row"].astype(int).to_numpy()], ref_emb).min(axis=1)
        caras.loc[con, "dist"] = d
    filas = []
    for arch, g in caras.groupby("archivo", sort=False):
        g_c = g[g["face_idx"] >= 0]
        fila = {"segundo": g["segundo"].iloc[0], "archivo": arch, "n_caras": len(g_c)}
        if g_c.empty:
            fila.update(decision="sin_rostro", dist_min=np.nan)
        else:
            best = g_c.loc[g_c["dist"].idxmin()]
            fila["dist_min"] = float(best["dist"])
            if best["dist"] <= umbral:
                fila.update(decision="sujeto", face_idx=int(best["face_idx"]),
                            emo_dominante=best["emo_dominante"], emo_conf=best["emo_conf"],
                            **{f"emo_{e}": best[f"emo_{e}"] for e in EMOCIONES})
            else:
                fila["decision"] = "otra_persona"
        filas.append(fila)
    return pd.DataFrame(filas).sort_values("segundo", kind="stable").reset_index(drop=True)


def decidir_solo_detector(caras_df):
    """Configuración (b): enforce_detection=True sin verificación. Se clasifica la cara más grande (la que
    devolvería DeepFace.analyze con max_faces=1); sin cara -> sin_rostro."""
    filas = []
    for arch, g in caras_df.groupby("archivo", sort=False):
        g_c = g[g["face_idx"] >= 0]
        fila = {"segundo": g["segundo"].iloc[0], "archivo": arch, "n_caras": len(g_c)}
        if g_c.empty:
            fila["decision"] = "sin_rostro"
        else:
            best = g_c.loc[(g_c["w"] * g_c["h"]).idxmax()]
            fila.update(decision="aceptado", face_idx=int(best["face_idx"]),
                        emo_dominante=best["emo_dominante"], emo_conf=best["emo_conf"],
                        **{f"emo_{e}": best[f"emo_{e}"] for e in EMOCIONES})
        filas.append(fila)
    return pd.DataFrame(filas).sort_values("segundo", kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------- 4b. seguimiento entre segundos (tracking)
CORTE_DIF, SEGUIMIENTO_IOU = 28.0, 0.5
# CORTE_DIF: diferencia media absoluta (0-255) entre fotogramas consecutivos en gris a 64x36. Calibrado mirando 22
# pares de fotogramas de la zona 15-40 (hasta 28: mismo plano con movimiento/zoom; desde 29: corte). La primera
# versión (correlación de histograma H-S < 0,5) se descartó: el plató tiene los mismos colores en todos los planos
# y solo detectaba 2-21 cortes por vídeo. No se ajusta con la anotación ni con las métricas del filtro.


def cortes_de_plano(frames_df, frames_dir, umbral=CORTE_DIF):
    """Para cada fotograma (orden temporal), True si hay un corte de plano respecto al anterior.
    Devuelve DataFrame (archivo, segundo, dif, corte)."""
    import cv2
    fr = frames_df.sort_values("segundo").reset_index(drop=True)
    prev, filas = None, []
    for r in fr.itertuples(index=False):
        g = cv2.resize(cv2.cvtColor(cv2.imread(str(Path(frames_dir) / r.archivo)), cv2.COLOR_BGR2GRAY), (64, 36),
                       interpolation=cv2.INTER_AREA).astype(np.float64)
        d = np.nan if prev is None else float(np.abs(g - prev).mean())
        filas.append({"archivo": r.archivo, "segundo": r.segundo, "dif": d, "corte": prev is None or d > umbral})
        prev = g
    return pd.DataFrame(filas)


def _iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def seguir_sujeto(caras_df, verificada, cortes, iou_min=SEGUIMIENTO_IOU):
    """Propaga la identidad del sujeto a segundos contiguos DENTRO del mismo plano.

    caras_df: todas las caras (face_idx >= 0) de todos los fotogramas a 1 fps; verificada: Serie booleana
    (mismo índice) con las caras aceptadas por la verificación. Desde cada cara verificada se avanza (y se
    retrocede) segundo a segundo: en el fotograma vecino se toma la cara de mayor IoU con la caja actual; si
    IoU >= iou_min y no hay corte de plano entre los dos fotogramas, esa cara pasa a `seguida`. Una cara seguida
    nunca sustituye a una verificada. Devuelve una Serie con 'verificada' | 'seguida' | ''."""
    c = caras_df[caras_df["face_idx"] >= 0]
    estado = pd.Series("", index=caras_df.index, dtype=object)
    estado[verificada.reindex(caras_df.index, fill_value=False)] = "verificada"
    orden = cortes.sort_values("segundo").reset_index(drop=True)
    arch = orden["archivo"].tolist()
    pos = {a: i for i, a in enumerate(arch)}
    corte = orden["corte"].to_numpy()
    por_frame = {a: g for a, g in c.groupby("archivo")}
    for paso in (1, -1):
        rango = range(len(arch)) if paso == 1 else range(len(arch) - 1, -1, -1)
        caja = None
        for i in rango:
            g = por_frame.get(arch[i])
            # ¿se rompe la cadena al entrar en este fotograma? (corte entre i-1 e i al avanzar; entre i e i+1 al retroceder)
            roto = corte[i] if paso == 1 else (i + 1 < len(arch) and corte[i + 1])
            if roto:
                caja = None
            if g is None:
                caja = None
                continue
            ver = g[estado[g.index] == "verificada"]
            if not ver.empty:
                b = ver.iloc[0]
                caja = (b.x, b.y, b.w, b.h)
                continue
            if caja is None:
                continue
            s = g.apply(lambda q: _iou((q.x, q.y, q.w, q.h), caja), axis=1)
            if s.max() >= iou_min:
                j = s.idxmax()
                estado[j] = "seguida" if estado[j] == "" else estado[j]
                q = g.loc[j]
                caja = (q.x, q.y, q.w, q.h)
            else:
                caja = None
    return estado


# ---------------------------------------------------------------- 5. sincronización
def fusion_idxmin(segmentos, frames_dec, col_inicio="inicio"):
    """Isaac: (df_frames["segundo"] - seg["segundo_inicio"]).abs().idxmin(), sobre TODOS los fotogramas
    de frames_dec (con o sin cara aceptada). Devuelve, por segmento, la decisión y emoción heredadas."""
    fr = frames_dec.reset_index(drop=True)
    out = []
    for _, s in segmentos.iterrows():
        idx = (fr["segundo"] - s[col_inicio]).abs().idxmin()
        f = fr.loc[idx]
        out.append({"segundo_frame": f["segundo"], "decision_frame": f.get("decision"),
                    "emo_dominante": f.get("emo_dominante"), "emo_conf": f.get("emo_conf")})
    return pd.concat([segmentos.reset_index(drop=True), pd.DataFrame(out)], axis=1)


def fusion_intervalo(segmentos, frames_dec, validas=("sujeto", "aceptado"), tolerancia=2.0,
                     col_inicio="inicio", col_fin="fin"):
    """Agrega los fotogramas válidos dentro de [inicio, fin]: probabilidades medias y emoción dominante de esa
    media. Si no hay ninguno, amplía ±tolerancia s; si tampoco, `sin_dato_facial` (no hereda otra cara)."""
    # El filtro de identidad se aplica antes de ampliar la ventana temporal de un segmento.
    ok = frames_dec[frames_dec["decision"].isin(validas)]
    cols = [f"emo_{e}" for e in EMOCIONES]
    out = []
    for _, s in segmentos.iterrows():
        a, b = s[col_inicio], s[col_fin]
        sel = ok[(ok["segundo"] >= a) & (ok["segundo"] <= b)]
        origen = "intervalo"
        if sel.empty:
            sel = ok[(ok["segundo"] >= a - tolerancia) & (ok["segundo"] <= b + tolerancia)]
            origen = "tolerancia"
        if sel.empty:
            out.append({"origen_facial": "sin_dato_facial", "n_frames": 0, "emo_dominante": None, "emo_conf": np.nan})
            continue
        m = sel[cols].astype(float).mean()
        dom = m.idxmax().replace("emo_", "")
        out.append({"origen_facial": origen, "n_frames": len(sel), "emo_dominante": dom,
                    "emo_conf": float(m.max()), **m.to_dict()})
    return pd.concat([segmentos.reset_index(drop=True), pd.DataFrame(out)], axis=1)


# ---------------------------------------------------------------- entrada/salida
def guardar_caras(out_dir, detector, caras_df, mats, modelos=MODELOS):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for m in modelos:
        np.save(out_dir / f"emb_{detector}_{m}.npy", mats[m])
    tmp = out_dir / f".faces_{detector}.csv.tmp"
    caras_df.to_csv(tmp, index=False)
    os.replace(tmp, out_dir / f"faces_{detector}.csv")  # el CSV marca "terminado": se escribe el último


def cargar_caras(out_dir, detector, modelos=MODELOS):
    out_dir = Path(out_dir)
    caras = pd.read_csv(out_dir / f"faces_{detector}.csv")
    mats = {m: np.load(out_dir / f"emb_{detector}_{m}.npy") for m in modelos
            if (out_dir / f"emb_{detector}_{m}.npy").exists()}
    return caras, mats
