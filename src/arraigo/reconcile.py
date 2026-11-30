"""Reconciliación de hablantes entre bloques de 5 min de la Vía B (Gemini).

Gemini etiqueta los hablantes de cada bloque por separado: SPEAKER_01 del
bloque 0 puede no ser SPEAKER_01 del bloque 1. pyannote.metrics busca UNA
correspondencia óptima global hipótesis->referencia, así que esa
inconsistencia se cuenta como confusión.

Se reportan tres DER para la Vía B:
  1. "sin reconciliar": etiquetas tal cual (SPEAKER_01 del bloque k = SPEAKER_01 global).
  2. "reconciliado (embeddings)": método propuesto. Para cada par (bloque,
     etiqueta) se extrae un embedding de voz medio a partir de sus turnos y se
     agrupan todos los pares con clustering aglomerativo (coseno). Usa el mismo
     extractor de embeddings que pyannote 3.1 (WeSpeaker ResNet34), es decir,
     toma prestado un componente de la Vía A: hay que declararlo.
  3. "oráculo por bloque" (cota): DER calculado bloque a bloque, cada uno con
     su propia correspondencia óptima con la referencia. Es el mejor DER que
     podría conseguir cualquier reconciliación; no es un sistema desplegable.
"""
import numpy as np

EMBEDDING_MODEL = "pyannote/wespeaker-voxceleb-resnet34-LM"


def block_label(turn):
    return f"B{turn['bloque']:02d}_{turn['speaker']}"


def relabel(turns, mapping):
    return [dict(t, speaker=mapping.get(block_label(t), t["speaker"])) for t in turns]


def reconcile_embeddings(turns, audio_path, n_speakers=None, threshold=0.7, min_dur=1.0,
                         device="cpu", hf_token=None):
    """Devuelve (turns_relabelled, mapping, info). Clustering aglomerativo con enlace medio y
    distancia coseno; n_speakers fijo si se conoce, si no corte por umbral."""
    import os
    import torch
    from pyannote.audio import Inference, Model
    from pyannote.core import Segment
    from sklearn.cluster import AgglomerativeClustering

    tok = hf_token or os.environ.get("HF_TOKEN")
    try:  # pyannote.audio 4.x
        model = Model.from_pretrained(EMBEDDING_MODEL, token=tok)
    except TypeError:  # pyannote.audio 3.x
        model = Model.from_pretrained(EMBEDDING_MODEL, use_auth_token=tok)
    inf = Inference(model, window="whole", device=torch.device(device))
    from pyannote.audio.core.io import Audio
    dur = Audio().get_duration(audio_path)  # Gemini puede dar un fin de turno unas centésimas más allá del audio
    # Las etiquetas de Gemini tienen alcance por bloque. Primero se agrupan los turnos por bloque y etiqueta.
    groups = {}
    for t in turns:
        if t["end"] - t["start"] >= min_dur:
            groups.setdefault(block_label(t), []).append(t)
    labels, embs = [], []
    for lab, ts in groups.items():
        vecs, ws = [], []
        for t in ts:
            v = np.asarray(inf.crop(audio_path, Segment(t["start"], min(t["end"], dur)))).reshape(-1)
            if np.all(np.isfinite(v)):
                vecs.append(v / np.linalg.norm(v))
                ws.append(t["end"] - t["start"])
        if vecs:
            labels.append(lab)
            # Los turnos más largos tienen mayor peso en la representación de esa etiqueta de bloque.
            embs.append(np.average(vecs, axis=0, weights=ws))
    if len(labels) < 2:
        return turns, {}, {"nota": "menos de 2 grupos con embedding; sin cambios"}
    X = np.vstack(embs)
    k = min(n_speakers, len(labels)) if n_speakers else None
    cl = AgglomerativeClustering(n_clusters=k, distance_threshold=None if k else threshold,
                                 metric="cosine", linkage="average").fit(X)
    mapping = {lab: f"G{c:02d}" for lab, c in zip(labels, cl.labels_)}
    # pares (bloque, etiqueta) sin embedding (solo turnos < min_dur): se quedan con su etiqueta de bloque
    for t in turns:
        mapping.setdefault(block_label(t), block_label(t))
    return relabel(turns, mapping), mapping, {"n_grupos": len(labels), "n_clusters": int(cl.n_clusters_),
                                              "umbral": None if k else threshold, "modelo": EMBEDDING_MODEL}


def der_oracle_per_block(reference, hypothesis, block_s, duration_s, collar=0.25, skip_overlap=True):
    """Suma de componentes del DER calculado bloque a bloque (correspondencia óptima por bloque)."""
    from pyannote.core import Segment, Timeline
    from arraigo.metrics import der_detail
    tot = {"total": 0.0, "false_alarm": 0.0, "missed": 0.0, "confusion": 0.0}
    start = 0.0
    while start < duration_s:
        win = Segment(start, min(start + block_s, duration_s))
        uem = Timeline([win])
        d = der_detail(reference.crop(win), hypothesis.crop(win), collar, skip_overlap, uem=uem)
        for k in tot:
            tot[k] += d[k]
        start += block_s
    tot["der"] = (tot["false_alarm"] + tot["missed"] + tot["confusion"]) / tot["total"] if tot["total"] else float("nan")
    return tot
