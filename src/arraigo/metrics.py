"""Métricas del 5.1: WER/CER (jiwer) y DER (pyannote.metrics), IC por bootstrap y Wilcoxon.

Convención de collar: en este módulo `collar` es la tolerancia A CADA LADO de
cada frontera de la referencia (convención NIST md-eval, "±0,25 s").
pyannote.metrics interpreta su parámetro `collar` como la anchura TOTAL de la
zona excluida, así que se le pasa 2 x collar.
"""
import re
import unicodedata

import numpy as np

# ---------------------------------------------------------------- texto ----
_THOUSANDS = re.compile(r"\b\d{1,3}(?:\.\d{3})+\b")   # 1.000.000 (millares con punto)
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_NOT_WORD = re.compile(r"[^\w\s]|_", re.UNICODE)       # \w conserva á, é, ñ, ü...
_SPACES = re.compile(r"\s+")
_DIGIT_LETTER = re.compile(r"(\d)([^\W\d_])|([^\W\d_])(\d)")  # "2.4GHz" -> "2.4 GHz" antes de convertir


def _num_to_words(m):
    from num2words import num2words
    tok = m.group(0)
    if "," not in tok and "." not in tok:
        return num2words(int(tok), lang="es")
    ent, dec = re.split(r"[.,]", tok, maxsplit=1)
    # "3,25" -> "tres coma veinticinco"; con cero inicial se lee cifra a cifra: "3,05" -> "tres coma cero cinco"
    dec_words = " ".join(num2words(int(d), lang="es") for d in dec) if dec.startswith("0") \
        else num2words(int(dec), lang="es")
    return f"{num2words(int(ent), lang='es')} coma {dec_words}"


def normalize_es(text):
    """Minúsculas, números a palabras, sin puntuación, espacios colapsados. Conserva tildes."""
    t = unicodedata.normalize("NFC", text or "").lower()
    t = t.replace("%", " por ciento ")
    t = _DIGIT_LETTER.sub(lambda m: f"{m[1]} {m[2]}" if m[1] else f"{m[3]} {m[4]}", t)
    t = _THOUSANDS.sub(lambda m: m.group(0).replace(".", ""), t)
    t = _NUMBER.sub(_num_to_words, t)
    t = _NOT_WORD.sub(" ", t)
    return _SPACES.sub(" ", t).strip()


def wer_detail(ref, hyp, normalize=True):
    """Devuelve conteos por archivo: N (palabras ref), S, D, I, wer; y Nc, Sc, Dc, Ic, cer."""
    import jiwer
    r = normalize_es(ref) if normalize else ref
    h = normalize_es(hyp) if normalize else hyp
    if not r:
        raise ValueError("referencia vacía tras normalizar")
    w = jiwer.process_words(r, h)
    c = jiwer.process_characters(r, h)
    n = w.hits + w.substitutions + w.deletions
    nc = c.hits + c.substitutions + c.deletions
    return {"N": n, "S": w.substitutions, "D": w.deletions, "I": w.insertions,
            "wer": (w.substitutions + w.deletions + w.insertions) / n,
            "Nc": nc, "Sc": c.substitutions, "Dc": c.deletions, "Ic": c.insertions,
            "cer": (c.substitutions + c.deletions + c.insertions) / nc}



def wer_detail_masked(utt_texts, hyp, excluded):
    """WER de palabras sin contar los enunciados de referencia cuyo índice está en `excluded`.

    Alinea la referencia completa con la hipótesis (igual que wer_detail) y descarta los
    aciertos/S/D de las palabras de los enunciados excluidos, y las inserciones adyacentes
    a ellos. Solo para análisis de sensibilidad; no sustituye a wer_detail.
    """
    import jiwer
    owner, words = [], []
    for i, t in enumerate(utt_texts):
        ws = normalize_es(t).split()
        words += ws
        owner += [i] * len(ws)
    h = normalize_es(hyp)
    out = jiwer.process_words(" ".join(words), h)
    n = S = D = I = 0
    for c in out.alignments[0]:
        if c.type == "insert":
            near = {owner[j] for j in (c.ref_start_idx - 1, c.ref_start_idx) if 0 <= j < len(owner)}
            if not near & set(excluded):
                I += c.hyp_end_idx - c.hyp_start_idx
            continue
        for j in range(c.ref_start_idx, c.ref_end_idx):
            if owner[j] in excluded:
                continue
            n += 1
            S += c.type == "substitute"
            D += c.type == "delete"
    return {"N": n, "S": S, "D": D, "I": I, "wer": (S + D + I) / n if n else float("nan"),
            "enunciados_excluidos": len(set(excluded))}

# ----------------------------------------------------------- diarización ----
def load_rttm(path):
    """RTTM -> {uri: pyannote.core.Annotation}."""
    from pyannote.core import Annotation, Segment
    anns = {}
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            p = line.split()
            if not p or p[0] != "SPEAKER":
                continue
            uri, start, dur, spk = p[1], float(p[3]), float(p[4]), p[7]
            anns.setdefault(uri, Annotation(uri=uri))[Segment(start, start + dur), i] = spk
    return anns


def annotation_from_turns(turns, uri):
    from pyannote.core import Annotation, Segment
    a = Annotation(uri=uri)
    for i, (s, e, spk) in enumerate(turns):
        if e > s:
            a[Segment(s, e), i] = spk
    return a


def der_detail(reference, hypothesis, collar=0.25, skip_overlap=True, uem=None):
    """Componentes del DER para un archivo. collar = tolerancia a cada lado (s)."""
    from pyannote.metrics.diarization import DiarizationErrorRate
    # pyannote recibe el ancho total de la ventana. El protocolo expresa la tolerancia a cada lado.
    m = DiarizationErrorRate(collar=2 * collar, skip_overlap=skip_overlap)
    comp = m(reference, hypothesis, uem=uem, detailed=True)
    total = comp["total"]
    return {"total": total, "false_alarm": comp["false alarm"], "missed": comp["missed detection"],
            "confusion": comp["confusion"],
            "der": (comp["false alarm"] + comp["missed detection"] + comp["confusion"]) / total if total else float("nan")}


# ------------------------------------------------------------ estadística ----
def pooled(rows, kind):
    """Tasa agregada (micro) sobre archivos: errores totales / referencia total."""
    if kind == "wer":
        return sum(r["S"] + r["D"] + r["I"] for r in rows) / sum(r["N"] for r in rows)
    if kind == "cer":
        return sum(r["Sc"] + r["Dc"] + r["Ic"] for r in rows) / sum(r["Nc"] for r in rows)
    if kind == "der":
        return sum(r["false_alarm"] + r["missed"] + r["confusion"] for r in rows) / sum(r["total"] for r in rows)
    raise ValueError(kind)


def bootstrap_ci(rows, kind, n_boot=1000, seed=20261030, alpha=0.05):
    """IC percentil al 95 % remuestreando ARCHIVOS con reemplazo (1000 réplicas)."""
    rng = np.random.default_rng(seed)
    n = len(rows)
    point = pooled(rows, kind)
    if n < 2:
        return point, float("nan"), float("nan")
    stats = [pooled([rows[i] for i in rng.integers(0, n, n)], kind) for _ in range(n_boot)]
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


def wilcoxon_paired(a, b, min_n=8):
    """Wilcoxon de rangos con signo entre valores por archivo de dos sistemas (mismo orden)."""
    from scipy.stats import wilcoxon
    if len(a) < min_n:
        return {"n": len(a), "estadistico": None, "p": None, "nota": f"n<{min_n}: no se aplica"}
    r = wilcoxon(a, b, zero_method="wilcox")
    return {"n": len(a), "estadistico": float(r.statistic), "p": float(r.pvalue), "nota": ""}
