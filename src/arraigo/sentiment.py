"""Vía A afectiva: pysentimiento/robertuito (script 2 del TFG de Adrián, analisis_sentimiento.py).

Igual que el script 2: create_analyzer(task="sentiment"/"emotion", lang="es") y descarte de textos
de menos de 5 caracteres. Cambios (registrados en discrepancias):
- Lee listas de textos (datasets) o la caché JSON de la Vía A (segmentos) en lugar del .txt.
- Devuelve probabilidades por clase.
- Subdivide textos más largos que el máximo del tokenizador y promedia las probabilidades
  (el TFG habla de 512 tokens; robertuito admite 128).
Etiquetas mapeadas a las clases canónicas de label_mapping.json.
"""
import json
from pathlib import Path

MIN_CHARS = 5
MAPPING = json.loads(Path("results/5_2/label_mapping.json").read_text(encoding="utf-8"))
SENT_MAP = MAPPING["polaridad"]["via_a_pysentimiento"]
EMO_MAP = MAPPING["emocion"]["via_a_pysentimiento_y_emoevent"]


def load_analyzers():
    from pysentimiento import create_analyzer
    return {"sentiment": create_analyzer(task="sentiment", lang="es"),
            "emotion": create_analyzer(task="emotion", lang="es")}


def _chunks(text, tokenizer, max_tokens):
    """Trocea por palabras para que cada trozo quepa en el modelo (con margen para tokens especiales)."""
    words, out, cur = text.split(), [], []
    for w in words:
        if cur and len(tokenizer.tokenize(" ".join(cur + [w]))) > max_tokens:
            out.append(" ".join(cur))
            cur = []
        cur.append(w)
    if cur:
        out.append(" ".join(cur))
    return out or [text]


def _predict(analyzer, texts, batch_size):
    tok = analyzer.tokenizer
    max_tokens = min(getattr(tok, "model_max_length", 128), 512) - 2
    # owner conserva el vínculo con el texto original para reagrupar predicciones después del procesamiento por lotes.
    pieces, owner = [], []
    for i, t in enumerate(texts):
        ch = _chunks(t, tok, max_tokens) if len(tok.tokenize(t)) > max_tokens else [t]
        pieces += ch
        owner += [i] * len(ch)
    probas = [None] * len(texts)
    n_pieces = [0] * len(texts)
    for s in range(0, len(pieces), batch_size):
        for j, out in enumerate(analyzer.predict(pieces[s:s + batch_size])):
            i = owner[s + j]
            p = probas[i] or {}
            probas[i] = {k: p.get(k, 0.0) + v for k, v in out.probas.items()}
            n_pieces[i] += 1
    res = []
    # Cada trozo aporta el mismo peso al promedio que determina la etiqueta del texto completo.
    for p, n in zip(probas, n_pieces):
        avg = {k: v / n for k, v in p.items()}
        res.append((max(avg, key=avg.get), avg, n))
    return res


def classify(texts, analyzers, batch_size=2048):
    """Devuelve una fila por texto. Los de menos de MIN_CHARS caracteres quedan descartados (como el script 2)."""
    keep = [i for i, t in enumerate(texts) if len((t or "").strip()) >= MIN_CHARS]
    sub = [texts[i].strip() for i in keep]
    sent = _predict(analyzers["sentiment"], sub, batch_size)
    emo = _predict(analyzers["emotion"], sub, batch_size)
    rows = [{"descartado_<5c": True} for _ in texts]
    for i, (s, e) in zip(keep, zip(sent, emo)):
        rows[i] = {"descartado_<5c": False,
                   "polaridad": SENT_MAP[s[0]], "emocion": EMO_MAP[e[0]],
                   "conf_polaridad": round(s[1][s[0]], 4), "conf_emocion": round(e[1][e[0]], 4),
                   "n_trozos": s[2],
                   **{f"p_pol_{SENT_MAP[k]}": round(v, 4) for k, v in s[1].items()},
                   **{f"p_emo_{EMO_MAP[k]}": round(v, 4) for k, v in e[1].items()}}
    return rows
