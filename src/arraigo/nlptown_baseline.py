"""Línea base del puente de traducción (TFG de Isaac, 8.1.1).

nlptown/bert-base-multilingual-uncased-sentiment (1-5 estrellas) -> 3 clases según label_mapping.json
(1-2 NEG, 3 NEU, 4-5 POS). La confianza es la probabilidad de la estrella elegida (como el score del
pipeline de transformers que usaba Isaac), para compararla con su 42 % de confianza media.

(a) directo sobre el español; (b) puente: ES->EN y el mismo modelo sobre el inglés (aísla el efecto de la traducción).
   Traductor previsto: deep_translator.GoogleTranslator (el de Isaac). Google bloqueó la IP con CAPTCHA
   (2026-11-02/04), así que, por decisión del investigador, se usa Helsinki-NLP/opus-mt-es-en en local.
"""
import json
from pathlib import Path

MODEL = "nlptown/bert-base-multilingual-uncased-sentiment"
STARS = json.loads(Path("results/5_2/label_mapping.json").read_text(encoding="utf-8"))["polaridad"]["nlptown_estrellas"]


def load(device=-1):
    from transformers import pipeline
    return pipeline("sentiment-analysis", model=MODEL, device=device, truncation=True, max_length=512, top_k=None)


def classify(texts, clf, batch_size=32):
    rows = []
    for out in clf(texts, batch_size=batch_size):
        probs = {d["label"]: d["score"] for d in out}
        star = max(probs, key=probs.get)
        p3 = {c: 0.0 for c in ("NEG", "NEU", "POS")}
        for k, v in probs.items():
            p3[STARS[k]] += v
        rows.append({"estrella": star, "polaridad": STARS[star], "conf_estrella": round(probs[star], 4),
                     "conf_3clases": round(p3[STARS[star]], 4),
                     **{f"p_{k.replace(' ', '_')}": round(v, 4) for k, v in probs.items()}})
    return rows


def translate_es_en(texts, cache_path, pause_s=1.5, max_consecutive_errors=6):
    """Traduce con GoogleTranslator (servicio externo, aprobado por el investigador) y cachea en CSV.

    Cada traducción se guarda en cuanto llega (reanudable). Ante errores (p. ej. TooManyRequests) espera
    de forma creciente; tras `max_consecutive_errors` seguidos se detiene para reintentar más tarde.
    """
    import csv
    import time
    from deep_translator import GoogleTranslator
    cache_path = Path(cache_path)
    cache = {}
    if cache_path.exists():
        cache = {r["es"]: r["en"] for r in csv.DictReader(cache_path.open(encoding="utf-8"))}
    tr = GoogleTranslator(source="es", target="en")
    errors, streak = 0, 0
    exists = cache_path.exists()
    with cache_path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["es", "en"])
        if not exists:
            w.writeheader()
        for t in texts:
            if t in cache:
                continue
            try:
                cache[t] = tr.translate(t) or ""
            except Exception as e:  # noqa: BLE001 — se cuenta y se reintenta en la siguiente ejecución
                errors += 1
                streak += 1
                print("error de traducción:", type(e).__name__, flush=True)
                if streak >= max_consecutive_errors:
                    print("demasiados errores seguidos: se detiene; reanudar más tarde", flush=True)
                    break
                time.sleep(30 * 2 ** (streak - 1))
                continue
            streak = 0
            w.writerow({"es": t, "en": cache[t]})
            f.flush()
            time.sleep(pause_s)
    return [cache.get(t) for t in texts], errors


MT_LOCAL = "Helsinki-NLP/opus-mt-es-en"


def translate_es_en_local(texts, cache_path, batch_size=32):
    """ES->EN con MarianMT en local (sin servicios externos). Decodificación por defecto del modelo."""
    import csv
    from transformers import pipeline
    cache_path = Path(cache_path)
    cache = {}
    if cache_path.exists():
        cache = {r["es"]: r["en"] for r in csv.DictReader(cache_path.open(encoding="utf-8"))}
    todo = [t for t in dict.fromkeys(texts) if t not in cache]
    if todo:
        mt = pipeline("translation", model=MT_LOCAL, device=-1)
        outs = mt(todo, batch_size=batch_size, truncation=True)
        exists = cache_path.exists()
        with cache_path.open("a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["es", "en"])
            if not exists:
                w.writeheader()
            for t, o in zip(todo, outs):
                cache[t] = o["translation_text"]
                w.writerow({"es": t, "en": cache[t]})
    return [cache.get(t) for t in texts], 0
