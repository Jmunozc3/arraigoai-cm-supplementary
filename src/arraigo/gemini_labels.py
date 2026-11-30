"""Vía B afectiva: Gemini clasifica textos dados (sin audio) con las clases del Segment de Phase1Response.

- LabelResponse usa los mismos Literal que Segment (script 5): el modelo solo puede devolver etiquetas válidas.
- Lotes de BATCH textos por llamada; validación Pydantic + comprobación de que vuelven exactamente los ids
  enviados. Si no, se reintenta el lote (se cuentan los fallos).
- 3 pasadas independientes (T = 0,1, como el artículo) y voto mayoritario (regla de desempate en `majority`).
- Reanudable: cada lote validado se guarda en raw/<conjunto>/pasada_<k>/lote_<nnn>.json y no se repite.
- Cuota diaria del nivel gratuito (429 "per day"): se detiene limpiamente (DailyQuotaExhausted) para reanudar
  al día siguiente.
"""
import json
import time
from pathlib import Path
from typing import List, Literal

from pydantic import BaseModel, Field, ValidationError

from arraigo import perf
from arraigo.gemini_agentic import MODEL

# Decisión del investigador (2026-11-05): gemini-3.8-flash (el del 5.1) estaba saturado en el nivel gratuito
# (503/504 incluso con llamadas mínimas); gemini-3.6-flash respondía con normalidad. Ver discrepancia #40.
MODEL_5_2 = "gemini-3.6-flash"
BATCH = 200  # 2026-11-06: 50 -> 100 -> 200 para gastar menos cuota gratuita (discrepancias #41 y #42)
TEMPERATURE = 0.1
MIN_INTERVAL_S = 13  # <= 5 peticiones/min, por debajo del límite por minuto del nivel gratuito
SENT = ("POS", "NEG", "NEU")
EMO = ("Alegría", "Tristeza", "Enfado", "Miedo", "Sorpresa", "Disgusto", "Neutral")


class LabelItem(BaseModel):
    id: str = Field(description="Identificador del texto, copiado exactamente")
    sentiment: Literal["POS", "NEG", "NEU"] = Field(description="Sentimiento predominante")
    emotion: Literal["Alegría", "Tristeza", "Enfado", "Miedo", "Sorpresa", "Disgusto", "Neutral"] = Field(
        description="Emoción de Ekman dominante")


class LabelResponse(BaseModel):
    items: List[LabelItem] = Field(description="Una entrada por cada texto recibido, en el mismo orden.")


PROMPT = (
    "Eres un experto en lingüística trabajando para el proyecto ArraigoAI-CM. "
    "Recibirás una lista de textos en español, cada uno con su id. Para CADA texto, sin omitir ninguno:\n"
    "1. Analiza el sentimiento (POS, NEG, NEU).\n"
    "2. Analiza la emoción de Ekman dominante (Alegría, Tristeza, Enfado, Miedo, Sorpresa, Disgusto) "
    "o Neutral si no hay una emoción clara.\n"
    "Devuelve el resultado ESTRICTAMENTE en el formato JSON definido, copiando cada id exactamente.\n\n"
    "Textos:\n"
)


from arraigo.gemini_agentic import DailyQuotaExhausted, is_daily_quota as _is_daily_quota  # noqa: E402,F401


def _call(client, model, contents, config, rec, max_tries=6, base_wait=30):
    import httpx
    from google.genai import errors
    for k in range(max_tries):
        try:
            return client.models.generate_content(model=model, contents=contents, config=config)
        except (errors.APIError, httpx.TimeoutException, httpx.TransportError) as e:
            code = getattr(e, "code", None) if isinstance(e, errors.APIError) else type(e).__name__
            if code == 429 and _is_daily_quota(e):
                raise DailyQuotaExhausted(str(e)[:300]) from e
            if (isinstance(e, errors.APIError) and code not in (429, 500, 502, 503, 504)) or k == max_tries - 1:
                raise
            rec["reintentos_api"] += 1
            rec["errores_api"].append(code)
            time.sleep(base_wait * 2 ** k)


SAFETY_MARKERS = ("SAFETY", "PROHIBITED", "BLOCKLIST", "SPII")
_TEXT_HARMS = ("HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_HATE_SPEECH", "HARM_CATEGORY_SEXUALLY_EXPLICIT",
               "HARM_CATEGORY_DANGEROUS_CONTENT", "HARM_CATEGORY_CIVIC_INTEGRITY")


def _relaxed_safety():
    from google.genai import types
    return [types.SafetySetting(category=getattr(types.HarmCategory, c), threshold=types.HarmBlockThreshold.BLOCK_NONE)
            for c in _TEXT_HARMS]


def classify_batch(client, items, model=MODEL_5_2, temperature=TEMPERATURE, max_invalid=3):
    """items: lista de {id, texto}. Devuelve (dict id -> {sentiment, emotion}, registro del lote)."""
    from google.genai import types
    payload = json.dumps([{"id": it["id"], "texto": it["texto"]} for it in items], ensure_ascii=False)
    config = types.GenerateContentConfig(response_mime_type="application/json", response_schema=LabelResponse,
                                         temperature=temperature)
    want = [it["id"] for it in items]
    rec = {"n": len(items), "reintentos_api": 0, "errores_api": [], "respuestas_invalidas": 0, "motivos_invalidas": []}
    t0 = time.perf_counter()
    for _ in range(max_invalid):
        r = _call(client, model, PROMPT + payload, config, rec)
        u = r.usage_metadata
        rec["tokens_entrada"] = rec.get("tokens_entrada", 0) + (u.prompt_token_count or 0)
        rec["tokens_salida"] = rec.get("tokens_salida", 0) + (u.candidates_token_count or 0)
        rec["tokens_razonamiento"] = rec.get("tokens_razonamiento", 0) + (getattr(u, "thoughts_token_count", 0) or 0)
        rec["model_version"] = r.model_version
        cand = r.candidates[0] if r.candidates else None
        rec.setdefault("finish_reasons", []).append(str(getattr(cand, "finish_reason", None)))
        pf = getattr(r, "prompt_feedback", None)
        rec.setdefault("block_reasons", []).append(str(getattr(pf, "block_reason", None)) if pf else None)
        if not r.text:  # respuesta vacía: reintentar el mismo lote igual no sirve y gasta cuota
            rec["respuestas_invalidas"] += 1
            reason = f"{rec['finish_reasons'][-1]} {rec['block_reasons'][-1]}".upper()
            rec["motivos_invalidas"].append(f"respuesta vacía: finish={rec['finish_reasons'][-1]}, block={rec['block_reasons'][-1]}")
            # PROHIBITED_CONTENT no depende de los umbrales configurables: el reintento relajado no sirve (3 casos
            # comprobados, #56 y #57) y gasta cuota; con la aprobación del investigador (12-11) se omite.
            if any(k in reason for k in SAFETY_MARKERS) and "PROHIBITED_CONTENT" not in reason \
                    and not rec.get("filtros_relajados"):
                # Decisión del investigador (2026-11-06, discrepancia #43): solo si el motivo registrado es de
                # seguridad, se repite UNA vez el lote con los filtros en BLOCK_NONE.
                config = types.GenerateContentConfig(response_mime_type="application/json", response_schema=LabelResponse,
                                                     temperature=temperature, safety_settings=_relaxed_safety())
                rec["filtros_relajados"] = True
                continue
            break
        try:
            parsed = LabelResponse.model_validate_json(r.text)
            got = [x.id for x in parsed.items]
            if sorted(got) != sorted(want) or len(set(got)) != len(got):
                raise ValueError(f"ids no coinciden: faltan {len(set(want) - set(got))}, sobran {len(set(got) - set(want))}")
            rec["segundos"] = round(time.perf_counter() - t0, 2)
            return {x.id: {"sentiment": x.sentiment, "emotion": x.emotion} for x in parsed.items}, rec, r.text
        except (ValidationError, ValueError, TypeError) as e:
            rec["respuestas_invalidas"] += 1
            rec["motivos_invalidas"].append(f"{type(e).__name__}: {str(e)[:160]}")
    rec["segundos"] = round(time.perf_counter() - t0, 2)
    return None, rec, None


def run_pass(rows, out_dir, pasada, experimento, batch=BATCH, model=MODEL_5_2):
    """Procesa los lotes que falten de una pasada. Devuelve (lotes_hechos, lotes_totales)."""
    from google import genai
    from google.genai import types
    out_dir = Path(out_dir) / f"pasada_{pasada}"
    out_dir.mkdir(parents=True, exist_ok=True)
    client = genai.Client(http_options=types.HttpOptions(timeout=300_000))
    lotes = [rows[i:i + batch] for i in range(0, len(rows), batch)]
    last = 0.0
    for n, lote in enumerate(lotes):
        path = out_dir / f"lote_{n:03d}.json"
        if path.exists() and json.loads(path.read_text(encoding="utf-8")).get("etiquetas"):
            continue
        time.sleep(max(0.0, MIN_INTERVAL_S - (time.perf_counter() - last)))
        last = time.perf_counter()
        labels, rec, raw = classify_batch(client, lote, model=model)
        rec["modelo_solicitado"] = model
        path.write_text(json.dumps({"lote": n, "pasada": pasada, "ids": [x["id"] for x in lote], "registro": rec,
                                    "etiquetas": labels, "respuesta_cruda": raw}, ensure_ascii=False, indent=1),
                        encoding="utf-8")
        perf.log(experimento, f"gemini_etiquetas_pasada{pasada}", f"lote_{n:03d}", rec["segundos"],
                 tokens_entrada=rec.get("tokens_entrada", ""),
                 tokens_salida=(rec.get("tokens_salida", 0) + rec.get("tokens_razonamiento", 0)),
                 nota=f"n={rec['n']};valido={labels is not None};invalidas={rec['respuestas_invalidas']};"
                      f"reintentos_api={rec['reintentos_api']};razonamiento={rec.get('tokens_razonamiento', 0)};"
                      f"model_version={rec.get('model_version')}")
    done = sum(1 for n in range(len(lotes)) if (out_dir / f"lote_{n:03d}.json").exists()
               and json.loads((out_dir / f"lote_{n:03d}.json").read_text(encoding="utf-8")).get("etiquetas"))
    return done, len(lotes)


def collect(out_dir, pasada):
    """id -> {sentiment, emotion} de todos los lotes válidos de una pasada."""
    res = {}
    for p in sorted((Path(out_dir) / f"pasada_{pasada}").glob("lote_*.json")):
        res.update(json.loads(p.read_text(encoding="utf-8")).get("etiquetas") or {})
    return res


def majority(labels, fallback):
    """Voto mayoritario de 3 pasadas. Regla de desempate (3 etiquetas distintas): `fallback`
    (NEU para polaridad, Neutral para emoción), la clase no comprometida. Devuelve (etiqueta, empate)."""
    from collections import Counter
    labels = [x for x in labels if x is not None]
    if not labels:
        return None, False
    (top, c), *_ = Counter(labels).most_common()
    if c >= 2 or len(labels) == 1:
        return top, False
    return fallback, True
