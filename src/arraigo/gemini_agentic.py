"""Vía B en batch: Fase 1 del pipeline agéntico (Gemini Flash; ver MODEL).

Misma lógica que legacy/adrian/ANTIGRAVITY V1/pipeline_agentico_gemini.py
(subida por Files API, bloques de 5 min con el mismo prompt, Phase1Response,
response_mime_type="application/json", temperature=0.1), con estos cambios:
  * duración con ffprobe (el original usaba mutagen.mp3, que solo acepta MP3);
  * cada respuesta en crudo se guarda ANTES de parsearla, y por bloque se
    registran tokens, tiempo y fallos de JSON (el original solo "saltaba" el bloque);
  * los timestamps de texto (MM:SS / HH:MM:SS) se convierten a segundos y se
    exporta un RTTM con las etiquetas tal cual las devuelve Gemini (sin reconciliar);
  * --dry-run estima tokens sin llamar a la API de generación.

Nota sobre coste: igual que el original, en CADA bloque se envía el audio
completo y el prompt pide centrarse en el tramo. Los tokens de entrada crecen
como n_bloques x duración (cuadrático en la duración).

Uso:
  python -m arraigo.gemini_agentic audio.wav --out results/5_1/raw/via_b/run1 --dry-run
  python -m arraigo.gemini_agentic audio.wav --out results/5_1/raw/via_b/run1
"""
import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import List, Literal

from pydantic import BaseModel, Field

from arraigo import perf
from arraigo.audio import duration_seconds

MODEL = "gemini-3.8-flash"  # gemini-2.5-flash (el del TFG) está retirado para cuentas nuevas (404, 2026-10-30)
CHUNK_MIN = 5
REQUEST_TIMEOUT_S = 600  # 10 min: el bloque más lento medido tardó ~4 min
AUDIO_TOKENS_PER_S = 32  # tasa documentada por Google para audio en Gemini; verificar con count_tokens


# --- Esquemas idénticos a los del script 5 ---
class Segment(BaseModel):
    timestamp_start: str = Field(description="Tiempo de inicio del segmento (MM:SS o HH:MM:SS)")
    timestamp_end: str = Field(description="Tiempo de fin del segmento (MM:SS o HH:MM:SS)")
    speaker: str = Field(description="Identificador del hablante (Ej: SPEAKER_01, SPEAKER_02)")
    text: str = Field(description="Texto transcrito en este segmento")
    sentiment: Literal["POS", "NEG", "NEU"] = Field(description="Sentimiento predominante")
    sentiment_confidence: float = Field(description="Confianza del sentimiento (0.0 a 100.0)")
    emotion: Literal["Alegría", "Tristeza", "Enfado", "Miedo", "Sorpresa", "Disgusto", "Neutral"] = Field(description="Emoción de Ekman dominante")
    emotion_probability: float = Field(description="Probabilidad de la emoción dominante (0.0 a 100.0)")
    keywords: List[str] = Field(description="Palabras clave de este segmento (máx 5)")


class Phase1Response(BaseModel):
    segments: List[Segment] = Field(description="Lista de todos los segmentos transcritos y analizados cronológicamente.")


def prompt_f1(start_min, end_min):
    """Prompt literal del script 5."""
    return (
        f"Eres un experto en lingüística trabajando para el proyecto ArraigoAI-CM. "
        f"Escucha este audio y céntrate ÚNICAMENTE en el fragmento que va desde el minuto {start_min}:00 hasta el minuto {end_min}:00. "
        f"IMPORTANTE: Si en el intervalo de {start_min}:00 a {end_min}:00 el audio ya ha terminado o solo hay silencio, DEBES devolver una lista de 'segments' completamente vacía []. No transcribas otras partes del audio.\n\n"
        "Para este fragmento de tiempo, realiza las siguientes tareas y devuelve el resultado ESTRICTAMENTE en el formato JSON definido:\n"
        "1. Transcribe el audio en español.\n"
        "2. Identifica a los hablantes (SPEAKER_01, SPEAKER_02, etc.).\n"
        "3. Genera timestamps precisos relativos al inicio del audio.\n"
        "4. Analiza el sentimiento (POS, NEG, NEU) y da un score de confianza (0-100).\n"
        "5. Analiza las emociones de Ekman dominantes y probabilidad (0-100).\n"
        "6. Extrae hasta 5 palabras clave por segmento."
    )


_TS = re.compile(r"^\s*(?:(\d+):)?(\d{1,3}):(\d{1,2}(?:[.,]\d+)?)\s*$")


def ts_to_seconds(ts):
    """'MM:SS', 'HH:MM:SS', 'M:SS.s' -> segundos (float). None si no se puede parsear."""
    if ts is None:
        return None
    m = _TS.match(str(ts))
    if not m:
        try:
            return float(ts)
        except ValueError:
            return None
    h, mnt, s = m.groups()
    return int(h or 0) * 3600 + int(mnt) * 60 + float(s.replace(",", "."))


def n_blocks(duration_s, chunk_min=CHUNK_MIN):
    """Número de bloques que hace el bucle del script 5 cuando la duración es conocida."""
    return max(1, math.ceil(duration_s / (chunk_min * 60)))


def estimate_tokens(duration_s, chunk_min=CHUNK_MIN, prompt_tokens=400, out_tokens_per_block=None):
    """Estimación previa (sin API). out_tokens_per_block por defecto: ~ 3 tokens por palabra x
    150 palabras/min x 5 min x factor 3 por los campos extra del esquema."""
    nb = n_blocks(duration_s, chunk_min)
    audio_tok = duration_s * AUDIO_TOKENS_PER_S
    out_tok = out_tokens_per_block if out_tokens_per_block is not None else 3 * 150 * chunk_min * 3
    return {"bloques": nb, "tokens_audio_por_llamada": round(audio_tok),
            "tokens_entrada_total": round(nb * (audio_tok + prompt_tokens)),
            "tokens_salida_total_aprox": round(nb * out_tok)}


def to_turns(segments):
    """Segmentos de Gemini -> lista de turnos (start, end, speaker, text, bloque) en segundos."""
    turns, bad = [], 0
    for s in segments:
        a, b = ts_to_seconds(s.get("timestamp_start")), ts_to_seconds(s.get("timestamp_end"))
        if a is None or b is None or b < a:
            bad += 1
            continue
        if b == a:  # resolución de 1 s: un segmento "0:12-0:12" dura <1 s; se le da 1 s
            b = a + 1.0
        turns.append({"start": a, "end": b, "speaker": s.get("speaker"), "text": s.get("text", ""),
                      "bloque": s.get("_bloque")})
    return turns, bad


class DailyQuotaExhausted(RuntimeError):
    """Cuota diaria del nivel gratuito agotada (429 "per day"): no tiene sentido reintentar hasta mañana."""


def is_daily_quota(e):
    msg = str(e).lower()
    return "per day" in msg or "perday" in msg or "requests_per_day" in msg


def _generate_with_retry(client, rec, max_tries=None, base_wait=30, **kw):
    """Reintenta en 429 (límite de uso) y 5xx con espera creciente; registra los reintentos en rec.
    Si el 429 es de cuota diaria, se detiene en el acto (DailyQuotaExhausted).
    max_tries por defecto 6; la variable de entorno ARRAIGO_GEMINI_MAX_TRIES lo cambia (5.4 desde el 2026-11-19: 1,
    decisión del investigador, discrepancia #75)."""
    import os
    import httpx
    from google.genai import errors
    if max_tries is None:
        max_tries = int(os.environ.get("ARRAIGO_GEMINI_MAX_TRIES", "6"))
    rec["reintentos"] = 0
    for k in range(max_tries):
        try:
            return client.models.generate_content(**kw)
        except (errors.APIError, httpx.TimeoutException, httpx.TransportError) as e:
            code = getattr(e, "code", None) if isinstance(e, errors.APIError) else type(e).__name__
            if code == 429 and is_daily_quota(e):
                raise DailyQuotaExhausted(str(e)[:300]) from e
            if (isinstance(e, errors.APIError) and code not in (429, 500, 502, 503, 504)) or k == max_tries - 1:
                raise
            rec["reintentos"] += 1
            rec.setdefault("errores_reintentados", []).append(code)
            time.sleep(base_wait * 2 ** k)


def run(audio_path, out_dir, model=MODEL, chunk_min=CHUNK_MIN, temperature=0.1, dry_run=False,
        experimento="5_1_via_b", reuse=None):
    """reuse: {bloque: (texto, registro)} de bloques válidos de un intento anterior del mismo archivo, mismo
    modelo y prompt; no se vuelven a pedir (cada bloque es una llamada independiente). Discrepancia #52."""
    audio_path, out_dir = Path(audio_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    uri = audio_path.stem
    dur = duration_seconds(audio_path)
    est = estimate_tokens(dur, chunk_min)
    if dry_run:
        return {"uri": uri, "duracion_s": dur, **est}

    from google import genai
    from google.genai import types
    # lee GEMINI_API_KEY del entorno; timeout por petición para que no se cuelgue indefinidamente
    client = genai.Client(http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_S * 1000))

    with perf.timed() as t:
        f = client.files.upload(file=str(audio_path))
        while f.state.name == "PROCESSING":
            time.sleep(2)
            f = client.files.get(name=f.name)
        if f.state.name == "FAILED":
            raise RuntimeError("Gemini no pudo procesar el archivo de audio")
    perf.log(experimento, "gemini_upload", uri, t["s"], dur)

    raw_dir = out_dir / f"{uri}_raw"
    raw_dir.mkdir(exist_ok=True)
    blocks_log, all_segments = [], []
    # Se referencia el mismo archivo subido en cada petición. El prompt delimita la ventana de análisis.
    for bi in range(n_blocks(dur, chunk_min)):
        start_min, end_min = bi * chunk_min, (bi + 1) * chunk_min
        rec = {"bloque": bi, "inicio_min": start_min, "fin_min": end_min}
        if reuse and bi in reuse:
            text, old = reuse[bi]
            rec.update({k: v for k, v in old.items() if k not in ("json_valido", "n_segmentos")}, reutilizado=True)
        else:
            with perf.timed() as t:
                try:
                    resp = _generate_with_retry(client, rec, model=model, contents=[f, prompt_f1(start_min, end_min)],
                                                config=types.GenerateContentConfig(response_mime_type="application/json",
                                                                                   response_schema=Phase1Response,
                                                                                   temperature=temperature))
                    text = resp.text or ""
                    um = resp.usage_metadata
                    rec["tokens_entrada"] = getattr(um, "prompt_token_count", None)
                    rec["tokens_salida"] = getattr(um, "candidates_token_count", None)
                    rec["tokens_razonamiento"] = getattr(um, "thoughts_token_count", None)  # se facturan como salida
                    rec["tokens_total"] = getattr(um, "total_token_count", None)
                    rec["finish_reason"] = str(resp.candidates[0].finish_reason) if resp.candidates else None
                    rec["model_version"] = getattr(resp, "model_version", None)  # detecta redirecciones de alias
                    pf = getattr(resp, "prompt_feedback", None)  # motivo si la petición se bloquea (#56)
                    rec["block_reason"] = str(getattr(pf, "block_reason", None)) if pf else None
                except DailyQuotaExhausted:
                    # no es un fallo del modelo: se guardan los bloques ya hechos para reutilizarlos al reanudar (#52)
                    (out_dir / f"{uri}_parcial.json").write_text(json.dumps(
                        {"meta": {"modelo": model, "temperature": temperature, "chunk_min": chunk_min,
                                  "bloques": blocks_log}}, ensure_ascii=False, indent=1), encoding="utf-8")
                    raise
                except Exception as e:  # error de API: se registra y se sigue
                    text, rec["error_api"] = "", repr(e)
            rec["segundos"] = t["s"]
        # Se conserva el texto literal de cada respuesta, incluso si el JSON no se puede leer.
        (raw_dir / f"bloque_{bi:02d}.json").write_text(text, encoding="utf-8")
        try:
            segs = json.loads(text).get("segments", []) if text else []
            rec["json_valido"] = bool(text)
        except json.JSONDecodeError as e:
            segs, rec["json_valido"], rec["error_json"] = [], False, str(e)
        rec["n_segmentos"] = len(segs)
        for s in segs:
            s["_bloque"] = bi
        all_segments.extend(segs)
        blocks_log.append(rec)
        if not rec.get("reutilizado"):  # el bloque reutilizado ya quedó registrado en su intento original
            perf.log(experimento, "gemini_fase1_bloque", uri, t["s"], dur, rec.get("tokens_entrada", ""),
                     (rec.get("tokens_salida") or 0) + (rec.get("tokens_razonamiento") or 0),
                     nota=f"bloque={bi};json_valido={rec['json_valido']};model_version={rec.get('model_version')}")

    turns, bad_ts = to_turns(all_segments)
    out = {"meta": {"modelo": model, "temperature": temperature, "chunk_min": chunk_min,
                    "duracion_s": dur, "estimacion_previa": est, "timestamps_invalidos": bad_ts,
                    "bloques": blocks_log},
           "segments": all_segments, "turns": turns}
    (out_dir / f"{uri}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / f"{uri}_parcial.json").unlink(missing_ok=True)
    from arraigo.asr_diar import write_rttm  # noqa: import tardío para no exigir torch en dry-run
    write_rttm([(x["start"], x["end"], x["speaker"]) for x in turns], uri, out_dir / f"{uri}.rttm")
    tin = sum(b.get("tokens_entrada") or 0 for b in blocks_log)
    tout = sum((b.get("tokens_salida") or 0) + (b.get("tokens_razonamiento") or 0) for b in blocks_log)
    perf.log(experimento, "via_b_fase1_total", uri, sum(b["segundos"] for b in blocks_log), dur, tin, tout)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("audio")
    p.add_argument("--out", required=True)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--chunk-min", type=int, default=CHUNK_MIN)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    r = run(a.audio, a.out, a.model, a.chunk_min, a.temperature, a.dry_run)
    if a.dry_run:
        print(json.dumps(r, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
