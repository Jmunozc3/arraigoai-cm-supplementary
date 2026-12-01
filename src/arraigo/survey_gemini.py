"""Vía B del 5.4: configuraciones B1-B4 con Gemini. Cada ejecución guarda en
results/5_4/raw/<config>/<entrevista>/rep<k>.json la salida cruda (también si falla), la validación,
tokens, finish_reason, model_version y latencias. Reanudable: no repite ejecuciones ya guardadas.

B1  Fase 1 (audio, bloques de 5 min, Phase1Response, T=0,1) + Fase 2 V2 (Phase2ResponseV2, T=0,3)
B2  Fase 2 V2 sobre la transcripción de la Vía A (caché JSON de WhisperX)
B3  Script 3 literal: un prompt por hablante, sin response_schema, json.loads directo (temperatura por defecto)
B4  Una sola llamada Fase 1 con el audio completo sin fragmentar + Fase 2 V2 si la Fase 1 es válida
"""
import json
import math
import time
from pathlib import Path

from arraigo import perf
from arraigo.gemini_agentic import (DailyQuotaExhausted, Phase1Response, _generate_with_retry, prompt_f1,
                                    run as phase1_blocks)
from arraigo.survey_prompts import fase2_v2, script3, transcript_by_speaker
from arraigo.survey_schemas import Phase2ResponseV2, validate_script3, validate_v2

RAW = Path("results/5_4/raw")
# Decisión del investigador (2026-11-13, discrepancia #59): la Vía B del 5.4 usa gemini-3.6-flash (el modelo del 5.2),
# cuya cuota diaria queda libre al terminar el 5.2. gemini-3.7-flash (#53) resultó ser un alias de 3.8 y compartía cuota con el 5.1.
MODEL = "gemini-3.6-flash"
T_F2 = 0.3
# Marcas de error transitorio en el repr de la excepción guardado en error_api
TRANSIENT = ("ServerError(", "Timeout", "ConnectError", "RemoteProtocolError", "429 RESOURCE_EXHAUSTED")


def _client():
    from google import genai
    from google.genai import types
    return genai.Client(http_options=types.HttpOptions(timeout=600_000))


def _call(client, contents, schema=None, temperature=None):
    from google.genai import types
    cfg = {}
    if schema is not None:
        cfg.update(response_mime_type="application/json", response_schema=schema)
    if temperature is not None:
        cfg["temperature"] = temperature
    rec = {}
    t0 = time.perf_counter()
    try:
        r = _generate_with_retry(client, rec, model=MODEL, contents=contents,
                                 config=types.GenerateContentConfig(**cfg) if cfg else None)
    except DailyQuotaExhausted:
        raise
    except Exception as e:  # noqa: BLE001 — error de API: se registra como fallo de ejecución
        rec.update(error_api=repr(e)[:400], segundos=round(time.perf_counter() - t0, 2), texto="")
        return rec
    u = r.usage_metadata
    rec.update(segundos=round(time.perf_counter() - t0, 2), texto=r.text or "",
               finish_reason=str(r.candidates[0].finish_reason) if r.candidates else None,
               model_version=r.model_version, tokens_entrada=u.prompt_token_count,
               tokens_salida=u.candidates_token_count, tokens_razonamiento=getattr(u, "thoughts_token_count", None))
    return rec


def _phase2(client, transcript, eid, config):
    rec = _call(client, fase2_v2(transcript), Phase2ResponseV2, T_F2)
    ok, fail, items = validate_v2(rec["texto"], rec.get("finish_reason")) if not rec.get("error_api") else (False, "error_api", None)
    rec.update(valido=ok, tipo_fallo=fail)
    perf.log(f"5_4_{config}", "gemini_fase2_v2", eid, rec["segundos"], tokens_entrada=rec.get("tokens_entrada", ""),
             tokens_salida=(rec.get("tokens_salida") or 0) + (rec.get("tokens_razonamiento") or 0),
             nota=f"valido={ok};fallo={fail};finish={rec.get('finish_reason')}")
    return rec, items


def _transcript_from_phase1(segments):
    """Formato literal de la Fase 2 del script 5."""
    return "\n".join(f"[{s.get('speaker')} | {s.get('timestamp_start')} - {s.get('timestamp_end')}]: {s.get('text')}"
                     for s in segments)


def _partial_blocks(out_dir, eid):
    """Bloques válidos que dejó un corte por cuota diaria (`<id>_parcial.json`, #55): {bloque: (texto, registro)}."""
    p = out_dir / f"{eid}_parcial.json"
    if not p.exists():
        return None
    out = {}
    for b in json.loads(p.read_text(encoding="utf-8"))["meta"]["bloques"]:
        raw = out_dir / f"{eid}_raw" / f"bloque_{b['bloque']:02d}.json"
        if b.get("json_valido") and not b.get("error_api") and raw.exists():
            out[b["bloque"]] = (raw.read_text(encoding="utf-8"), {**b, "reutilizado_de": b.get("reutilizado_de", p.name)})
    return out or None


def _blocks_from_failed_attempt(out_dir, eid):
    """Bloques válidos de un intento anterior de la MISMA ejecución que acabó en error del servicio (p. ej. 503 en
    la Fase 2): `<id>.json` de rep<k>_fase1. Cada bloque es una llamada independiente; solo se repiten las que
    fallaron, como hacían los reintentos (decisión del investigador 2026-11-22, discrepancia #76)."""
    p = out_dir / f"{eid}.json"
    if not p.exists():
        return None
    out = {}
    for b in json.loads(p.read_text(encoding="utf-8"))["meta"]["bloques"]:
        raw = out_dir / f"{eid}_raw" / f"bloque_{b['bloque']:02d}.json"
        if b.get("json_valido") and not b.get("error_api") and raw.exists() and raw.stat().st_size:
            out[b["bloque"]] = (raw.read_text(encoding="utf-8"),
                                {**b, "reutilizado_de": b.get("reutilizado_de", "intento_con_error_servicio")})
    return out or None


def _last_failed_attempt(config, eid, k):
    """Último intento archivado por error del servicio de esta misma ejecución (#54), o None."""
    files = sorted((RAW / "intentos_error_servicio" / config / eid).glob(f"rep{k}_*.json"))
    return (json.loads(files[-1].read_text(encoding="utf-8")), files[-1].name) if files else (None, None)


def run_b1(client, audio, eid, k):
    """Transcribe por bloques y extrae el cuestionario a partir de la transcripción reunida."""
    out_dir = RAW / "B1" / eid / f"rep{k}_fase1"
    p1 = phase1_blocks(audio, out_dir, model=MODEL, experimento="5_4_B1",
                       reuse=_partial_blocks(out_dir, eid) or _blocks_from_failed_attempt(out_dir, eid))
    blocks = p1["meta"]["bloques"]
    # La ejecución completa exige que todos los bloques sean válidos aunque la fase 2 produzca JSON correcto.
    f1_ok = all(b.get("json_valido") and not b.get("error_api") for b in blocks)
    rec, items = _phase2(client, _transcript_from_phase1(p1["segments"]), eid, "B1")
    fail = "" if f1_ok and rec["valido"] else ("fase1:" + ",".join(
        "truncamiento" if "MAX_TOKENS" in str(b.get("finish_reason")) else ("JSONDecodeError" if not b.get("json_valido") else "error_api")
        for b in blocks if not (b.get("json_valido") and not b.get("error_api"))) if not f1_ok else rec["tipo_fallo"])
    return {"config": "B1", "valido": f1_ok and rec["valido"], "tipo_fallo": fail, "fase1_bloques": blocks,
            "fase2": rec, "respuestas": items}


def run_b4(client, audio, eid, k):
    from google.genai import types
    from arraigo.audio import duration_seconds
    end_min = math.ceil(duration_seconds(audio) / 60)
    prompt = prompt_f1(0, end_min)
    f = client.files.upload(file=str(audio))
    while f.state.name == "PROCESSING":
        time.sleep(2)
        f = client.files.get(name=f.name)
    rec = _call(client, [f, prompt], Phase1Response, 0.1)
    perf.log("5_4_B4", "gemini_fase1_unica", eid, rec["segundos"], tokens_entrada=rec.get("tokens_entrada", ""),
             tokens_salida=(rec.get("tokens_salida") or 0) + (rec.get("tokens_razonamiento") or 0),
             nota=f"finish={rec.get('finish_reason')}")
    f1 = {"valido": False, "tipo_fallo": "error_api" if rec.get("error_api") else ""}
    segs = []
    if not rec.get("error_api"):
        if "MAX_TOKENS" in str(rec.get("finish_reason")):
            f1["tipo_fallo"] = "truncamiento"
        else:
            try:
                segs = Phase1Response.model_validate_json(rec["texto"]).model_dump()["segments"]
                f1["valido"] = True
            except json.JSONDecodeError:
                f1["tipo_fallo"] = "JSONDecodeError"
            except Exception:  # noqa: BLE001 — ValidationError de Pydantic (incluye JSON mal formado)
                try:
                    json.loads(rec["texto"])
                    f1["tipo_fallo"] = "esquema_invalido"
                except json.JSONDecodeError:
                    f1["tipo_fallo"] = "JSONDecodeError"
    rec.update(f1)
    out = {"config": "B4", "fase1_unica": rec, "valido": False, "tipo_fallo": "fase1:" + f1["tipo_fallo"],
           "respuestas": None}
    if f1["valido"]:
        r2, items = _phase2(client, _transcript_from_phase1(segs), eid, "B4")
        out.update(valido=r2["valido"], tipo_fallo=r2["tipo_fallo"], fase2=r2, respuestas=items)
    return out


def run_b2(client, cache_segments, eid, k):
    from arraigo.survey_prompts import transcript_from_cache
    rec, items = _phase2(client, transcript_from_cache(cache_segments), eid, "B2")
    return {"config": "B2", "valido": rec["valido"], "tipo_fallo": rec["tipo_fallo"], "fase2": rec, "respuestas": items}


def run_b3(client, cache_segments, eid, k):
    """Script 3: un resultado por hablante; la ejecución es válida si TODOS los hablantes parsean.
    Los hablantes que ya salieron válidos en un intento anterior con error del servicio no se repiten (#76)."""
    per = {}
    prev, prev_name = _last_failed_attempt("B3", eid, k)
    for spk, txt in transcript_by_speaker(cache_segments).items():
        old = (prev or {}).get("por_hablante", {}).get(spk)
        if old and old.get("valido") and not old.get("error_api"):
            per[spk] = {**old, "reutilizado_de": old.get("reutilizado_de", prev_name)}
            continue
        rec = _call(client, script3(txt, spk))  # sin response_schema ni temperatura, como el original
        ok, fail, items = validate_script3(rec["texto"], rec.get("finish_reason")) if not rec.get("error_api") else (False, "error_api", None)
        rec.update(valido=ok, tipo_fallo=fail, respuestas=items)
        per[spk] = rec
        perf.log("5_4_B3", "gemini_script3_hablante", f"{eid}:{spk}", rec["segundos"],
                 tokens_entrada=rec.get("tokens_entrada", ""),
                 tokens_salida=(rec.get("tokens_salida") or 0) + (rec.get("tokens_razonamiento") or 0),
                 nota=f"valido={ok};fallo={fail}")
    fails = sorted({r["tipo_fallo"] for r in per.values() if not r["valido"]})
    return {"config": "B3", "valido": not fails, "tipo_fallo": ",".join(fails), "por_hablante": per,
            "respuestas": None}  # el hablante entrevistado se elige al evaluar (el script 3 no lo distingue)


def run_config(config, eid, k, audio=None, cache_segments=None, client=None):
    path = RAW / config / eid / f"rep{k}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    client = client or _client()
    fn = {"B1": lambda: run_b1(client, audio, eid, k), "B4": lambda: run_b4(client, audio, eid, k),
          "B2": lambda: run_b2(client, cache_segments, eid, k), "B3": lambda: run_b3(client, cache_segments, eid, k)}[config]
    res = fn()
    res.update(entrevista=eid, rep=k, modelo=MODEL)
    text = json.dumps(res, ensure_ascii=False, indent=1)
    if any(m in text for m in TRANSIENT):
        # Error del servicio (saturación, timeout, red), no del modelo: no cuenta en la validez del JSON. Se archiva
        # para medir la disponibilidad (5.5) y la ejecución se repite más tarde (discrepancia #54).
        arch = RAW / "intentos_error_servicio" / config / eid
        arch.mkdir(parents=True, exist_ok=True)
        (arch / f"rep{k}_{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(text, encoding="utf-8")
        res["pendiente_servicio"] = True
        return res
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return res
