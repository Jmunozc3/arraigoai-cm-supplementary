"""Vía A del 5.4: LLM de pesos abiertos con vLLM (instancia GPU), mismo prompt y esquema que la Vía B.

A1  Llama-3.1-8B-Instruct + decodificación restringida al JSON Schema de Phase2ResponseV2
A2  Mistral-7B-Instruct-v0.3 + decodificación restringida
A3  Llama-3.1-8B-Instruct con solo "responde en JSON" (ablación, sin restricción)

Temperatura 0,3, como en la fase 2 de la Vía B. El orquestador del experimento ejecuta
por defecto tres repeticiones sobre la misma transcripción con semillas distintas.
Si la transcripción requiere varios trozos, la ejecución se detiene. La síntesis de
respuestas parciales queda fuera de este experimento.
Se registran el modelo, la revisión expuesta por vLLM, la precisión, la longitud de
contexto configurada y la versión de vLLM.
"""
import json
import time
from pathlib import Path

from arraigo import perf
from arraigo.survey_prompts import a3_suffix, fase2_v2, transcript_from_cache
from arraigo.survey_schemas import Phase2ResponseV2, validate_v2

RAW = Path("results/5_4/raw")
MODELS = {"A1": "meta-llama/Llama-3.1-8B-Instruct", "A2": "mistralai/Mistral-7B-Instruct-v0.3",
          "A3": "meta-llama/Llama-3.1-8B-Instruct"}
CONSTRAINED = {"A1": True, "A2": True, "A3": False}
MAX_MODEL_LEN = 16384
MAX_TOKENS = 4096
TEMPERATURE = 0.3


def load(model_id, max_model_len=MAX_MODEL_LEN):
    from vllm import LLM
    return LLM(model=model_id, max_model_len=max_model_len, dtype="bfloat16", gpu_memory_utilization=0.90, seed=0)


def _sampling(constrained, seed):
    from vllm import SamplingParams
    kw = dict(temperature=TEMPERATURE, max_tokens=MAX_TOKENS, seed=seed)
    if constrained:
        schema = Phase2ResponseV2.model_json_schema()
        try:  # vLLM >= 0.10
            from vllm.sampling_params import StructuredOutputsParams
            kw["structured_outputs"] = StructuredOutputsParams(json=schema)
        except ImportError:
            from vllm.sampling_params import GuidedDecodingParams
            kw["guided_decoding"] = GuidedDecodingParams(json=schema)
    return SamplingParams(**kw)


def chunk_turns(segments, tokenizer, budget):
    """Trocea la transcripción por intervenciones completas para que cada trozo quepa en `budget` tokens."""
    chunks, cur, cur_tok = [], [], 0
    for s in segments:
        line = transcript_from_cache([s])
        n = len(tokenizer.encode(line))
        if cur and cur_tok + n > budget:
            chunks.append(cur)
            cur, cur_tok = [], 0
        cur.append(s)
        cur_tok += n
    if cur:
        chunks.append(cur)
    return chunks


def run(llm, config, eid, cache_segments, reps=5):
    from importlib.metadata import version
    tok = llm.get_tokenizer()
    transcript = transcript_from_cache(cache_segments)
    # Reserva espacio para las instrucciones y para la respuesta antes de calcular el presupuesto de la transcripción.
    prompt_overhead = len(tok.encode(fase2_v2(""))) + 200
    budget = MAX_MODEL_LEN - MAX_TOKENS - prompt_overhead
    n_tok = len(tok.encode(transcript))
    chunks = [cache_segments] if n_tok <= budget else chunk_turns(cache_segments, tok, budget)
    if len(chunks) > 1:
        raise NotImplementedError(
            f"{eid}: {n_tok} tokens > {budget}. Con fragmentos de 15 min no debería ocurrir; si ocurre, "
            "implementar la síntesis de respuestas parciales (TFG 5.2.4) antes de seguir.")
    cfg = llm.llm_engine.model_config
    for k in range(1, reps + 1):
        path = RAW / config / eid / f"rep{k}.json"
        if path.exists():
            continue
        prompt = fase2_v2(transcript) + ("" if CONSTRAINED[config] else a3_suffix())
        perf.reset_vram_peak()
        t0 = time.perf_counter()
        out = llm.chat([{"role": "user", "content": prompt}], _sampling(CONSTRAINED[config], seed=k), use_tqdm=False)[0]
        secs = time.perf_counter() - t0
        o = out.outputs[0]
        ok, fail, items = validate_v2(o.text, o.finish_reason)
        res = {"config": config, "entrevista": eid, "rep": k, "valido": ok, "tipo_fallo": fail, "respuestas": items,
               "texto": o.text, "finish_reason": o.finish_reason, "segundos": round(secs, 2),
               "tokens_entrada": len(out.prompt_token_ids), "tokens_salida": len(o.token_ids),
               "modelo": cfg.model, "revision": getattr(cfg, "revision", None) or getattr(cfg, "code_revision", None),
               "dtype": str(cfg.dtype), "max_model_len": cfg.max_model_len, "restringido": CONSTRAINED[config],
               "temperature": TEMPERATURE, "seed": k, "n_trozos": len(chunks), "vllm": version("vllm")}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        perf.log(f"5_4_{config}", "llm_local_fase2_v2", eid, secs, tokens_entrada=res["tokens_entrada"],
                 tokens_salida=res["tokens_salida"], dispositivo="cuda", nota=f"valido={ok};fallo={fail};rep={k}")
