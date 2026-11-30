"""Línea base del TFG de Isaac: openai-whisper 'small', pero con language="es".

El original (legacy/isaac/pipeline_transcripcion_extracto.py) transcribía en
inglés; aquí se fuerza español para cuantificar la degradación de los modelos
pequeños frente a large-v3 (Tabla 1 del artículo). Solo se usa para el WER.

Uso: python -m arraigo.whisper_small audio.wav --out results/5_1/raw/whisper_small
"""
import argparse
import json
from pathlib import Path

from arraigo import perf
from arraigo.audio import duration_seconds


def run(audio_path, out_dir, model_name="small", language="es", device=None, experimento="5_1_whisper_small",
        seed=1234):
    import torch
    import whisper
    audio_path, out_dir = Path(audio_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dur = duration_seconds(audio_path)
    perf.reset_vram_peak()
    with perf.timed() as t:
        # Parámetros por defecto de transcribe(), como en el TFG de Isaac. El fallback de
        # temperatura muestrea con el RNG de torch, así que se fija la semilla.
        torch.manual_seed(seed)
        model = whisper.load_model(model_name, device=device)
        res = model.transcribe(str(audio_path), language=language, fp16=(device == "cuda"))
    perf.log(experimento, "asr_whisper_small", audio_path.stem, t["s"], dur, dispositivo=device,
             nota=model_name)
    out = {"meta": {"modelo": f"openai-whisper:{model_name}", "language": language, "device": device, "seed": seed,
                    "segundos": t["s"], "duracion_s": dur},
           "segments": [{"start": s["start"], "end": s["end"], "text": s["text"].strip()} for s in res["segments"]]}
    (out_dir / f"{audio_path.stem}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("audio")
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="small")
    p.add_argument("--device")
    a = p.parse_args()
    run(a.audio, a.out, a.model, device=a.device)


if __name__ == "__main__":
    main()
