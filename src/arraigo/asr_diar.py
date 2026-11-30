"""Vía A en batch: WhisperX large-v3 + alineación wav2vec2 + pyannote.

Misma lógica que legacy/adrian/DIARIZACION/diarizacionwhisperxV3_selector_archivo.py
(large-v3, float16, batch_size=16, language="es", align con
return_char_alignments=False, DiarizationPipeline + assign_word_speakers), con
estos cambios:
  * sin input(): argumentos por línea de comandos y rutas relativas;
  * la caché JSON se CONSERVA (el original la borraba) e incluye palabras,
    hablantes y tiempos; además se exporta el RTTM de la diarización;
  * dispositivo y compute_type configurables (en GPU: cuda/float16, como el TFG);
  * --no-diarize para medir solo ASR.

Uso:
  python -m arraigo.asr_diar audio.wav --out results/5_1/raw/via_a_known \
      --num-speakers 2
  python -m arraigo.asr_diar audio.wav --out ... --min-speakers 1 --max-speakers 6
"""
import argparse
import gc
import json
import os
from pathlib import Path

import numpy as np

# Parches del original (zona de parches del script 1)
if not hasattr(np, "NaN"):
    np.NaN = np.nan
import torchaudio  # noqa: E402
if not hasattr(torchaudio, "set_audio_backend"):
    torchaudio.set_audio_backend = lambda x: None

import torch  # noqa: E402

from arraigo import perf  # noqa: E402
from arraigo.audio import duration_seconds  # noqa: E402

SR = 16000
DIAR_MODEL = "pyannote/speaker-diarization-3.1"  # el artículo dice 3.1; whisperx 3.8 usa community-1 por defecto


def write_rttm(turns, uri, path):
    """turns: iterable de (start, end, speaker)."""
    with open(path, "w", encoding="utf-8") as f:
        for start, end, spk in turns:
            dur = end - start
            if dur > 0:
                f.write(f"SPEAKER {uri} 1 {start:.3f} {dur:.3f} <NA> <NA> {spk} <NA> <NA>\n")


def _pkg_version(name):
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version(name)
    except PackageNotFoundError:
        return "desconocida"


def _align_model_name(lang):
    """ID del modelo wav2vec2 que whisperx elige por defecto para el idioma."""
    from whisperx import alignment
    for table in ("DEFAULT_ALIGN_MODELS_TORCH", "DEFAULT_ALIGN_MODELS_HF"):
        name = getattr(alignment, table, {}).get(lang)
        if name:
            return f"{table}:{name}"
    return "desconocido"


def _free(device):
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


def run(audio_path, out_dir, model_name="large-v3", device="cuda", compute_type="float16",
        batch_size=16, language="es", diarize=True, num_speakers=None, min_speakers=None,
        max_speakers=None, experimento="5_1_via_a", hf_token=None, diar_model=DIAR_MODEL):
    """Genera la caché JSON y la transcripción TXT de un audio. Con diarización, genera también su RTTM."""
    import whisperx
    audio_path = Path(audio_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    uri = audio_path.stem
    dur = duration_seconds(audio_path)
    meta = {"audio": str(audio_path), "duracion_s": dur, "modelo_asr": model_name,
            "device": device, "compute_type": compute_type, "batch_size": batch_size,
            "language": language, "num_speakers": num_speakers,
            "min_speakers": min_speakers, "max_speakers": max_speakers,
            "whisperx_version": _pkg_version("whisperx"), "pyannote_audio_version": _pkg_version("pyannote.audio"),
            "torch_version": torch.__version__, "tiempos_s": {}}

    audio = whisperx.load_audio(str(audio_path))

    # --- 1. Transcripción ---
    perf.reset_vram_peak()
    with perf.timed() as t:
        model = whisperx.load_model(model_name, device, compute_type=compute_type, language=language)
        result = model.transcribe(audio, batch_size=batch_size)
        del model
        _free(device)
    lang = result["language"]
    meta["tiempos_s"]["transcripcion"] = t["s"]
    perf.log(experimento, "asr_transcripcion", uri, t["s"], dur, dispositivo=f"{device}/{compute_type}",
             nota=model_name)

    # La alineación usa el idioma devuelto por ASR y refina las marcas temporales por palabra.
    perf.reset_vram_peak()
    with perf.timed() as t:
        model_a, metadata = whisperx.load_align_model(language_code=lang, device=device)
        result = whisperx.align(result["segments"], model_a, metadata, audio, device=device,
                                return_char_alignments=False)
        meta["modelo_alineacion"] = _align_model_name(lang)
        del model_a
        _free(device)
    meta["tiempos_s"]["alineacion"] = t["s"]
    perf.log(experimento, "asr_alineacion", uri, t["s"], dur, dispositivo=device)

    # --- 3. Diarización ---
    turns = []
    if diarize:
        from whisperx.diarize import DiarizationPipeline
        token = hf_token or os.environ["HF_TOKEN"]
        kw = {}
        # Los dos límites iguales representan la condición experimental con número de hablantes conocido.
        if num_speakers:
            kw = {"min_speakers": num_speakers, "max_speakers": num_speakers}
        else:
            if min_speakers:
                kw["min_speakers"] = min_speakers
            if max_speakers:
                kw["max_speakers"] = max_speakers
        perf.reset_vram_peak()
        with perf.timed() as t:
            try:  # el script 1 usa token=; versiones anteriores de whisperx usan use_auth_token=
                diarize_model = DiarizationPipeline(model_name=diar_model, token=token, device=torch.device(device))
            except TypeError:
                diarize_model = DiarizationPipeline(model_name=diar_model, use_auth_token=token, device=torch.device(device))
            diarize_segments = diarize_model(audio, **kw)
            result = whisperx.assign_word_speakers(diarize_segments, result)
        meta["tiempos_s"]["diarizacion"] = t["s"]
        meta["diarizacion_modelo"] = diar_model
        perf.log(experimento, "diarizacion", uri, t["s"], dur, dispositivo=device,
                 nota=json.dumps(kw))
        turns = [(float(r.start), float(r.end), str(r.speaker)) for r in diarize_segments.itertuples()]
        write_rttm(turns, uri, out_dir / f"{uri}.rttm")

    # El JSON conserva las marcas temporales y etiquetas que reutilizan la fusión visual y el cuestionario.
    segments = []
    for s in result["segments"]:
        segments.append({
            "start": s.get("start"), "end": s.get("end"), "text": s.get("text", "").strip(),
            "speaker": s.get("speaker"),
            "words": [{k: w.get(k) for k in ("word", "start", "end", "score", "speaker")}
                      for w in s.get("words", [])],
        })
    cache = {"meta": meta, "language": lang, "segments": segments,
             "diarization_turns": [{"start": a, "end": b, "speaker": c} for a, b, c in turns]}
    (out_dir / f"{uri}.json").write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(out_dir / f"{uri}_transcripcion.txt", "w", encoding="utf-8") as f:
        for s in segments:
            f.write(f"[{s['start']:.2f}s - {s['end']:.2f}s] {s['speaker'] or 'UNKNOWN'}: {s['text']}\n")
    total = sum(meta["tiempos_s"].values())
    perf.log(experimento, "via_a_total", uri, total, dur, dispositivo=f"{device}/{compute_type}")
    return cache


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("audio")
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="large-v3")
    p.add_argument("--device", default="cuda")
    p.add_argument("--compute-type", default="float16")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--language", default="es")
    p.add_argument("--no-diarize", action="store_true")
    p.add_argument("--num-speakers", type=int)
    p.add_argument("--min-speakers", type=int)
    p.add_argument("--max-speakers", type=int)
    p.add_argument("--experimento", default="5_1_via_a")
    p.add_argument("--diar-model", default=DIAR_MODEL)
    a = p.parse_args()
    run(a.audio, a.out, a.model, a.device, a.compute_type, a.batch_size, a.language,
        not a.no_diarize, a.num_speakers, a.min_speakers, a.max_speakers, a.experimento, diar_model=a.diar_model)


if __name__ == "__main__":
    main()
