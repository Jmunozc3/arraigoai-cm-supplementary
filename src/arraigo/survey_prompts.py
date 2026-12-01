"""Format the questionnaire and transcript for externally supplied model instructions."""
from pathlib import Path

from arraigo.instructions import instruction
from arraigo.survey_schemas import load_questions


def questions_block(questions=None):
    qs = questions or load_questions()
    return "\n".join(f"{q['id']}. {q['pregunta']}" for q in qs)


def fase2_v2(transcripcion, questions=None):
    return instruction("survey", questions=questions_block(questions), transcript=transcripcion)


def a3_suffix():
    return instruction("survey_unconstrained_suffix")


def script3(transcripcion_texto, speaker, questions=None):
    preguntas = "\n".join(f"{i + 1}. {q['pregunta']}"
                           for i, q in enumerate(questions or load_questions()))
    return instruction("survey_by_speaker", questions=preguntas,
                       transcript=transcripcion_texto, speaker=speaker)


def transcript_from_cache(segments):
    """Formato de la Fase 2 del script 5: [SPEAKER | inicio - fin]: texto (tiempos en segundos de la caché)."""
    return "\n".join(f"[{s.get('speaker', 'SPEAKER_??')} | {s['start']:.1f} - {s['end']:.1f}]: {s['text'].strip()}"
                     for s in segments if s.get("text", "").strip())


def transcript_by_speaker(segments):
    """Formato del script 3: por hablante, [tiempo] texto."""
    out = {}
    for s in segments:
        if s.get("text", "").strip():
            out.setdefault(s.get("speaker", "SPEAKER_??"), []).append(f"[{s['start']:.1f} - {s['end']:.1f}] {s['text'].strip()}")
    return {k: "\n".join(v) for k, v in out.items()}


def write_prompt_files(out_dir):
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / "fase2_v2.txt").write_text(fase2_v2("{TRANSCRIPCION}"), encoding="utf-8")
    (d / "a3_sin_restriccion.txt").write_text(fase2_v2("{TRANSCRIPCION}") + a3_suffix(), encoding="utf-8")
    (d / "script3_original.txt").write_text(script3("{TRANSCRIPCION_DEL_HABLANTE}", "{SPEAKER}"), encoding="utf-8")
    from arraigo.gemini_agentic import prompt_f1
    (d / "fase1_bloque_5min.txt").write_text(prompt_f1(0, 5), encoding="utf-8")
