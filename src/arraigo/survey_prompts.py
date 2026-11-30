"""Prompts del 5.4. Se escriben también en results/5_4/prompts/ (entregable) con write_prompt_files().

- fase2_v2: mismo prompt para la Vía A (A1-A3) y la Vía B (B1, B2, B4). Combina el prompt_f2 del script 5
  (analista cualitativo, transcripción como contexto) con las reglas de evidencia del script 3.
- script3: literal del script 3 del TFG (extraccion_gemini.py, págs. 89-91), un prompt por hablante.
- A3 añade solo "responde en JSON" con el formato de ejemplo, sin decodificación restringida.
"""
from pathlib import Path

from arraigo.survey_schemas import load_questions


def questions_block(questions=None):
    qs = questions or load_questions()
    return "\n".join(f"{q['id']}. {q['pregunta']}" for q in qs)


def fase2_v2(transcripcion, questions=None):
    return (
        "Eres un analista de datos cualitativos. Basándote en la siguiente transcripción de una entrevista biográfica "
        "para el proyecto ArraigoAI-CM, responde a las 20 preguntas del formulario de integración sobre la persona "
        "entrevistada (no sobre quien entrevista).\n"
        "Para CADA una de las 20 preguntas devuelve exactamente un elemento con:\n"
        "- item_id: el número de la pregunta (1 a 20).\n"
        "- respuesta: la respuesta, concisa pero precisa.\n"
        "- tipo_evidencia: \"explicito\" si la persona lo dice directamente; \"inferido\" si se puede deducir del contexto "
        "con alta confianza; \"no_mencionado\" si no hay información suficiente (en ese caso, respuesta vacía).\n"
        "- cita: un fragmento literal de la transcripción que apoye la respuesta (vacío si no_mencionado).\n"
        "No inventes información que no esté en la transcripción.\n\n"
        f"PREGUNTAS DEL FORMULARIO:\n{questions_block(questions)}\n\n"
        f"TRANSCRIPCIÓN:\n{transcripcion}"
    )


A3_SUFFIX = (
    "\n\nResponde SOLO con JSON válido, sin markdown ni texto adicional, con este formato:\n"
    '{"respuestas": [{"item_id": 1, "respuesta": "...", "tipo_evidencia": "explicito|inferido|no_mencionado", '
    '"cita": "..."}, ...]}'
)


def script3(transcripcion_texto, speaker, questions=None):
    """Literal del script 3 (extraer_respuestas_gemini)."""
    preguntas_str = "\n".join(f"{i + 1}. {q['pregunta']}" for i, q in enumerate(questions or load_questions()))
    return f"""Eres un experto en análisis de entrevistas migratorias para un proyecto de investigación académica sobre repoblación rural en España.
A continuación tienes la transcripción de lo que dijo {speaker} durante una entrevista o vídeo.
Tu tarea es extraer, SOLO a partir de lo que se dice explícita o implícitamente en el texto, las respuestas a las siguientes preguntas del formulario de integración.
Instrucciones:
- Si la respuesta se menciona directamente, extráela textualmente
- Si se puede inferir con alta confianza, indícalo con "Inferido: ..."
- Si no hay información suficiente, escribe "No mencionado"
- Sé conciso pero preciso
- Responde SOLO con JSON válido, sin markdown, sin backticks, sin texto adicional
TRANSCRIPCIÓN DE {speaker}:
{transcripcion_texto}
PREGUNTAS DEL FORMULARIO:
{preguntas_str}
Formato de respuesta esperado:
{{"1": "respuesta", "2": "respuesta", ...}}"""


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


def write_prompt_files(out_dir="results/5_4/prompts"):
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / "fase2_v2.txt").write_text(fase2_v2("{TRANSCRIPCION}"), encoding="utf-8")
    (d / "a3_sin_restriccion.txt").write_text(fase2_v2("{TRANSCRIPCION}") + A3_SUFFIX, encoding="utf-8")
    (d / "script3_original.txt").write_text(script3("{TRANSCRIPCION_DEL_HABLANTE}", "{SPEAKER}"), encoding="utf-8")
    from arraigo.gemini_agentic import prompt_f1
    (d / "fase1_bloque_5min.txt").write_text(prompt_f1(0, 5), encoding="utf-8")
