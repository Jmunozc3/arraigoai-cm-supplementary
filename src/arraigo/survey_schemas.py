"""Esquemas y validación del 5.4 (cuestionario de 20 ítems).

- Phase2ResponseV2: el artículo dice que la Fase 2 rellena las 20 preguntas con explicito | inferido |
  no_mencionado; el Phase2Response del script 5 no las contiene (discrepancia #32). Mismo esquema para la
  Vía A (decodificación restringida) y la Vía B (response_schema).
- validate_v2 / validate_script3: clasifican cada salida como válida o en un tipo de fallo:
  JSONDecodeError | truncamiento | n_items_incorrecto | enum_invalido | esquema_invalido.
"""
import json
from pathlib import Path
from typing import List, Literal

from pydantic import BaseModel, Field, ValidationError

N_ITEMS = 20
TIPOS = ("explicito", "inferido", "no_mencionado")


class ItemRespuesta(BaseModel):
    item_id: int = Field(description="Número de la pregunta, de 1 a 20")
    respuesta: str = Field(description="Respuesta extraída; vacía si no se menciona")
    tipo_evidencia: Literal["explicito", "inferido", "no_mencionado"] = Field(
        description="explicito: lo dice directamente; inferido: se deduce del contexto; no_mencionado: no hay información")
    cita: str = Field(description="Fragmento literal de la transcripción que apoya la respuesta; vacío si no_mencionado")


class Phase2ResponseV2(BaseModel):
    respuestas: List[ItemRespuesta] = Field(description="Exactamente 20 respuestas, una por pregunta, con item_id de 1 a 20")


def load_questions(path="config/cuestionario_20.yaml"):
    import yaml
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))["items"]


def _truncated(finish_reason):
    return str(finish_reason or "").upper().split(".")[-1] in ("MAX_TOKENS", "LENGTH")


def validate_v2(text, finish_reason=None):
    """Devuelve (valido, tipo_fallo, respuestas_por_item | None)."""
    if _truncated(finish_reason):
        return False, "truncamiento", None
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return False, "JSONDecodeError", None
    try:
        parsed = Phase2ResponseV2.model_validate(data)
    except ValidationError as e:
        enum = any(err.get("type") in ("literal_error", "enum") for err in e.errors())
        return False, "enum_invalido" if enum else "esquema_invalido", None
    # Pydantic comprueba los tipos. Aquí verificamos que cada pregunta tenga una sola respuesta.
    ids = [r.item_id for r in parsed.respuestas]
    if len(ids) != N_ITEMS or sorted(ids) != list(range(1, N_ITEMS + 1)):
        return False, "n_items_incorrecto", None
    return True, "", {r.item_id: r.model_dump() for r in parsed.respuestas}


def tipo_from_script3(value):
    """Script 3 codifica el tipo dentro del texto: "No mencionado" / "Inferido: ..." / texto explícito."""
    v = (value or "").strip()
    if not v or v.lower().startswith("no mencionado"):
        return "no_mencionado", ""
    if v.lower().startswith("inferido"):
        return "inferido", v.split(":", 1)[1].strip() if ":" in v else v
    return "explicito", v


def validate_script3(text, finish_reason=None):
    """Formato del script 3: {"1": "...", ..., "20": "..."} parseado con json.loads directo (sin limpieza)."""
    if _truncated(finish_reason):
        return False, "truncamiento", None
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return False, "JSONDecodeError", None
    if not isinstance(data, dict) or sorted(data, key=lambda k: int(k) if str(k).isdigit() else 0) != [str(i) for i in range(1, N_ITEMS + 1)]:
        return False, "n_items_incorrecto", None
    out = {}
    for k, v in data.items():
        tipo, resp = tipo_from_script3(v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
        out[int(k)] = {"item_id": int(k), "respuesta": resp, "tipo_evidencia": tipo, "cita": ""}
    return True, "", out
