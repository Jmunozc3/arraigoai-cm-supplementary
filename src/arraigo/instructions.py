"""Load model instructions supplied outside the project."""

import json
import os
from functools import lru_cache
from pathlib import Path
from string import Template


@lru_cache(maxsize=1)
def _read(path):
    with Path(path).expanduser().open(encoding="utf-8") as source:
        definitions = json.load(source)
    if not isinstance(definitions, dict):
        raise ValueError("The external instructions file must contain a JSON object.")
    return definitions


def instruction(name, **fields):
    path = os.environ.get("ARRAIGO_INSTRUCTIONS_FILE")
    if not path:
        raise RuntimeError("Set ARRAIGO_INSTRUCTIONS_FILE to the external JSON instructions file.")
    text = _read(path).get(name)
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Missing instruction text for {name!r} in the external file.")
    return Template(text).substitute(fields) if fields else text
