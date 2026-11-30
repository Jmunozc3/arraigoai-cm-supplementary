"""results/5_1/dataset_manifest.csv: una fila por archivo de audio evaluado (Tabla 2 del artículo)."""
import csv
from pathlib import Path

MANIFEST = Path("results/5_1/dataset_manifest.csv")
FIELDS = ["id", "origen", "uso", "duracion_s", "n_hablantes", "solapamiento_pct", "n_enunciados",
          "audio", "referencia", "referencia_rttm", "nota"]


def read(path=MANIFEST):
    with Path(path).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def replace_rows(uso, new_rows, path=MANIFEST):
    """Sustituye todas las filas con ese 'uso' (WER, DER...) por new_rows."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    old = [r for r in read(path) if r["uso"] != uso] if path.exists() else []
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(old + list(new_rows))


def overlap_pct(annotation):
    """% del tiempo de habla con 2 o más hablantes simultáneos (pyannote Annotation)."""
    speech = annotation.get_timeline().support().duration()
    if not speech:
        return 0.0
    ov = annotation.get_overlap().duration()
    return round(100 * ov / speech, 2)
