"""Registro común de rendimiento: results/perf_log.csv (una línea por etapa y archivo)."""
import csv
import datetime as dt
import platform
import time
from contextlib import contextmanager
from pathlib import Path

PERF_LOG = Path("results/perf_log.csv")
FIELDS = ["timestamp", "experimento", "etapa", "archivo", "segundos", "duracion_audio_s",
          "rtf", "vram_pico_mb", "tokens_entrada", "tokens_salida", "dispositivo", "host", "nota"]


def _vram_peak_mb():
    """Pico de memoria asignada por PyTorch en CUDA, en MiB. Vacío si no hay medición CUDA."""
    try:
        import torch
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 2**20, 1)
    except ImportError:
        pass
    return ""


def reset_vram_peak():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass


def log(experimento, etapa, archivo, segundos, duracion_audio_s="", tokens_entrada="",
        tokens_salida="", dispositivo="", nota="", path=PERF_LOG):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    # El factor de tiempo real compara segundos de cómputo y segundos de audio.
    rtf = round(segundos / duracion_audio_s, 4) if duracion_audio_s else ""
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({
            "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
            "experimento": experimento, "etapa": etapa, "archivo": archivo,
            "segundos": round(segundos, 3), "duracion_audio_s": duracion_audio_s, "rtf": rtf,
            "vram_pico_mb": _vram_peak_mb(), "tokens_entrada": tokens_entrada,
            "tokens_salida": tokens_salida, "dispositivo": dispositivo,
            "host": platform.node(), "nota": nota,
        })


@contextmanager
def timed():
    """Uso: with timed() as t: ...; luego t["s"] tiene los segundos."""
    box = {}
    t0 = time.perf_counter()
    try:
        yield box
    finally:
        box["s"] = time.perf_counter() - t0
