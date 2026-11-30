"""Normalización de audio (WAV 16 kHz mono) y duración sin depender de mutagen.mp3."""
import json
import subprocess
from pathlib import Path


def to_wav16k(src, dst):
    """Convierte cualquier audio/vídeo a WAV PCM 16 kHz mono con FFmpeg."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(src),
         "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", "-y", str(dst)],
        check=True,
    )
    return dst


def duration_seconds(path):
    """Duración en segundos vía ffprobe (vale para WAV, MP3, MP4...)."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout
    return float(json.loads(out)["format"]["duration"])
