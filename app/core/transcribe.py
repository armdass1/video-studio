"""Speech to text with word timings (faster-whisper), shared by features that caption AI-made audio."""
import subprocess
import threading
from pathlib import Path

import numpy as np

from .. import config

_lock = threading.Lock()
_model = None


def _get_model():
    global _model
    with _lock:
        if _model is None:
            from faster_whisper import WhisperModel
            _model = WhisperModel(config.WHISPER_MODEL, device="cpu", compute_type="int8")
        return _model


def words(media: str | Path, language: str | None = "en") -> list[dict]:
    """[{"word", "start", "end"}] in seconds for the speech or singing in any audio/video file. [] if none or if the
    model can't be loaded. Decodes with ffmpeg (16 kHz mono) and passes samples, avoiding PyAV version issues."""
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", str(media), "-vn", "-f", "f32le", "-ac", "1", "-ar", "16000",
                        "-"], stdin=subprocess.DEVNULL, capture_output=True, timeout=600)
    if p.returncode != 0 or not p.stdout:
        return []
    samples = np.frombuffer(p.stdout, np.float32).copy()
    try:
        model = _get_model()
        segments, _ = model.transcribe(samples, language=language, word_timestamps=True, vad_filter=False)
        out = []
        for seg in segments:
            for w in seg.words or []:
                text = w.word.strip()
                if text:
                    out.append({"word": text, "start": float(w.start), "end": float(w.end)})
        return out
    except Exception:
        return []
