"""Text to speech. Uses ElevenLabs when ELEVENLABS_API_KEY is set, otherwise the free offline espeak-ng voice."""
import subprocess
from pathlib import Path

import httpx

from .. import config
from . import audio

VOICES = {"narrator": "en-us", "kid": "en-us+f4", "woman": "en-us+f3", "man": "en-gb+m3", "old": "en-gb+m7"}


def speak(text: str, out: Path, voice: str = "narrator", speed: int = 160, pitch: int = 50) -> Path:
    """Write speech for `text` to `out` (.wav). Returns the path. Raises on failure."""
    text = " ".join(text.split())
    if not text:
        return audio.write_wav(out, audio.silence(0.3))
    if config.ELEVENLABS_API_KEY:
        try:
            return _elevenlabs(text, out)
        except Exception:
            pass  # fall back to the offline voice rather than failing the whole job
    v = VOICES.get(voice, voice)
    p = subprocess.run(["espeak-ng", "-v", v, "-s", str(speed), "-p", str(pitch), "-w", str(out), text],
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
    if p.returncode != 0:
        raise RuntimeError(f"espeak-ng failed: {p.stderr.strip()}")
    return out


def sing_note(word: str, note_hz: float, seconds: float, out: Path, voice: str = "kid") -> Path:
    """A rough sung syllable: espeak at a pitch near the note, stretched to the note length."""
    pitch = int(max(0, min(99, 50 + 12 * __import__("math").log2(note_hz / 262.0) * 2)))
    raw = out.with_suffix(".raw.wav")
    speak(word, raw, voice=voice, speed=140, pitch=pitch)
    x = audio.read_wav(raw)
    raw.unlink(missing_ok=True)
    return audio.write_wav(out, audio.fade(audio.fit(x, seconds), 0.01, 0.05))


def _elevenlabs(text: str, out: Path) -> Path:
    r = httpx.post(f"https://api.elevenlabs.io/v1/text-to-speech/{config.ELEVENLABS_VOICE_ID}",
                   headers={"xi-api-key": config.ELEVENLABS_API_KEY, "accept": "audio/mpeg"},
                   json={"text": text, "model_id": "eleven_multilingual_v2"}, timeout=120)
    r.raise_for_status()
    mp3 = out.with_suffix(".mp3")
    mp3.write_bytes(r.content)
    audio.write_wav(out, audio.read_wav(mp3))
    mp3.unlink(missing_ok=True)
    return out
