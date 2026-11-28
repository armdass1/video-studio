"""Audio as numpy float32 arrays (mono, -1..1) at SR Hz: synthesis, mixing and WAV files."""
import wave
from pathlib import Path

import numpy as np

SR = 44100
NOTE = {n: i for i, n in enumerate(["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"])}


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SR), np.float32)


def freq(note: str) -> float:
    """'C4', 'F#5' -> Hz."""
    name, octave = note[:-1], int(note[-1])
    return 440.0 * 2 ** ((NOTE[name] + 12 * (octave + 1) - 69) / 12)


def envelope(n: int, attack=0.01, decay=0.3, sustain=0.0) -> np.ndarray:
    t = np.arange(n) / SR
    a = np.clip(t / max(attack, 1e-4), 0, 1)
    return (a * (sustain + (1 - sustain) * np.exp(-t / max(decay, 1e-4)))).astype(np.float32)


def tone(f: float, seconds: float, kind: str = "pluck", vol: float = 0.4) -> np.ndarray:
    """Simple instruments: 'pluck' (ukulele-ish), 'bell' (xylophone-ish), 'pad', 'bass'."""
    n = int(seconds * SR)
    t = np.arange(n) / SR
    if kind == "bell":
        w = np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * f * 3.9 * t) * np.exp(-t * 8)
        e = envelope(n, 0.002, 0.25)
    elif kind == "pad":
        w = sum(np.sin(2 * np.pi * f * k * t) / k for k in (1, 2, 3))
        e = envelope(n, 0.3, 2.0, 0.6)
    elif kind == "bass":
        w = np.sin(2 * np.pi * f * t) + 0.2 * np.sin(4 * np.pi * f * t)
        e = envelope(n, 0.01, 0.4, 0.3)
    else:  # pluck
        w = sum(np.sin(2 * np.pi * f * k * t) * (0.6 ** k) for k in range(1, 6))
        e = envelope(n, 0.003, 0.35)
    return (w * e * vol).astype(np.float32)


def noise(seconds: float, color: str = "white", seed: int | None = None) -> np.ndarray:
    """white / pink / brown noise, normalised to about -1..1."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    x = rng.standard_normal(n).astype(np.float32)
    if color in ("pink", "brown"):
        spec = np.fft.rfft(x)
        f = np.fft.rfftfreq(n, 1 / SR)
        f[0] = f[1]
        spec /= np.sqrt(f) if color == "pink" else f
        x = np.fft.irfft(spec, n).astype(np.float32)
    return x / (np.max(np.abs(x)) + 1e-9)


def lowpass(x: np.ndarray, cutoff: float) -> np.ndarray:
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    spec[f > cutoff] *= 0.0
    return np.fft.irfft(spec, len(x)).astype(np.float32)


def place(track: np.ndarray, clip: np.ndarray, at_seconds: float) -> np.ndarray:
    """Add clip into track starting at a time, growing the track if needed."""
    i = int(at_seconds * SR)
    if i + len(clip) > len(track):
        track = np.concatenate([track, np.zeros(i + len(clip) - len(track), np.float32)])
    track[i:i + len(clip)] += clip
    return track


def fit(x: np.ndarray, seconds: float) -> np.ndarray:
    n = int(seconds * SR)
    return x[:n] if len(x) >= n else np.concatenate([x, np.zeros(n - len(x), np.float32)])


def fade(x: np.ndarray, fade_in: float = 0.5, fade_out: float = 1.0) -> np.ndarray:
    x = x.copy()
    a, b = int(fade_in * SR), int(fade_out * SR)
    if a:
        x[:a] *= np.linspace(0, 1, min(a, len(x)), dtype=np.float32)[: len(x[:a])]
    if b:
        x[-b:] *= np.linspace(1, 0, min(b, len(x)), dtype=np.float32)[-len(x[-b:]):]
    return x


def normalize(x: np.ndarray, peak: float = 0.9) -> np.ndarray:
    m = float(np.max(np.abs(x))) if len(x) else 0.0
    return (x * (peak / m)).astype(np.float32) if m > 0 else x


def write_wav(path: str | Path, x: np.ndarray) -> Path:
    x = np.clip(x, -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((x * 32767).astype("<i2").tobytes())
    return Path(path)


def read_wav(path: str | Path) -> np.ndarray:
    """Reads any audio file via ffmpeg into mono float32 at SR."""
    import subprocess
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                       stdin=subprocess.DEVNULL, capture_output=True, timeout=600)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode(errors="replace")[-400:])
    return np.frombuffer(p.stdout, np.float32).copy()
