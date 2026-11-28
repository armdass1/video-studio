"""Original, synthesised music and cartoon sound effects for the kids' features (numpy, via core.audio).

Nothing here samples or quotes an existing song: melodies are generated from a seeded random walk on the
major pentatonic scale over simple I-IV-V style chord loops."""
from __future__ import annotations

import math
import random

import numpy as np

from ..core import audio

SR = audio.SR


def midi_hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


def _t(seconds: float) -> np.ndarray:
    return np.arange(int(seconds * SR)) / SR


def _sweep(f0: float, f1: float, seconds: float, curve: float = 1.0) -> np.ndarray:
    """Sine whose pitch glides from f0 to f1 (phase-continuous)."""
    t = _t(seconds)
    u = (t / max(seconds, 1e-6)) ** curve
    f = f0 * (f1 / f0) ** u
    return np.sin(2 * np.pi * np.cumsum(f) / SR).astype(np.float32)


def _band(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (audio.lowpass(x, hi) - audio.lowpass(x, lo)).astype(np.float32)


# ------------------------------------------------------------------------------------------------- percussion
def kick(vol=0.8) -> np.ndarray:
    x = _sweep(140, 48, 0.22, 0.4) * np.exp(-_t(0.22) * 16)
    return (x * vol).astype(np.float32)


def clap(vol=0.5, seed=1) -> np.ndarray:
    n = audio.noise(0.2, "white", seed)
    t = _t(0.2)
    env = np.exp(-t * 28)
    for k in (0.0, 0.011, 0.022):  # three tiny hand slaps, like a real clap
        env += (t >= k) * np.exp(-np.clip(t - k, 0, None) * 180) * 0.8
    return (_band(n * env, 700, 6000) * vol * 1.6).astype(np.float32)


def shaker(vol=0.15, seed=2) -> np.ndarray:
    n = audio.noise(0.07, "white", seed)
    t = _t(0.07)
    env = np.sin(np.pi * t / 0.07) ** 2
    return (_band(n * env, 5000, 14000) * vol).astype(np.float32)


# ---------------------------------------------------------------------------------------------- sound effects
def sfx(kind: str, seed: int = 0) -> np.ndarray:
    """Cartoon sound effects: boing, pop, giggle, chirp, whee, thud, clap."""
    rng = random.Random(seed)
    if kind == "boing":
        d = 0.55
        t = _t(d)
        f = 150 * (1 + 1.6 * (1 - np.exp(-t * 10))) * (1 + 0.12 * np.sin(2 * np.pi * 16 * t) * np.exp(-t * 4))
        x = np.sin(2 * np.pi * np.cumsum(f) / SR) + 0.3 * np.sin(4 * np.pi * np.cumsum(f) / SR)
        return (x * np.exp(-t * 5.5) * 0.45).astype(np.float32)
    if kind == "pop":
        x = _sweep(rng.uniform(800, 1000), 260, 0.07, 0.6) * np.exp(-_t(0.07) * 40)
        return (x * 0.5).astype(np.float32)
    if kind == "thud":
        return (_sweep(130, 60, 0.16) * np.exp(-_t(0.16) * 22) * 0.45).astype(np.float32)
    if kind == "giggle":
        out = np.zeros(int(0.75 * SR), np.float32)
        base = rng.uniform(820, 1000)
        for i in range(6):
            d = 0.07
            f0 = base * (1.0 + 0.06 * (i % 2)) * (1 - 0.03 * i)
            t = _t(d)
            x = _sweep(f0 * 1.15, f0 * 0.85, d) * np.sin(np.pi * t / d) ** 2
            x = x + 0.35 * _sweep(f0 * 2.3, f0 * 1.7, d) * np.sin(np.pi * t / d) ** 2
            out = audio.place(out, (x * 0.32 * (1 - 0.08 * i)).astype(np.float32), i * 0.105)
        return out
    if kind == "chirp":
        out = np.zeros(int(0.3 * SR), np.float32)
        for i in range(2):
            d = 0.09
            x = _sweep(1300, 2300, d, 0.7) * np.sin(np.pi * _t(d) / d)
            out = audio.place(out, (x * 0.22).astype(np.float32), i * 0.12)
        return out
    if kind == "whee":
        d = 0.65
        t = _t(d)
        f = 500 * (3.0 ** (t / d)) * (1 + 0.025 * np.sin(2 * np.pi * 7 * t))
        x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * t / d) ** 0.6
        return (x * 0.25).astype(np.float32)
    if kind == "clap":
        return clap(0.35, seed)
    return np.zeros(1, np.float32)


def add_sfx(track: np.ndarray, events: list, gain=1.0) -> np.ndarray:
    for i, e in enumerate(events):
        clip = sfx(e["kind"], i)
        track = audio.place(track, clip * gain, max(0.0, e["t"]))
    return track


# ---------------------------------------------------------------------------------------------------- harmony
PENTA = [0, 2, 4, 7, 9]                 # major pentatonic degrees
CHORDS = {"I": (0, [0, 4, 7]), "IV": (5, [0, 4, 7]), "V": (7, [0, 4, 7]), "vi": (9, [0, 3, 7]),
          "ii": (2, [0, 3, 7])}
LOOPS = [["I", "V", "vi", "IV"], ["I", "IV", "V", "I"], ["I", "vi", "IV", "V"], ["I", "IV", "I", "V"]]


def strum(chord_midis, seconds, vol=0.16, up=False, gap=0.012) -> np.ndarray:
    """Ukulele-style strum: the strings sound one after another a few ms apart."""
    out = np.zeros(int((seconds + gap * 5) * SR), np.float32)
    notes = list(chord_midis)[::-1] if up else list(chord_midis)
    for i, m in enumerate(notes):
        out = audio.place(out, audio.tone(midi_hz(m), seconds, "pluck", vol), i * gap)
    return out


def ukulele_voicing(root_pc: int, intervals) -> list:
    """Four 'strings' around middle C: chord tones folded into C4..A4 with the root doubled."""
    pcs = [(root_pc + i) % 12 for i in intervals] + [root_pc % 12]
    return sorted(60 + ((p - 0) % 12) for p in pcs)


def pick_melody_note(prev: int, chord_pcs, rng, lo=67, hi=84, key=0) -> int:
    """Next pentatonic note near prev (MIDI), favouring small steps and chord tones."""
    cands = [m for m in range(lo, hi + 1) if (m - key) % 12 in PENTA]
    weights = []
    for m in cands:
        w = math.exp(-abs(m - prev) / 2.6)
        if (m % 12) in chord_pcs:
            w *= 2.2
        if m == prev:
            w *= 0.45
        weights.append(w)
    return rng.choices(cands, weights)[0]


# -------------------------------------------------------------------------------------------- cartoon backing
def cartoon_music(seconds: float, seed: int = 0, bpm: float | None = None):
    """Bouncy original tune: xylophone melody, ukulele off-beat strums, bass and soft percussion.
    Returns (mono float32 track exactly `seconds` long, beat times)."""
    rng = random.Random(seed)
    bpm = bpm or rng.choice([112, 116, 120, 124])
    beat = 60.0 / bpm
    key = rng.choice([0, 2, 5, 7])
    loop = rng.choice(LOOPS)
    n_beats = int(seconds / beat) + 2
    beats = [i * beat for i in range(n_beats)]
    bars = n_beats // 4 + 1
    track = np.zeros(int((seconds + 2) * SR), np.float32)
    # a 2-bar motif repeated with a small change -> catchy
    motif, prev = [], 72 + key
    for bar in range(2):
        root, iv = CHORDS[loop[bar]]
        pcs = {(key + root + i) % 12 for i in iv}
        for slot in range(8):
            if slot in (3, 7) and rng.random() < 0.6:
                motif.append(None)
                continue
            prev = pick_melody_note(prev, pcs, rng, 67 + key, 84 + key, key)
            motif.append(prev)
    answer = list(motif)
    answer[-2:] = [72 + key, None]
    kk, cl, sh = kick(0.55), clap(0.28), shaker(0.11)
    for bar in range(bars):
        t0 = bar * 4 * beat
        if t0 > seconds:
            break
        root, iv = CHORDS[loop[bar % len(loop)]]
        rpc = key + root
        chord = ukulele_voicing(rpc, iv)
        for b in range(4):
            tb = t0 + b * beat
            if b in (0, 2):
                track = audio.place(track, kk, tb)
            else:
                track = audio.place(track, cl, tb)
            track = audio.place(track, strum(chord, beat * 0.45, 0.10, up=b % 2 == 1), tb + beat * 0.5)
            track = audio.place(track, sh, tb + beat * 0.5)
            track = audio.place(track, sh * 0.6, tb)
            bass_m = 36 + (rpc % 12) + (7 if b == 2 else 0)
            track = audio.place(track, audio.tone(midi_hz(bass_m), beat * 0.8, "bass", 0.42), tb)
            if b in (1, 3):
                track = audio.place(track, audio.tone(midi_hz(bass_m + 12), beat * 0.3, "bass", 0.22),
                                    tb + beat * 0.5)
        phrase = motif if (bar // 2) % 2 == 0 else answer
        half = phrase[(bar % 2) * 8:(bar % 2) * 8 + 8]
        for s, m in enumerate(half):
            if m is None:
                continue
            ts = t0 + s * beat / 2
            track = audio.place(track, audio.tone(midi_hz(m), beat * 0.9, "bell", 0.30), ts)
            track = audio.place(track, audio.tone(midi_hz(m - 12), beat * 0.45, "pluck", 0.08), ts)
    track = audio.fit(track, seconds)
    return audio.fade(audio.normalize(track, 0.8), 0.05, min(1.2, seconds * 0.15)), beats


def ambience(seconds: float, setting: str, seed: int = 0) -> np.ndarray:
    """Gentle background bed when music is off: soft air/water noise plus little bird chirps outdoors."""
    rng = random.Random(seed)
    watery = setting in ("beach", "ocean", "waterfall")
    bed = audio.lowpass(audio.noise(seconds, "pink", seed), 900 if watery else 400) * (0.18 if watery else 0.06)
    if watery:
        t = _t(seconds)[: len(bed)]
        bed = bed * (0.6 + 0.4 * np.sin(2 * np.pi * t / 4.5)).astype(np.float32)
    if setting not in ("ocean", "bedroom", "night"):
        tt = rng.uniform(0.3, 1.0)
        while tt < seconds - 0.4:
            bed = audio.place(bed, sfx("chirp", rng.randint(0, 99)) * 0.5, tt)
            tt += rng.uniform(1.4, 3.2)
    return audio.fit(bed.astype(np.float32), seconds)
