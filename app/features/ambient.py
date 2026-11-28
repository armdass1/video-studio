"""Rain & ambient: calm, seamless looping videos with their own sound (sleep and study channels).

How it works: one LOOP-second loop is painted (ffmpeg.FrameWriter) and its sound is synthesised (core.audio), then
the two are muxed together. Everything that moves does so in whole cycles of LOOP seconds, so the last frame joins
the first invisibly, and the sound wraps round the same way. The final file repeats that loop with ffmpeg
-stream_loop and copies it (no re-encode), which is why a one-hour video renders in minutes.
"""
import math
import re
import subprocess
import zlib
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from ..core import ai, audio, ffmpeg, safety

NAME = "Rain & ambient"
DESCRIPTION = "Calm, seamless looping scenes (rain, fire, ocean, snow) with their own sound, for sleep and study videos."

LOOP = 12.0          # seconds in one seamless loop
FPS = 24
LOOP_FILE = "loop_av.mov"  # sound inside is uncompressed: AAC padding would leave a gap at every repeat
FLASHES = (3.1, 8.4)  # lightning strikes, seconds into the loop (both finish before the loop ends)

SCENES = {
    "rain-window": "Rain on a window at night",
    "thunderstorm": "Thunderstorm",
    "forest-rain": "Rain in a forest",
    "fireplace": "Cosy fireplace",
    "ocean": "Ocean waves",
    "snow": "Gentle snowfall",
}
SHORT = {
    "rain-window": "Rain on a window",
    "thunderstorm": "Thunderstorm",
    "forest-rain": "Rain in a forest",
    "fireplace": "Cosy fireplace",
    "ocean": "Ocean waves",
    "snow": "Gentle snowfall",
}
AI_CLIP_SECONDS = 8  # the AI makes one clip this long; it is looped to the length the user asked for
# Our own wording for the AI clip, one scene each. _prompt() adds the camera and sound rules to every one.
SCENE_TEXT = {
    "rain-window": "Rain running down the glass of a window at night, soft blurred city lights behind it",
    "thunderstorm": "A dark night sky over rooftops with steady heavy rain and soft lightning far off in the clouds",
    "forest-rain": "Rain falling through a misty forest of tall trees, ripples spreading across a puddle",
    "fireplace": "A cosy stone fireplace with logs burning, flames flickering gently and embers glowing",
    "ocean": "Gentle sea waves rising and falling on a quiet shore at sunset",
    "snow": "Soft snow drifting slowly down past the lit windows of a quiet village at night",
}
SCENE_SOUND = {
    "rain-window": "rain on glass",
    "thunderstorm": "rain and distant thunder",
    "forest-rain": "rain in the leaves",
    "fireplace": "crackling fire",
    "ocean": "waves on the shore",
    "snow": "soft wind",
}
LENGTH_LABEL = {30: "30 seconds", 60: "1 minute", 600: "10 minutes", 1800: "30 minutes", 3600: "1 hour"}

PARAMS = [
    {"name": "scene", "type": "select", "label": "Scene", "default": "rain-window",
     "options": [{"value": k, "label": v} for k, v in SCENES.items()]},
    ai.quality_param("ambient"),
    {"name": "idea", "type": "text", "label": "Extra details (optional)", "default": "", "required": False,
     "help": "Words that adjust the scene, e.g. warm city lights, blue, daytime, heavy, light."},
    {"name": "length", "type": "select", "label": "Length", "default": 60,
     "options": [{"value": k, "label": v} for k, v in LENGTH_LABEL.items()]},
    {"name": "orientation", "type": "select", "label": "Shape", "default": "vertical",
     "options": [{"value": "vertical", "label": "Vertical 9:16 (Shorts)"},
                 {"value": "horizontal", "label": "Horizontal 16:9 (YouTube)"}]},
    {"name": "sound_volume", "type": "number", "label": "Sound volume (0-100)", "default": 80, "min": 0, "max": 100},
]

# ---------------------------------------------------------------- idea words

_TINTS = {"warm": (255, 170, 90), "amber": (255, 170, 60), "orange": (255, 130, 50), "gold": (255, 200, 90),
          "blue": (80, 140, 255), "cool": (150, 200, 255), "teal": (60, 200, 190), "green": (90, 220, 130),
          "pink": (255, 120, 180), "purple": (170, 110, 255), "violet": (150, 90, 230), "red": (255, 70, 60),
          "white": (235, 240, 255)}
_NIGHT = {"night", "nighttime", "midnight", "evening", "dark"}
_DAY = {"day", "daytime", "morning", "noon", "sunny", "bright"}
_HEAVY = {"heavy", "strong", "storm", "stormy", "loud", "intense"}
_LIGHT = {"light", "gentle", "soft", "quiet", "calm", "faint"}


@dataclass
class Mood:
    tint: tuple | None = None
    night: bool = False
    day: bool = False
    heavy: bool = False
    light: bool = False


def _mood(idea: str) -> Mood:
    words = re.findall(r"[a-z]+", idea.lower())
    ws = set(words)
    tint = next((_TINTS[w] for w in words if w in _TINTS), None)
    return Mood(tint=tint, night=bool(ws & _NIGHT), day=bool(ws & _DAY), heavy=bool(ws & _HEAVY),
                light=bool(ws & _LIGHT))


# ---------------------------------------------------------------- drawing helpers

def _img(a) -> Image.Image:
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def _grad(w: int, h: int, stops) -> np.ndarray:
    """Vertical colour gradient, float (h, w, 3). stops: [(position 0..1, (r, g, b)), ...]."""
    pos = [p for p, _ in stops]
    ys = np.linspace(0, 1, h, dtype=np.float32)
    col = np.stack([np.interp(ys, pos, [c[k] for _, c in stops]) for k in range(3)], axis=1).astype(np.float32)
    return np.repeat(col[:, None, :], w, axis=1)


def _mix(a, b, k: float) -> tuple:
    return tuple(int(a[i] * (1 - k) + b[i] * k) for i in range(3))


def _mask(size) -> Image.Image:
    return Image.new("L", size, 0)


def _paint(img: Image.Image, mask: Image.Image, color) -> Image.Image:
    """Paint a colour onto img wherever the mask is bright."""
    return Image.composite(Image.new("RGB", img.size, color), img, mask)


def _edge(y: float, h: float, fade: float) -> float:
    """0 at the top and bottom edges, 1 well inside: lets wrapping things fade in and out instead of popping."""
    return max(0.0, min(1.0, y / fade, (h - y) / fade))


def _speed(k: int, h: int) -> float:
    """Pixels per second for something that crosses the screen k times per loop (so it joins up seamlessly)."""
    return k * h / LOOP


def _noise(rng, h: int, w: int, sigma: float) -> np.ndarray:
    """Soft random field, 0..1, blurred by sigma grid cells."""
    a = (rng.random((h, w)) * 255).astype(np.uint8)
    x = np.asarray(Image.fromarray(a).filter(ImageFilter.GaussianBlur(sigma)), np.float32)
    return (x - x.min()) / (x.max() - x.min() + 1e-6)


def _up(a: np.ndarray, w: int, h: int) -> np.ndarray:
    im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((w, h), Image.Resampling.BICUBIC)
    return np.asarray(im, np.float32) / 255


def _keyframes(rng, count: int, h: int, w: int, sigma: float) -> list:
    """Random fields in -1..1 that are repeated across the loop, so the flicker comes back to where it started."""
    return [(_noise(rng, h, w, sigma) * 2 - 1).astype(np.float32) for _ in range(count)]


def _cyclic(frames: list, t: float) -> np.ndarray:
    """Smoothly blend between keyframes; the last keyframe blends back into the first."""
    k = len(frames)
    p = t / LOOP * k
    i = int(math.floor(p))
    f = p - i
    s = 0.5 - 0.5 * math.cos(math.pi * f)
    return (1 - s) * frames[i % k] + s * frames[(i + 1) % k]


def _conifer(d: ImageDraw.ImageDraw, cx: float, base: float, h: float, w: float, fill) -> None:
    """A spiky pine silhouette: tiers that widen towards the bottom."""
    top, tiers = base - h, 6
    right = []
    for i in range(1, tiers + 1):
        fy = i / tiers
        yb = top + h * fy * 0.92
        hw = w / 2 * (0.25 + 0.75 * fy)
        right.append((cx + hw, yb))
        right.append((cx + hw * 0.55, yb - h * 0.035))
    left = [(2 * cx - x, y) for x, y in reversed(right)]
    d.polygon([(cx, top)] + right + left, fill=fill)


def _trees(img: Image.Image, rng, w: int, h: int, n: int, base: float, hr, wr, col, blur: float = 0.0):
    m = _mask((w, h))
    d = ImageDraw.Draw(m)
    for _ in range(n):
        cx = rng.uniform(-0.03, 1.03) * w
        th = rng.uniform(*hr) * h
        tw = rng.uniform(*wr) * w
        _conifer(d, cx, base * h + rng.uniform(-0.02, 0.02) * h, th, tw, 255)
    if blur:
        m = m.filter(ImageFilter.GaussianBlur(blur))
    return _paint(img, m, col)


def _make_lut() -> np.ndarray:
    """Fire colours: black -> deep red -> orange -> yellow -> pale gold."""
    stops = [(0, (0, 0, 0)), (0.22, (92, 12, 2)), (0.5, (224, 74, 10)), (0.78, (255, 168, 46)), (1, (255, 244, 200))]
    x = np.linspace(0, 1, 256)
    return np.stack([np.interp(x, [p for p, _ in stops], [c[k] for _, c in stops]) for k in range(3)],
                    axis=1).astype(np.float32)


_LUT = _make_lut()


def _flash(t: float):
    """Lightning brightness 0..1 at time t, and which strike it belongs to."""
    best, idx = 0.0, None
    for i, t0 in enumerate(FLASHES):
        dt = t - t0
        if 0 <= dt < 1.6:
            e = math.exp(-dt * 6.0)
            if dt >= 0.22:
                e += 0.55 * math.exp(-(dt - 0.22) * 9.0)
            e = min(1.0, e)
            if e > best:
                best, idx = e, i
    return best, idx


# ---------------------------------------------------------------- scenes
# Each scene class: __init__(w, h, rng, mood) paints everything that does not move, and frame(t) returns a PIL image
# for time t (0 <= t < LOOP). Every moving thing uses speeds and periods that fit whole cycles into LOOP.

class RainWindow:
    def __init__(self, w, h, rng, mood):
        self.w, self.h, self.s = w, h, w / 720
        s = self.s
        if mood.day:
            sky = [(0, (96, 110, 124)), (0.6, (150, 164, 176)), (1, (190, 200, 206))]
        else:
            sky = [(0, (8, 12, 24)), (0.6, (16, 24, 42)), (1, (24, 32, 50))]
        bg = _img(_grad(w, h, sky))
        lights = Image.new("RGB", (w, h), (0, 0, 0))
        d = ImageDraw.Draw(lights)
        palette = [(255, 178, 96), (255, 140, 70), (120, 190, 255), (255, 226, 160), (190, 130, 255), (110, 230, 200)]
        for _ in range(70):
            col = palette[rng.integers(len(palette))]
            if mood.tint:
                col = _mix(col, mood.tint, 0.65)
            r = rng.uniform(0.018, 0.055) * w
            x, y = rng.uniform(0, w), rng.uniform(0.1, 0.72) * h
            k = rng.uniform(0.35, 0.9)
            d.ellipse([x - r, y - r, x + r, y + r], fill=tuple(int(c * k) for c in col))
        bg = ImageChops.add(bg, lights.filter(ImageFilter.GaussianBlur(0.02 * w)))
        # dark street and roofs at the bottom, slightly blurred
        blocks = _mask((w, h))
        bd = ImageDraw.Draw(blocks)
        x = -20.0
        while x < w:
            bw = rng.uniform(40, 110) * s
            bh = rng.uniform(0.10, 0.22) * h
            bd.rectangle([x, h - bh, x + bw, h], fill=255)
            x += bw
        bg = _paint(bg, blocks.filter(ImageFilter.GaussianBlur(2 * s)), (5, 8, 14))
        # static droplets stuck to the glass
        drops = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dd = ImageDraw.Draw(drops)
        for _ in range(240):
            x, y = rng.uniform(0, w), rng.uniform(0, h)
            r = rng.uniform(1.5, 5.0) * s
            dd.ellipse([x - r, y - r * 1.1, x + r, y + r * 1.1], fill=(200, 215, 235, 34), outline=(235, 242, 255, 60))
            dd.ellipse([x - r * 0.55, y - r * 0.85, x - r * 0.15, y - r * 0.35], fill=(255, 255, 255, 150))
        self.bg = Image.alpha_composite(bg.convert("RGBA"), drops).convert("RGB")
        # droplets sliding down, each with a trail: (x, y0, cycles per loop, radius, trail length)
        self.beads = [(rng.uniform(0, w), rng.uniform(0, h), int(rng.integers(1, 3)), rng.uniform(4, 8) * s,
                       rng.uniform(25, 90) * s) for _ in range(26)]
        # faint rain running down the glass: (x, y0, cycles per loop, length, brightness)
        self.streaks = [(rng.uniform(0, w), rng.uniform(0, h), 2, rng.uniform(20, 50) * s, rng.uniform(0.08, 0.2))
                        for _ in range(70)]

    def frame(self, t):
        w, h, s = self.w, self.h, self.s
        trail, bead = _mask((w, h)), _mask((w, h))
        dt, db = ImageDraw.Draw(trail), ImageDraw.Draw(bead)
        for x, y0, k, r, length in self.beads:
            y = (y0 + _speed(k, h) * t) % h
            a = _edge(y, h, 90 * s)
            dt.line([(x, y - length), (x, y)], fill=int(110 * a), width=max(1, round(2 * s)))
            db.ellipse([x - r, y - r * 1.25, x + r, y + r * 1.25], fill=int(235 * a))
        for x, y0, k, length, a0 in self.streaks:
            y = (y0 + _speed(k, h) * t) % h
            dt.line([(x, y - length), (x, y)], fill=int(255 * a0 * _edge(y, h, 60 * s)), width=1)
        img = _paint(self.bg, trail, (160, 182, 210))
        return _paint(img, bead, (240, 246, 255))


class Thunderstorm:
    def __init__(self, w, h, rng, mood):
        self.w, self.h, self.s = w, h, w / 720
        s = self.s
        sky = _grad(w, h, [(0, (4, 6, 14)), (0.6, (16, 19, 30)), (1, (10, 12, 18))])
        # clouds: soft random density, thicker near the top
        acc = np.zeros((h, w), np.float32)
        for sigma, amp in ((5.0, 0.5), (2.2, 0.3), (1.0, 0.2)):
            acc += amp * _up(_noise(rng, h // 16, w // 16, sigma), w, h)
        acc = (acc - acc.min()) / (acc.max() - acc.min())
        yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
        dens = (np.clip((acc - 0.42) / 0.4, 0, 1) ** 1.3 * np.clip(1.15 - yy / 0.75, 0, 1))[..., None]
        dark = sky * (1 - dens) + np.array([44, 48, 64], np.float32) * dens
        lit = sky * 2.0 * (1 - dens) + np.array([170, 178, 206], np.float32) * dens + 12
        # distant hills, the same in both versions
        hill = _mask((w, h))
        pts = [(0, h)]
        for x in range(0, w + 1, max(1, w // 24)):
            pts.append((x, h * 0.9 - h * 0.035 * (1 + math.sin(x * 0.02 / s)) - rng.uniform(0, h * 0.03)))
        pts.append((w, h))
        ImageDraw.Draw(hill).polygon(pts, fill=255)
        self.dark = _paint(_img(dark), hill, (7, 9, 13))
        self.lit = _paint(_img(lit), hill, (9, 11, 16))
        # one branching bolt per strike, drawn only while it flashes
        self.bolts = []
        for _ in FLASHES:
            x = rng.uniform(0.25, 0.75) * w
            pts = [(x, 0.0)]
            y = 0.0
            while y < 0.62 * h:
                y += rng.uniform(0.03, 0.06) * h
                x += rng.uniform(-0.04, 0.04) * w
                pts.append((x, y))
            self.bolts.append(pts)
        n_far = 150 if mood.light else (430 if mood.heavy else 340)
        # rain: (x, y0, cycles per loop, length, brightness)
        self.far = [(rng.uniform(0, w), rng.uniform(0, h), 3, rng.uniform(35, 70) * s, rng.uniform(0.18, 0.34))
                    for _ in range(n_far)]
        self.near = [(rng.uniform(0, w), rng.uniform(0, h), 4, rng.uniform(60, 110) * s, rng.uniform(0.35, 0.55))
                     for _ in range(45)]

    def frame(self, t):
        w, h, s = self.w, self.h, self.s
        f, idx = _flash(t)
        img = Image.blend(self.dark, self.lit, f) if f > 0 else self.dark
        for layer, width, color in ((self.far, 1, (150, 165, 190)), (self.near, max(1, round(2 * s)), (190, 205, 225))):
            m = _mask((w, h))
            d = ImageDraw.Draw(m)
            for x, y0, k, length, a in layer:
                y = (y0 + _speed(k, h) * t) % h
                d.line([(x + 0.18 * length, y - length), (x, y)], fill=int(255 * a * _edge(y, h, 50 * s)), width=width)
            img = _paint(img, m, color)
        if f > 0.3 and idx is not None:
            m = _mask((w, h))
            ImageDraw.Draw(m).line(self.bolts[idx], fill=int(255 * min(1.0, (f - 0.3) * 1.6)),
                                   width=max(2, round(3 * s)), joint="curve")
            img = _paint(img, m, (225, 232, 255))
        return img


class ForestRain:
    def __init__(self, w, h, rng, mood):
        self.w, self.h, self.s = w, h, w / 720
        s, sc = self.s, h / 1280
        mist = (150, 168, 164)
        img = _img(_grad(w, h, [(0, (30, 42, 46)), (0.5, (74, 94, 92)), (1, (44, 58, 54))]))
        ImageDraw.Draw(img).rectangle([0, 0.86 * h, w, h], fill=(16, 24, 22))
        # three rows of trees, each further row hazier, far to near
        img = _trees(img, rng, w, h, 26, 0.68, (0.20, 0.36), (0.05, 0.09), (74, 96, 94), blur=2.0 * s)
        img = Image.blend(img, Image.new("RGB", (w, h), mist), 0.5)
        img = _trees(img, rng, w, h, 18, 0.82, (0.25, 0.42), (0.07, 0.11), (38, 58, 56), blur=1.0 * s)
        img = Image.blend(img, Image.new("RGB", (w, h), mist), 0.25)
        img = _trees(img, rng, w, h, 8, 1.02, (0.55, 0.8), (0.14, 0.2), (14, 26, 26))
        # a puddle at the bottom, with ring ripples drawn over it
        cx, cy, ex, ey = 0.5 * w, 0.93 * h, 0.42 * w, 0.045 * h
        d = ImageDraw.Draw(img)
        d.ellipse([cx - ex, cy - ey, cx + ex, cy + ey], fill=(96, 118, 118))
        d.ellipse([cx - ex * 0.6, cy - ey * 0.55, cx + ex * 0.6, cy + ey * 0.55], fill=(134, 156, 154))
        self.bg = img
        self.ripples = []
        for _ in range(5):
            ang, rr = rng.uniform(0, 2 * math.pi), math.sqrt(rng.uniform(0.05, 0.85))
            self.ripples.append((cx + ex * rr * math.cos(ang), cy + ey * rr * math.sin(ang),
                                 rng.uniform(0.04, 0.09) * w, LOOP / int(rng.integers(2, 4)), rng.uniform(0, LOOP)))
        n = 320 if not mood.light else 180
        # rain: (x, y0, cycles per loop, length, brightness)
        self.streaks = [(rng.uniform(0, w), rng.uniform(0, h), 2, rng.uniform(25, 50) * s, rng.uniform(0.2, 0.35))
                        for _ in range(n)]
        self.sc = sc

    def frame(self, t):
        w, h, s = self.w, self.h, self.s
        m = _mask((w, h))
        d = ImageDraw.Draw(m)
        for cx, cy, rmax, period, phi in self.ripples:
            for off in (0.0, 0.5):
                f = ((t + phi) / period + off) % 1.0
                r = rmax * f
                d.ellipse([cx - r, cy - r * 0.3, cx + r, cy + r * 0.3], outline=int(255 * (1 - f) ** 1.6 * 0.7), width=2)
        img = _paint(self.bg, m, (200, 216, 212))
        m = _mask((w, h))
        d = ImageDraw.Draw(m)
        for x, y0, k, length, a in self.streaks:
            y = (y0 + _speed(k, h) * t) % h
            d.line([(x + 0.12 * length, y - length), (x, y)], fill=int(255 * a * _edge(y, h, 50 * s)), width=1)
        return _paint(img, m, (190, 205, 200))


class Fireplace:
    def __init__(self, w, h, rng, mood):
        self.w, self.h, self.s = w, h, w / 720
        s = self.s
        img = Image.new("RGB", (w, h), (52, 45, 42))
        d = ImageDraw.Draw(img)
        bh = 0.068 * h
        y = -bh
        while y < h:
            x = -rng.uniform(0, 0.2) * w
            while x < w:
                bw = rng.uniform(0.14, 0.24) * w
                c = int(rng.integers(-14, 15))
                d.rectangle([x, y, x + bw, y + bh], fill=(80 + c, 70 + c, 64 + c), outline=(30, 26, 24),
                            width=max(2, round(3 * s)))
                x += bw
            y += bh
        arr = np.asarray(img, np.float32) + rng.normal(0, 5, (h, w, 1)).astype(np.float32)
        img = _img(arr)
        # the firebox: an arch of dark brick
        x1, x2 = 0.2 * w, 0.8 * w
        rr, cy = 0.3 * w, 0.62 * h
        arch = _mask((w, h))
        ad = ImageDraw.Draw(arch)
        ad.ellipse([x1, cy - rr, x2, cy + rr], fill=255)
        ad.rectangle([x1, cy, x2, 0.9 * h], fill=255)
        img = _paint(img, arch, (22, 10, 6))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0.9 * h, w, h], fill=(58, 50, 46))
        for x in range(0, w, int(0.25 * w)):
            d.line([(x, 0.9 * h), (x, h)], fill=(36, 32, 30), width=2)

        def log(x0, y0, x1_, y1_, thick, col):
            d.line([(x0, y0), (x1_, y1_)], fill=col, width=int(thick))
            r = thick / 2
            for px, py in ((x0, y0), (x1_, y1_)):
                d.ellipse([px - r, py - r, px + r, py + r], fill=(col[0] + 40, col[1] + 26, col[2] + 14))
        log(0.32 * w, 0.86 * h, 0.68 * w, 0.84 * h, 0.07 * h, (80, 42, 20))
        log(0.36 * w, 0.80 * h, 0.62 * w, 0.76 * h, 0.06 * h, (100, 54, 26))
        base = np.asarray(img, np.float32)
        yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
        xx = np.linspace(0, 1, w, dtype=np.float32)[None, :]
        glow = np.exp(-(((xx - 0.5) / 0.45) ** 2 + ((yy - 0.72) / 0.42) ** 2))
        self.glow = (glow[..., None] * np.array([255, 110, 40], np.float32) * 0.22)
        base = base + self.glow
        vign = np.clip(1 - 0.5 * (((xx - 0.5) / 0.6) ** 2 + ((yy - 0.5) / 0.7) ** 2), 0.35, 1)
        self.base = (base * vign[..., None]).astype(np.float32)
        # flames: a small noise grid, scaled up
        self.x1, self.x2, self.y1, self.y2 = int(0.3 * w), int(0.7 * w), int(0.42 * h), int(0.86 * h)
        fw, fh = (self.x2 - self.x1) // 4, (self.y2 - self.y1) // 4
        self.k1 = _keyframes(rng, 24, fh, fw, 1.2)
        self.k2 = _keyframes(rng, 24, fh, fw, 0.6)
        hh = np.linspace(0, 1, fh, dtype=np.float32)[:, None]
        xs = np.linspace(-1, 1, fw, dtype=np.float32)[None, :]
        self.env = (hh ** 0.9) * np.exp(-(xs / 0.72) ** 2 * 1.6)
        # glowing embers on the logs, sparks rising from the flames
        self.embers = [(rng.uniform(0.36, 0.64) * w, rng.uniform(0.8, 0.9) * h, rng.uniform(0, 6.28),
                        int(rng.integers(2, 6)), rng.uniform(2, 4) * s) for _ in range(30)]
        self.sparks = [(rng.uniform(0.36, 0.64) * w, rng.uniform(0.5, 0.85) * h, 1, rng.uniform(1.2, 2.2) * s,
                        rng.uniform(0, 6.28)) for _ in range(14)]

    def frame(self, t):
        w, h, s = self.w, self.h, self.s
        n1, n2 = _cyclic(self.k1, t), _cyclic(self.k2, t)
        inten = np.clip(self.env * (0.55 + 0.6 * n1) * (0.7 + 0.5 * n2) * 1.6 - 0.2, 0, 1)
        rgb = _LUT[(inten * 255).astype(np.int32)]
        flame = np.asarray(_img(rgb).resize((self.x2 - self.x1, self.y2 - self.y1), Image.Resampling.BILINEAR),
                           np.float32)
        f = self.base.copy()
        flick = 1 + 0.12 * math.sin(2 * math.pi * 3 * t / LOOP) + 0.06 * math.sin(2 * math.pi * 7 * t / LOOP + 1)
        f += self.glow * (flick - 1)
        f[self.y1:self.y2, self.x1:self.x2] += flame
        img = _img(f)
        layer = Image.new("RGB", (w, h), (0, 0, 0))
        ld = ImageDraw.Draw(layer)
        for x, y, ph, m, r in self.embers:
            b = 0.6 + 0.4 * math.sin(2 * math.pi * m * t / LOOP + ph)
            ld.ellipse([x - r, y - r, x + r, y + r], fill=(int(255 * b), int(110 * b), int(30 * b)))
        img = ImageChops.add(img, layer)
        m = _mask((w, h))
        d = ImageDraw.Draw(m)
        for x0, y0, k, r, ph in self.sparks:
            y = (y0 - _speed(k, h) * t) % h
            x = x0 + 12 * s * math.sin(2 * math.pi * t / LOOP + ph)
            a = _edge(y, h, 0.3 * h) * (0.6 + 0.4 * math.sin(2 * math.pi * 4 * t / LOOP + ph))
            d.ellipse([x - r, y - r, x + r, y + r], fill=int(255 * max(0.0, a)))
        return _paint(img, m, (255, 200, 110))


class Ocean:
    def __init__(self, w, h, rng, mood):
        self.w, self.h = w, h
        s, sc = w / 720, h / 1280
        hz = int(0.58 * h)
        if mood.night:
            sky = [(0, (4, 8, 24)), (0.5, (16, 22, 50)), (1, (40, 46, 80))]
            sea = [(0, (18, 24, 46)), (1, (6, 10, 22))]
            far, near, foam = (28, 36, 64), (6, 12, 28), (170, 180, 210)
        elif mood.day:
            sky = [(0, (74, 140, 220)), (0.6, (170, 214, 240)), (1, (235, 246, 252))]
            sea = [(0, (120, 190, 215)), (1, (30, 90, 140))]
            far, near, foam = (110, 180, 210), (24, 80, 130), (250, 252, 255)
        else:
            sky = [(0, (34, 44, 92)), (0.45, (120, 78, 126)), (0.8, (246, 150, 96)), (1, (255, 184, 120))]
            sea = [(0, (120, 80, 110)), (0.08, (40, 58, 92)), (1, (12, 30, 52))]
            far, near, foam = (70, 80, 120), (14, 30, 56), (240, 236, 236)
        canvas = np.concatenate([_grad(w, hz, sky), _grad(w, h - hz, sea)], axis=0).astype(np.float32)
        yy = np.arange(h, dtype=np.float32)[:, None]
        xx = np.arange(w, dtype=np.float32)[None, :]
        if not mood.night:
            sx, sy, col = (0.8 * w, 0.25 * h, (255, 250, 220)) if mood.day else (0.7 * w, hz, (255, 170, 90))
            g = np.exp(-(((xx - sx) / (0.35 * w)) ** 2 + ((yy - sy) / (0.22 * h)) ** 2))
            canvas += g[..., None] * np.array(col, np.float32) * 0.8
        cimg = _img(canvas)
        if mood.night:
            dr = ImageDraw.Draw(cimg)
            for _ in range(120):
                x, y = rng.uniform(0, w), rng.uniform(0, hz * 0.9)
                dr.ellipse([x - 1.2 * s, y - 1.2 * s, x + 1.2 * s, y + 1.2 * s], fill=(230, 235, 255))
            mx, my, mr = 0.8 * w, 0.18 * h, 0.05 * w
            dr.ellipse([mx - mr, my - mr, mx + mr, my + mr], fill=(236, 240, 250))
        self.canvas = np.asarray(cimg, np.float32).copy()
        self.yy = np.arange(h, dtype=np.float32)[:, None]
        self.speckle = _noise(rng, h, w, 1.5)
        self.layers = []
        n = 6
        for j in range(n):
            f = j / (n - 1)
            base = hz + (h - hz) * (0.04 + 0.9 * f ** 1.6)
            amp = (2 + 26 * f ** 1.3) * sc
            col = _mix(far, near, f)
            self.layers.append((base, amp, 1.5 + 1.1 * j, 2 * math.pi * (1 + j % 2) / LOOP,
                                rng.uniform(0, 6.28), col, foam, (2 + 4 * f) * sc))

    def frame(self, t):
        xs = np.arange(self.w, dtype=np.float32)
        out = self.canvas.copy()
        for base, amp, kx, om, phi, col, foam, foamw in self.layers:
            crest = (base + amp * (np.sin(2 * np.pi * kx * xs / self.w - om * t + phi)
                                   + 0.3 * np.sin(2 * np.pi * 2.7 * kx * xs / self.w + 2 * om * t + 1.7 * phi))
                     ).astype(np.float32)
            d = self.yy - crest[None, :]
            out[d >= 0] = col
            out[(d >= 0) & (d < foamw) & (self.speckle > 0.6)] = foam
        return _img(out)


class Snow:
    def __init__(self, w, h, rng, mood):
        self.w, self.h, self.s = w, h, w / 720
        s = self.s
        ground_y = 0.8 * h
        sky = _grad(w, int(ground_y), [(0, (6, 10, 26)), (0.55, (20, 30, 58)), (1, (52, 66, 96))])
        ground = _grad(w, h - int(ground_y), [(0, (170, 184, 212)), (1, (226, 234, 246))])
        img = _img(np.concatenate([sky, ground], axis=0))
        d = ImageDraw.Draw(img)
        for _ in range(140):
            x, y = rng.uniform(0, w), rng.uniform(0, 0.5 * h)
            d.ellipse([x - s, y - s, x + s, y + s], fill=(170, 180, 210))
        # moon with a soft halo
        mx, my, mr = 0.78 * w, 0.17 * h, 0.045 * w
        halo = _mask((w, h))
        ImageDraw.Draw(halo).ellipse([mx - 3 * mr, my - 3 * mr, mx + 3 * mr, my + 3 * mr], fill=70)
        halo_rgb = _paint(Image.new("RGB", (w, h), (0, 0, 0)), halo.filter(ImageFilter.GaussianBlur(4 * s)),
                          (120, 130, 170))
        img = ImageChops.add(img, halo_rgb)
        d = ImageDraw.Draw(img)
        d.ellipse([mx - mr, my - mr, mx + mr, my + mr], fill=(236, 240, 252))
        img = _trees(img, rng, w, h, 22, 0.7, (0.10, 0.2), (0.05, 0.08), (38, 52, 84), blur=1.5 * s)
        img = _trees(img, rng, w, h, 16, 0.84, (0.16, 0.28), (0.07, 0.11), (18, 30, 50))
        # village with lit windows and a warm glow, standing in the snow in front of the mid trees
        glow_layer = Image.new("RGB", (w, h), (0, 0, 0))
        gd = ImageDraw.Draw(glow_layer)
        hd = ImageDraw.Draw(img)
        for _ in range(4):
            x = rng.uniform(0.12, 0.85) * w
            bw, bh, by = 0.06 * w, rng.uniform(0.05, 0.08) * h, 0.83 * h
            hd.rectangle([x, by - bh, x + bw, by], fill=(26, 34, 52))
            hd.polygon([(x - 0.01 * w, by - bh), (x + bw / 2, by - bh - 0.04 * h), (x + bw + 0.01 * w, by - bh)],
                       fill=(26, 34, 52))
            for wx in (x + 0.15 * bw, x + 0.6 * bw):
                hd.rectangle([wx, by - 0.6 * bh, wx + 0.22 * bw, by - 0.25 * bh], fill=(255, 196, 110))
                gd.ellipse([wx - 6 * s, by - 0.6 * bh - 6 * s, wx + 0.22 * bw + 6 * s, by - 0.25 * bh + 6 * s],
                           fill=(120, 80, 30))
        img = ImageChops.add(img, glow_layer.filter(ImageFilter.GaussianBlur(5 * s)))
        img = _trees(img, rng, w, h, 7, 1.05, (0.45, 0.7), (0.16, 0.22), (7, 12, 20))
        self.bg = img
        # snowflakes in three depths: (count, min size, max size, cycles per loop, brightness, sway, ...)
        self.flakes = []
        for count, rmin, rmax, k, a, amp in ((150, 1.0, 1.8, 1, 0.5, 4), (80, 1.8, 3.0, 1, 0.75, 9),
                                             (18, 3.2, 5.0, 2, 0.8, 18)):
            layer = [(rng.uniform(0, w), rng.uniform(0, h), k, rng.uniform(rmin, rmax) * s,
                      a * rng.uniform(0.6, 1.0), amp * s * rng.uniform(0.5, 1.2), rng.uniform(0, 6.28))
                     for _ in range(count)]
            self.flakes.append(layer)

    def frame(self, t):
        w, h, s = self.w, self.h, self.s
        img = self.bg
        for layer in self.flakes:
            m = _mask((w, h))
            d = ImageDraw.Draw(m)
            for x0, y0, k, r, a, amp, ph in layer:
                y = (y0 + _speed(k, h) * t) % h
                x = x0 + amp * math.sin(2 * math.pi * t / LOOP + ph)
                al = a * _edge(y, h, 40 * s)
                if al > 0.02:
                    d.ellipse([x - r, y - r, x + r, y + r], fill=int(255 * al))
            img = _paint(img, m, (238, 244, 255))
        return img


SCENE_CLASSES = {"rain-window": RainWindow, "thunderstorm": Thunderstorm, "forest-rain": ForestRain,
                 "fireplace": Fireplace, "ocean": Ocean, "snow": Snow}


# ---------------------------------------------------------------- sound
# Every sound is built so that it wraps: filters work on whole loops, and random events that cross the loop edge
# are placed with _wrap_place, so the sound joins up with no click.

def _wrap_place(track: np.ndarray, clip: np.ndarray, at: float) -> np.ndarray:
    n = len(track)
    clip = clip[:n]
    i = int(round(at * audio.SR)) % n
    end = i + len(clip)
    if end <= n:
        track[i:end] += clip
    else:
        track[i:] += clip[: n - i]
        track[: end - n] += clip[n - i:]
    return track


def _ticks(track, rng, secs, count, lo, hi, amp, decay=0.004):
    """Short pitched clicks, like drops hitting a surface."""
    tt = np.arange(int(0.04 * audio.SR)) / audio.SR
    for _ in range(count):
        f = rng.uniform(lo, hi)
        clip = (np.sin(2 * np.pi * f * tt) * np.exp(-tt / decay) * amp * rng.uniform(0.3, 1.0)).astype(np.float32)
        _wrap_place(track, clip, rng.uniform(0, secs))
    return track


def _crackles(track, rng, secs, count, amp):
    """Tiny noise bursts, like wood popping in a fire."""
    for _ in range(count):
        n = int(rng.uniform(0.004, 0.02) * audio.SR)
        env = np.exp(-np.arange(n) / (0.25 * n + 1))
        clip = (rng.standard_normal(n) * env * amp * rng.uniform(0.3, 1.0)).astype(np.float32)
        _wrap_place(track, clip, rng.uniform(0, secs))
    return track


def _thunder(track, rng, secs, at, amp):
    """A low rumble that swells and fades away."""
    dur = min(5.0, secs * 0.9)
    x = audio.lowpass(audio.noise(dur, "brown", int(rng.integers(1 << 31))), 160)
    t = np.arange(len(x)) / audio.SR
    env = (1 - np.exp(-t / 0.35)) * np.exp(-t / 1.3)
    _wrap_place(track, (x * env * amp).astype(np.float32), at)
    return track


def _pink(secs, cutoff, rng):
    return audio.lowpass(audio.noise(secs, "pink", int(rng.integers(1 << 31))), cutoff)


def _brown(secs, cutoff, rng):
    return audio.lowpass(audio.noise(secs, "brown", int(rng.integers(1 << 31))), cutoff)


def _scene_sound(scene: str, secs: float, rng, mood: Mood) -> np.ndarray:
    n = int(secs * audio.SR)
    track = np.zeros(n, np.float32)
    k = secs / LOOP  # how many events per loop scale with the loop length
    t = np.arange(n) / audio.SR
    if scene == "rain-window":
        g = 1.4 if mood.heavy else (0.6 if mood.light else 1.0)
        track += _pink(secs, 2400, rng) * 0.30 * g
        _ticks(track, rng, secs, int(70 * k), 1800, 3600, 0.05 * g)
    elif scene == "thunderstorm":
        g = 1.3 if mood.heavy else (0.7 if mood.light else 1.0)
        track += _pink(secs, 4500, rng) * 0.22 * g
        _ticks(track, rng, secs, int(140 * k), 2500, 5000, 0.02 * g, decay=0.002)
        for f0 in FLASHES:
            _thunder(track, rng, secs, (f0 + 0.7) * k, 0.8)
    elif scene == "forest-rain":
        track += _pink(secs, 3000, rng) * 0.22 + _brown(secs, 500, rng) * 0.10
        _ticks(track, rng, secs, int(10 * k), 1100, 2300, 0.07, decay=0.015)
    elif scene == "fireplace":
        track += _brown(secs, 900, rng) * 0.25
        _crackles(track, rng, secs, int(36 * k), 0.35)
        _crackles(track, rng, secs, int(6 * k), 0.9)
    elif scene == "ocean":
        env = 0.2 + 0.8 * (0.5 - 0.5 * np.cos(2 * np.pi * 2 * t / secs)) ** 1.2
        track += _brown(secs, 1000, rng) * env * 0.9 + _pink(secs, 5000, rng) * 0.04 * env
    elif scene == "snow":
        drift = 0.7 + 0.3 * np.sin(2 * np.pi * t / secs)
        track += _brown(secs, 1400, rng) * 0.5 * drift + _pink(secs, 4000, rng) * 0.05
    return track


def _master(x: np.ndarray, volume: float) -> np.ndarray:
    return audio.normalize(x, 0.85) * (volume / 100.0)


# ---------------------------------------------------------------- rendering

def _local_loop(job, scene, w, h, mood, rng) -> object:
    """Paint one LOOP-second silent video with the local painter."""
    path = job.dir / "loop_silent.mp4"
    painter = SCENE_CLASSES[scene](w, h, rng, mood)
    total = round(LOOP * FPS)
    with ffmpeg.FrameWriter(path, w, h, FPS, crf=27) as fw:
        for i in range(total):
            fw.write(painter.frame(i / FPS))
            if i % 48 == 0:
                job.progress(0.05 + 0.5 * i / total, f"Painting the loop ({i}/{total} frames)")
    return path


def _prompt(scene: str, idea: str) -> str:
    text = (f"{SCENE_TEXT[scene]}. Camera locked on a tripod for the whole clip, one continuous shot, steady gentle "
            "motion with nothing arriving or leaving the frame, soft natural light, rich calm colour. "
            f"Sound of the place only: {SCENE_SOUND[scene]}. No people, no music, no speech, no text or logos.")
    if idea:
        text += f" Adjust the look and mood: {idea}."
    return text


def _ai_loop(job, clip, w: int, h: int, volume: float) -> tuple:
    """Turn the AI clip into a seamless loop. It is first resized to the output frame at FPS (sound volume applied),
    then its last second is crossfaded into its first second, picture and sound together, so the loop point is
    invisible and has no silent gap. Returns (loop file, loop length in seconds)."""
    # The crossfade is done here in numpy (frames and samples) rather than with an ffmpeg filter graph: filter
    # behaviour differs between ffmpeg versions (an xfade/amix graph failed on ffmpeg 7.1 with real AI clips).
    norm = ffmpeg.normalize(clip, job.dir / "ai_clip_norm.mp4", w, h, FPS, volume / 100.0)
    frame_bytes = w * h * 3

    def read_frames(seek: float | None = None):
        args = ["ffmpeg", "-v", "error"] + (["-ss", f"{seek:.3f}"] if seek is not None else []) + [
            "-i", str(norm), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            while chunk := proc.stdout.read(frame_bytes):
                if len(chunk) < frame_bytes:
                    break
                yield np.frombuffer(chunk, np.uint8).reshape(h, w, 3)
        finally:
            proc.stdout.close()
            proc.wait()

    total = sum(1 for _ in read_frames())
    n = max(1, min(FPS, total // 3))  # crossfade length in frames (1 s, or a third of a short clip)
    if total < 3 * n or total < 6:
        raise ValueError("The AI clip came back too short to loop. Please try again.")
    keep = total - n  # loop length in frames
    tail = list(read_frames(seek=keep / FPS))[:n]
    if len(tail) < n:  # seeking can land a frame late; fall back to a full read
        tail = list(read_frames())[keep:keep + n]
    silent = job.dir / "ai_loop_video.mp4"
    with ffmpeg.FrameWriter(silent, w, h, FPS, crf=27) as fw:
        for i, frame in enumerate(read_frames()):
            if i >= keep:
                break
            if i < n:  # the clip's end fades into its start, so the repeat point is invisible
                a = (i + 0.5) / n
                frame = (frame.astype(np.float32) * a + tail[i].astype(np.float32) * (1 - a)).astype(np.uint8)
            fw.write(frame)
    secs = keep / FPS

    sound = audio.read_wav(norm)
    sr, xs = audio.SR, int(n / FPS * audio.SR)
    need = int(round(secs * sr))
    if len(sound) < need + xs:
        sound = np.concatenate([sound, np.zeros(need + xs - len(sound), np.float32)])
    ramp = np.linspace(0, 1, xs, dtype=np.float32)
    looped = sound[:need].copy()
    looped[:xs] = sound[:xs] * ramp + sound[need:need + xs] * (1 - ramp)  # same crossfade for the sound
    wav = audio.write_wav(job.dir / "ai_loop_audio.wav", looped)

    loop_av = job.dir / LOOP_FILE
    # Same joining step as the free loop: sound kept uncompressed so there is no AAC gap at each repeat.
    ffmpeg.run(["-i", silent, "-i", wav, "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "pcm_s16le",
                "-shortest", loop_av])
    return loop_av, secs


def _make_loop(job, scene, w, h, mood, volume):
    """Build the free seamless loop (picture and sound together). Returns (loop file, loop length in seconds)."""
    rng = np.random.default_rng(zlib.crc32(scene.encode()) + 1)
    job.progress(0.04, "Painting the scene")
    silent = _local_loop(job, scene, w, h, mood, rng)
    job.progress(0.6, "Making the sound")
    wav = audio.write_wav(job.dir / "loop_audio.wav",
                          _master(_scene_sound(scene, LOOP, np.random.default_rng(rng.integers(1 << 31)), mood),
                                  volume))
    job.progress(0.7, "Joining the picture and the sound")
    loop_av = job.dir / LOOP_FILE
    ffmpeg.run(["-i", silent, "-i", wav, "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "pcm_s16le",
                "-shortest", loop_av])
    return loop_av, LOOP


def estimate(params: dict) -> str:
    """The AI cost is for ONE clip, whatever the length: the clip is looped to the length asked for."""
    p = ai.plan("ambient", str(params.get("quality") or "free"), AI_CLIP_SECONDS)
    try:
        length = int(float(params.get("length", 60)))
    except (TypeError, ValueError):
        length = 60
    return f"{ai.estimate_text(p)} · looped to {LENGTH_LABEL.get(length, 'the length you chose')}"


def run(job, params: dict) -> list[dict]:
    scene = str(params.get("scene") or "rain-window")
    if scene not in SCENE_CLASSES:
        raise ValueError("Please pick one of the scenes in the list.")
    try:
        length = int(float(params.get("length", 60)))
    except (TypeError, ValueError):
        raise ValueError("Please pick a length from the list.")
    if length not in LENGTH_LABEL:
        raise ValueError("Please pick a length from the list.")
    orientation = str(params.get("orientation") or "vertical")
    if orientation not in ("vertical", "horizontal"):
        raise ValueError("Please pick vertical or horizontal.")
    try:
        volume = float(params.get("sound_volume", 80))
    except (TypeError, ValueError):
        raise ValueError("Sound volume must be a number between 0 and 100.")
    if not 0 <= volume <= 100:
        raise ValueError("Sound volume must be between 0 and 100.")
    idea = str(params.get("idea") or "").strip()
    idea = safety.clean_idea(idea) if len(idea) >= 3 else ""

    quality = str(params.get("quality") or "free")
    p = ai.plan("ambient", quality, AI_CLIP_SECONDS)  # None for Free
    ai.require(p)

    w, h = (720, 1280) if orientation == "vertical" else (1280, 720)
    mood = _mood(idea)
    job.progress(0.01, "Starting")
    if p is None:
        loop_av, secs = _make_loop(job, scene, w, h, mood, volume)
        label = f"{SHORT[scene]} · {LENGTH_LABEL[length]}"
    else:
        prompt = _prompt(scene, idea)
        (job.dir / "prompt.txt").write_text(prompt, encoding="utf-8")
        job.progress(0.03, f"Asking {p.name} for one {AI_CLIP_SECONDS}-second clip")
        clip, cost = ai.generate(p, prompt, job.dir / "ai_clip.mp4", job, clip_seconds=p.clips[0],
                                 aspect="9:16" if orientation == "vertical" else "16:9", progress_span=(0.05, 0.6))
        job.progress(0.6, "Making the clip loop seamlessly")
        loop_av, secs = _ai_loop(job, clip, w, h, volume)
        label = f"{SHORT[scene]} · {LENGTH_LABEL[length]} · {p.label} · AI cost ${cost:.2f}"

    total = float(length)
    job.progress(0.8, f"Assembling {LENGTH_LABEL[length]} of video from the loop")
    out = job.dir / "ambient.mp4"
    # Picture is copied as it is; the sound is encoded to AAC once here, so it has no padding at each repeat.
    # The "fast" AAC coder is about twice as quick over an hour, with no audible difference for rain/fire/waves.
    ffmpeg.run(["-stream_loop", str(math.ceil(total / secs)), "-i", loop_av, "-t", str(total),
                "-c:v", "copy", "-c:a", "aac", "-aac_coder", "fast", "-b:a", "160k", "-movflags", "+faststart", out])
    job.progress(0.95, "Making the thumbnail")
    thumb = ffmpeg.thumbnail(out, job.dir / "thumbnail.jpg", at=min(5.0, total / 2))
    return [
        {"path": str(out), "kind": "video", "label": label},
        {"path": str(thumb), "kind": "image", "label": "Thumbnail"},
    ]
