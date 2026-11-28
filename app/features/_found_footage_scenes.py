"""Procedural 'found footage' cameras: the doorbell, security and bodycam views, the camera look and the overlay.

Private helper for app/features/found_footage.py (not a feature itself). Everything is drawn with Pillow and
numpy, so local mode needs no AI keys.
"""
import math
import re
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..config import FONT_PATH

W, H, FPS = 720, 1280, 24
CAMERAS = ("doorbell", "cctv", "bodycam")

# A person's path: (x, base y, scale) at the start and end of a walk. Scale 1.0 is about 560 px tall.
PATHS = {
    "doorbell": ((345, 690, 0.26), (425, 1010, 0.60)),
    "cctv": ((360, 790, 0.20), (300, 1120, 0.62)),
    "bodycam": ((360, 600, 0.10), (352, 800, 0.42)),
}
# How each camera looks on top of the picture.
LOOK = {
    "doorbell": {"grain": 11, "glitch": 0.035, "block": 0.08, "tint": (0.88, 0.96, 1.08), "vig": 0.55},
    "cctv": {"grain": 17, "glitch": 0.03, "block": 0.12, "tint": (1.0, 1.0, 1.0), "vig": 0.5},
    "bodycam": {"grain": 9, "glitch": 0.02, "block": 0.05, "tint": (1.08, 1.0, 0.9), "vig": 0.75},
}
_STARS = [(int(x), int(y)) for x, y in zip(*np.random.default_rng(5).integers((0, 0), (W, 300), (40, 2)).T)]
_FONTS: dict = {}
_CACHE: dict = {}


def _font(size: int):
    if size not in _FONTS:
        mono = Path(FONT_PATH).with_name("DejaVuSansMono-Bold.ttf")
        try:
            font = ImageFont.truetype(str(mono), size)
        except OSError:
            try:
                font = ImageFont.load_default(size=size)
            except TypeError:
                font = ImageFont.load_default()
        _FONTS[size] = font
    return _FONTS[size]


def _smooth(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def _rect(*v) -> list[int]:
    return [int(round(x)) for x in v]


def cues_for(action: str) -> dict:
    """Which animations a shot's action asks for, read from plain words in the action text."""
    a = (action or "").lower()
    return {
        "walk": "walk" in a or "approach" in a,
        "stand": "stand" in a,
        "vanish": bool(re.search(r"vanish|gone|disappear|no longer|fades", a)),
        "door": "door" in a,
        "light": bool(re.search(r"light|lamp|torch|beam|flicker|hum", a)),
    }


def _figure(cam: str, cues: dict, p: float):
    """(x, base y, scale) of the person in this frame, or None when nobody is in shot."""
    if not (cues["walk"] or cues["stand"]):
        return None
    if cues["vanish"] and p > 0.6:
        return None
    (x0, y0, s0), (x1, y1, s1) = PATHS[cam]
    u = _smooth(p / 0.75) if cues["walk"] else 1.0
    return (x0 + (x1 - x0) * u, y0 + (y1 - y0) * u, s0 + (s1 - s0) * u)


def _person(d: ImageDraw.ImageDraw, x: float, base: float, s: float, fill) -> None:
    h = 560 * s
    r = 0.085 * h
    top = base - h
    d.ellipse(_rect(x - r, top, x + r, top + 2 * r), fill=fill)
    d.rounded_rectangle(_rect(x - 0.17 * h, top + 2.25 * r, x + 0.17 * h, base - 0.45 * h), radius=int(0.06 * h),
                        fill=fill)
    d.rectangle(_rect(x - 0.15 * h, base - 0.5 * h, x - 0.02 * h, base), fill=fill)
    d.rectangle(_rect(x + 0.02 * h, base - 0.5 * h, x + 0.15 * h, base), fill=fill)


def _lerp_col(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def _draw_doorbell(d: ImageDraw.ImageDraw, st: dict) -> None:
    """Wide-angle doorbell view of a front porch at night."""
    for y in range(0, 560, 4):
        d.rectangle([0, y, W, y + 4], fill=_lerp_col((6, 10, 26), (36, 46, 72), y / 560))
    for x, y in _STARS:
        d.point((x, y), fill=(150, 160, 190))
    d.rectangle([0, 540, W, 640], fill=(24, 26, 32))  # street beyond the gate
    d.rectangle([0, 640, W, 700], fill=(44, 44, 48))  # pavement
    d.rectangle([520, 470, 600, 520], fill=(90, 74, 40))  # neighbour's window
    d.rectangle([0, 300, W, 940], fill=(74, 64, 60))  # house wall
    for y in range(300, 940, 26):
        d.line([0, y, W, y], fill=(62, 54, 51), width=2)
    d.rectangle([110, 380, 270, 530], fill=(110, 100, 95))  # window
    d.rectangle([122, 392, 258, 518], fill=(16, 18, 24))
    d.rectangle([386, 404, 634, 412], fill=(150, 140, 128))  # door frame
    d.rectangle([386, 404, 392, 940], fill=(150, 140, 128))
    d.rectangle([628, 404, 634, 940], fill=(150, 140, 128))
    d.rectangle([400, 420, 620, 935], fill=(38, 30, 24) if st["door"] > 0.02 else (60, 40, 30))  # doorway
    panel_w = 212 * (1 - 0.66 * st["door"])
    d.rectangle(_rect(400, 420, 400 + panel_w, 935), fill=(64, 40, 30))
    d.rectangle(_rect(410, 440, 400 + panel_w - 12, 620), outline=(84, 54, 40), width=4)
    d.rectangle(_rect(410, 650, 400 + panel_w - 12, 920), outline=(84, 54, 40), width=4)
    knob = 400 + panel_w - 24
    d.ellipse(_rect(knob - 7, 688, knob + 7, 702), fill=(190, 160, 90))
    lamp = _lerp_col((40, 36, 28), (255, 226, 150), st["lamp"])  # porch light and its glow
    for r in range(70, 8, -8):
        d.ellipse(_rect(516 - r, 410 - r, 516 + r, 410 + r),
                  fill=_lerp_col((74, 64, 60), lamp, 0.45 * (1 - r / 70) + 0.1))
    d.rectangle([500, 398, 532, 420], fill=(200, 190, 150))
    d.rectangle([0, 940, W, H], fill=(26, 42, 30))  # garden grass
    d.rectangle([330, 936, 690, 962], fill=(122, 120, 114))  # steps
    d.rectangle([280, 962, 740, 990], fill=(112, 110, 104))
    d.rectangle([230, 990, 790, 1028], fill=(100, 98, 94))
    for x0, y0, x1, y1 in [(-40, 800, 200, 980), (30, 720, 150, 820)]:
        d.ellipse(_rect(x0, y0, x1, y1), fill=(18, 38, 26))  # shrubs
    d.polygon([(300, 640), (420, 640), (790, 1028), (900, H), (-180, H), (230, 1028)], fill=(92, 92, 90))  # path
    d.rectangle([88, 110, 100, 960], fill=(30, 32, 36))  # street lamp pole
    d.rectangle([60, 104, 128, 126], fill=(44, 46, 50))
    glow = _lerp_col((30, 30, 34), (255, 220, 150), st["lamp"])
    d.ellipse(_rect(84, 120, 104, 136), fill=glow)
    if st["figure"]:
        _person(d, *st["figure"], fill=(8, 8, 10))


def _draw_cctv(d: ImageDraw.ImageDraw, st: dict) -> None:
    """High corner security camera looking down a corridor (grey, infrared-style)."""
    d.rectangle([0, 0, W, H], fill=(30, 30, 30))
    d.polygon([(0, 0), (W, 0), (520, 330), (200, 330)], fill=(156, 156, 156))  # ceiling
    d.polygon([(0, 0), (200, 330), (200, 800), (0, H)], fill=(104, 104, 104))  # left wall
    d.polygon([(W, 0), (520, 330), (520, 800), (W, H)], fill=(104, 104, 104))  # right wall
    d.polygon([(0, H), (W, H), (520, 800), (200, 800)], fill=(70, 70, 70))  # floor
    d.rectangle([200, 330, 520, 800], fill=(124, 124, 124))  # back wall
    for x in (-300, 100, 620, 1000):
        d.line([(360, 565), (x, H)], fill=(84, 84, 84), width=2)  # floor tile lines
    lamp = int(150 + 105 * st["lamp"])
    d.ellipse([250, 160, 470, 240], fill=(min(255, lamp // 2 + 60),) * 3)  # ceiling lamp glow
    d.ellipse([300, 186, 420, 214], fill=(lamp, lamp, lamp))
    d.rectangle([328, 470, 392, 800], fill=(88, 88, 88))  # far door
    panel_w = 62 * (1 - 0.8 * st["door"])
    d.rectangle([330, 472, 390, 798], fill=(14, 14, 14))
    d.rectangle(_rect(330, 472, 330 + panel_w, 798), fill=(70, 70, 70))
    if st["figure"]:
        _person(d, *st["figure"], fill=(30, 30, 30))


def _draw_bodycam(d: ImageDraw.ImageDraw, st: dict) -> None:
    """First-person bodycam: a dark trail with trees, a cabin at the end, lit by the torch."""
    d.rectangle([0, 0, W, H], fill=(7, 9, 10))
    d.polygon([(340, 560), (382, 560), (930, H), (-210, H)], fill=(66, 57, 46))  # trail
    for t in (0.92, 0.8, 0.66, 0.5, 0.34, 0.2, 0.08):  # trees, far to near
        yb = 560 + 720 * (1 - t)
        s = 0.25 + 0.9 * (1 - t)
        off = 110 + 260 * (1 - t)
        for x in (360 - off, 360 + off):
            d.rectangle(_rect(x - 14 * s, yb - 200 * s, x + 14 * s, yb), fill=(12, 14, 12))
            d.ellipse(_rect(x - 120 * s, yb - 330 * s, x + 120 * s, yb - 130 * s), fill=(14, 22, 16))
    d.rectangle([300, 470, 420, 600], fill=(24, 20, 18))  # cabin at the end of the trail
    d.polygon([(290, 470), (360, 420), (430, 470)], fill=(24, 20, 18))
    d.rectangle([336, 510, 384, 600], fill=(230, 170, 90) if st["door"] > 0.5 else (40, 30, 22))
    d.rectangle(_rect(336, 510, 336 + 48 * (1 - 0.9 * st["door"]), 600), fill=(60, 44, 30))
    if st["figure"]:
        _person(d, *st["figure"], fill=(6, 6, 6))


_DRAW = {"doorbell": _draw_doorbell, "cctv": _draw_cctv, "bodycam": _draw_bodycam}


def _bank() -> np.ndarray:
    if "bank" not in _CACHE:  # grain textures, sliced at a random offset every frame
        _CACHE["bank"] = np.random.default_rng(11).uniform(-1, 1, (6, H + 64, W + 64)).astype(np.float32)
    return _CACHE["bank"]


@lru_cache(maxsize=None)
def _static(cam: str) -> dict:
    """Per-camera arrays that never change. The camera look is folded into two arrays so each frame only needs
    a multiply, an add and a grain add: A = tint, contrast, scanlines and vignette; B = the contrast offset and
    vignette; grain = pre-scaled noise textures. Also the fisheye map (doorbell) and torch beam (bodycam)."""
    yy = (np.arange(H, dtype=np.float32) - H / 2) / (H / 2)
    xx = (np.arange(W, dtype=np.float32) - W / 2) / (W / 2)
    r2 = yy[:, None] ** 2 + xx[None, :] ** 2
    scan = np.ones((H, 1), np.float32)
    scan[::2] = 0.9  # scanlines
    mult = (scan * np.clip(1 - LOOK[cam]["vig"] * 0.5 * r2, 0, 1).astype(np.float32))[..., None]  # (H, W, 1)
    tint = np.array(LOOK[cam]["tint"], np.float32)
    out = {"A": (0.94 * tint) * mult, "B": (128 * 0.06) * mult,
           "grain": (_bank() * LOOK[cam]["grain"]).astype(np.float32)}
    if cam == "doorbell":  # fisheye: content near the middle is enlarged, the edges are squeezed
        cx, cy = W / 2, H / 2
        R = math.hypot(cx, cy)
        X = (np.arange(W) - cx)[None, :] / R + 0 * yy[:, None]
        Y = (np.arange(H) - cy)[:, None] / R + 0 * xx[None, :]
        r = np.maximum(np.sqrt(X * X + Y * Y), 1e-6)
        scale = (r * (1 + 0.22 * r * r) / 1.22) / r
        out["sx"] = np.clip(np.round(cx + X * scale * R), 0, W - 1).astype(np.intp)
        out["sy"] = np.clip(np.round(cy + Y * scale * R), 0, H - 1).astype(np.intp)
    if cam == "bodycam":  # torch: bright near the middle-low of the picture, falling off with distance
        X = np.arange(W, dtype=np.float32)[None, :]
        Y = np.arange(H, dtype=np.float32)[:, None]
        out["beam"] = (0.24 + 1.0 * np.exp(-((X - 350) ** 2 + (Y - 980) ** 2) / (2 * 380 ** 2))).astype(np.float32)
    return out


class FootageRenderer:
    """Draws one camera's frames. Call frame() for each local frame and finish() for frames from an AI clip."""

    def __init__(self, camera: str, label: str, timestamp: str, seed: int):
        self.camera, self.label, self.seed = camera, label, seed
        self.base = datetime.strptime(timestamp, "%Y-%m-%d %H:%M:%S")
        self.S = _static(camera)
        self._key = None
        self._pic = None

    def frame(self, f: int, shot_idx: int, cues: dict, shot_start: float, shot_dur: float) -> np.ndarray:
        """One local frame. The picture only updates 12 times a second (old-camera stutter)."""
        tick = f // 2
        if (shot_idx, tick) != self._key:
            t_pic = tick * 2 / FPS
            p = min(1.0, max(0.0, (t_pic - shot_start) / max(shot_dur, 1e-6)))
            self._pic = self._picture(cues, p, t_pic, tick)
            self._key = (shot_idx, tick)
        return self.finish(self._pic, f)

    def finish(self, arr: np.ndarray, f: int) -> np.ndarray:
        """Add the camera look and the overlay to a picture."""
        return self._overlay(self._look(arr, f), f)

    def overlay(self, arr: np.ndarray, f: int) -> np.ndarray:
        """Add only the camera label, REC dot and timestamp (used on AI footage, which has its own look)."""
        return self._overlay(np.array(arr, dtype=np.uint8), f)

    def _picture(self, cues: dict, p: float, t: float, tick: int) -> np.ndarray:
        cam, S = self.camera, self.S
        rng = np.random.default_rng([self.seed, tick, 1])
        lamp = 0.35 if (cues["light"] and rng.random() < 0.22) else 1.0
        st = {"door": _smooth((p - 0.15) / 0.6) if cues["door"] else 0.0, "lamp": lamp,
              "figure": _figure(cam, cues, p)}
        canvas = Image.new("RGB", (W, H), (0, 0, 0))
        _DRAW[cam](ImageDraw.Draw(canvas), st)
        arr = np.asarray(canvas)
        if cam == "doorbell":
            return arr[S["sy"], S["sx"]]
        if cam == "bodycam":  # handheld shake: shift the picture a few pixels
            x = arr.astype(np.float32) * S["beam"][..., None]
            dx = int(round(5 * math.sin(2 * math.pi * 1.3 * t) + 3 * math.sin(2 * math.pi * 4.1 * t + 1.0)))
            dy = int(round(4 * math.sin(2 * math.pi * 1.9 * t + 0.4) + 2 * math.sin(2 * math.pi * 6.3 * t)))
            x = np.pad(x, ((12, 12), (12, 12), (0, 0)), mode="edge")
            return np.clip(x[12 + dy:12 + dy + H, 12 + dx:12 + dx + W], 0, 255).astype(np.uint8)
        return arr.copy()

    def _look(self, arr: np.ndarray, f: int) -> np.ndarray:
        """Colour cast, contrast, scanlines, vignette, film grain, blockiness and the odd glitch.
        (Security-camera pictures are already grey, so they need no colour conversion.)"""
        look, S = LOOK[self.camera], self.S
        x = arr * S["A"]  # colour cast, contrast, scanlines and vignette
        x += S["B"]
        k, ox, oy = f % 6, (f * 37) % 64, (f * 53) % 64
        x += S["grain"][k, oy:oy + H, ox:ox + W, None]
        rng = np.random.default_rng([self.seed, f])
        if rng.random() < look["block"]:  # compression blockiness
            small = x.reshape(H // 8, 8, W // 8, 8, 3).mean(axis=(1, 3))
            x = 0.4 * x + 0.6 * np.repeat(np.repeat(small, 8, axis=0), 8, axis=1)
        if rng.random() < look["glitch"]:  # rolling bar and a sideways tear
            y0 = int(rng.integers(0, H - 40))
            hgt = int(rng.integers(6, 34))
            shift = int(rng.integers(-28, 29))
            x[y0:y0 + hgt] = np.roll(x[y0:y0 + hgt], shift, axis=1) * 0.75 + 30
        return np.clip(x, 0, 255).astype(np.uint8)

    def _text(self, d: ImageDraw.ImageDraw, x: int, y: int, s: str, size: int, fill) -> None:
        d.text((x + 2, y + 2), s, font=_font(size), fill=(0, 0, 0))
        d.text((x, y), s, font=_font(size), fill=fill)

    def _overlay(self, arr: np.ndarray, f: int) -> np.ndarray:
        img = Image.fromarray(arr)
        d = ImageDraw.Draw(img)
        self._text(d, 36, 30, self.label, 40, (235, 235, 235))
        if (f // 12) % 2 == 0:  # blinking REC dot
            d.ellipse([W - 132, 42, W - 112, 62], fill=(230, 30, 30))
        self._text(d, W - 104, 34, "REC", 36, (235, 235, 235))
        stamp = (self.base + timedelta(seconds=int(f / FPS))).strftime("%Y-%m-%d %H:%M:%S")
        self._text(d, 36, H - 96, stamp, 36, (240, 240, 240))
        return np.array(img)
