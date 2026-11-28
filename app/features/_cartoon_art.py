"""Shared procedural cartoon renderer for the kids' features (original art only).

Everything is drawn from simple shapes with Pillow and lit with numpy: each shape is "inflated" from its outline
(a blurred mask becomes a height field) and lit by a soft sun from the upper left, which gives the rounded,
glossy "3D toy" look. Characters are built once as layered sprites (body, head, face variants, separate arms)
and animated cheaply per frame (bounce, squash-and-stretch, lean, arm swings, blinks). A scene is a larger
canvas (1080x1920) with pre-rendered static layers plus small moving props; a virtual camera crops it into
3-5 cuts (wide, medium, close-ups) with a slow drift, written at 720x1280 through ffmpeg.FrameWriter.

Main entry points: parse_idea(idea) -> Scene, and render_scene(idea, seconds, out, beats=None, ...) -> dict.
"""
from __future__ import annotations

import bisect
import hashlib
import math
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from ..core import ffmpeg

W, H = 720, 1280          # output frame
CW, CH = 1080, 1920       # scene canvas (the camera crops this)
FPS = 24
U = 1.0                   # character sprite resolution factor (design units -> pixels)
SW, SH = 640, 800         # character sprite size in design units; feet anchor at (320, 780)
AX, AY = 320, 780
CHAR_SCALE = 0.78         # canvas units per design unit for a size-1.0 character

BICUBIC = Image.Resampling.BICUBIC
BILINEAR = Image.Resampling.BILINEAR
LANCZOS = Image.Resampling.LANCZOS


# ----------------------------------------------------------------------------------------------- colour helpers
def _mix(a, b, k):
    return tuple(int(round(a[i] * (1 - k) + b[i] * k)) for i in range(3))


def _dark(c, k=0.72):
    return tuple(int(v * k) for v in c)


def _light(c, k=0.5):
    return _mix(c, (255, 255, 255), k)


COLORS = {
    "red": (238, 72, 72), "orange": (255, 150, 45), "yellow": (255, 212, 55), "green": (96, 200, 86),
    "blue": (72, 150, 240), "purple": (160, 108, 225), "pink": (255, 135, 185), "white": (246, 244, 248),
    "brown": (170, 112, 70), "grey": (150, 160, 182), "gray": (150, 160, 182), "black": (72, 72, 88),
    "gold": (245, 190, 55), "golden": (245, 190, 55), "teal": (50, 190, 185), "turquoise": (60, 205, 205),
    "violet": (150, 100, 220), "lilac": (195, 160, 235), "silver": (190, 198, 212), "mint": (130, 225, 180),
    "rainbow": (255, 110, 160),
}

# ------------------------------------------------------------------------------------------------- shading core
_LIGHT = np.array([-0.5, -0.72, 0.58], np.float32)
_LIGHT /= np.linalg.norm(_LIGHT)
_HALF = _LIGHT + np.array([0, 0, 1.0], np.float32)
_HALF /= np.linalg.norm(_HALF)
_WARM = np.array([1.04, 1.0, 0.95], np.float32)
_SKYFILL = np.array([0.93, 0.97, 1.08], np.float32)


def _box(a: np.ndarray, r: int, axis: int) -> np.ndarray:
    """Float box blur of radius r along one axis (edge-clamped), via cumulative sums."""
    if r < 1:
        return a
    pad = [(0, 0), (0, 0)]
    pad[axis] = (r + 1, r)
    c = np.cumsum(np.pad(a, pad, mode="edge"), axis=axis, dtype=np.float32)
    n = a.shape[axis]
    hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
    lo = np.take(c, np.arange(0, n), axis=axis)
    return (hi - lo) / (2 * r + 1)


def _blur_f(a: np.ndarray, sigma: float) -> np.ndarray:
    """Smooth float Gaussian approximation (three box passes) - no 8-bit banding in the height field."""
    r = max(1, int(round(math.sqrt(12 * sigma * sigma / 3 + 1) / 2)))
    for _ in range(3):
        a = _box(_box(a, r, 0), r, 1)
    return a


def _shade(mask: Image.Image, albedo, soft: float, gloss=0.38, depth=2.6, ambient=0.56, spec_pow=26.0,
           tint=None):
    """Light an 'inflated' shape. mask: L image (antialiased). albedo: RGB tuple or HxWx3 array (mask size).
    Returns (RGBA crop, (x, y) offset) or (None, None) when the mask is empty."""
    bb = mask.getbbox()
    if bb is None:
        return None, None
    soft = max(1.0, soft)
    pad = int(soft * 2.2) + 2
    x0, y0 = max(0, bb[0] - pad), max(0, bb[1] - pad)
    x1, y1 = min(mask.width, bb[2] + pad), min(mask.height, bb[3] + pad)
    m = mask.crop((x0, y0, x1, y1))
    a = np.asarray(m, np.float32) / 255.0
    hb = _blur_f(a, soft)
    h = np.sqrt(np.clip(hb, 0, 1)) * soft * depth
    gy, gx = np.gradient(h)
    nz = 1.0 / np.sqrt(gx * gx + gy * gy + 1.0)
    nx, ny = -gx * nz, -gy * nz
    diff = np.clip(nx * _LIGHT[0] + ny * _LIGHT[1] + nz * _LIGHT[2], 0, 1)
    spec = np.clip(nx * _HALF[0] + ny * _HALF[1] + nz * _HALF[2], 0, 1) ** spec_pow * gloss
    bounce = np.clip(ny, 0, 1) ** 2 * 0.10
    if isinstance(albedo, np.ndarray):
        alb = albedo[y0:y1, x0:x1].astype(np.float32)
    else:
        alb = np.array(albedo, np.float32).reshape(1, 1, 3)
    lum = ambient + (1.0 - ambient) * 1.22 * diff
    shade_col = _WARM * lum[..., None] + (_SKYFILL - 1.0) * (1 - diff[..., None]) * 0.5
    rgb = alb * shade_col + spec[..., None] * 255.0 + bounce[..., None] * np.array([255, 235, 200], np.float32)
    if tint is not None:
        rgb = rgb * np.array(tint, np.float32)
    out = np.dstack([np.clip(rgb, 0, 255), a * 255.0]).astype(np.uint8)
    return Image.fromarray(out, "RGBA"), (x0, y0)


def _ell_pts(cx, cy, rx, ry, rot=0.0, n=72):
    r = math.radians(rot)
    cr, sr = math.cos(r), math.sin(r)
    pts = []
    for i in range(n):
        a = 2 * math.pi * i / n
        x, y = rx * math.cos(a), ry * math.sin(a)
        pts.append((cx + x * cr - y * sr, cy + x * sr + y * cr))
    return pts


def _bez(p0, p1, p2, n=24):
    out = []
    for i in range(n + 1):
        t = i / n
        out.append(((1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t * t * p2[0],
                    (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t * t * p2[1]))
    return out


class _Mask:
    """Antialiased shape mask: draw in design units at 2x, read back downsampled."""

    def __init__(self, w, h, u=1.0, ss=2):
        self.u, self.ss = u, ss
        self.k = u * ss
        self.im = Image.new("L", (int(round(w * u)) * ss, int(round(h * u)) * ss), 0)
        self.d = ImageDraw.Draw(self.im)

    def ellipse(self, cx, cy, rx, ry, rot=0.0, fill=255):
        k = self.k
        if rot:
            self.d.polygon([(x * k, y * k) for x, y in _ell_pts(cx, cy, rx, ry, rot)], fill=fill)
        else:
            self.d.ellipse([(cx - rx) * k, (cy - ry) * k, (cx + rx) * k, (cy + ry) * k], fill=fill)
        return self

    def circle(self, cx, cy, r, fill=255):
        return self.ellipse(cx, cy, r, r, fill=fill)

    def poly(self, pts, fill=255):
        self.d.polygon([(x * self.k, y * self.k) for x, y in pts], fill=fill)
        return self

    def rect(self, x0, y0, x1, y1, rad=0, fill=255):
        k = self.k
        self.d.rounded_rectangle([x0 * k, y0 * k, x1 * k, y1 * k], radius=rad * k, fill=fill)
        return self

    def path(self, pts, r0, r1=None, fill=255):
        """Stamp circles along a polyline, radius tapering r0 -> r1 (tubes: limbs, tails, trunks, stems)."""
        r1 = r0 if r1 is None else r1
        segs = [math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
        total = sum(segs) or 1.0
        done = 0.0
        for i, sl in enumerate(segs):
            steps = max(1, int(sl / max(1.0, min(r0, r1) * 0.35)))
            for s in range(steps + 1):
                f = s / steps
                x = pts[i][0] + (pts[i + 1][0] - pts[i][0]) * f
                y = pts[i][1] + (pts[i + 1][1] - pts[i][1]) * f
                r = r0 + (r1 - r0) * ((done + sl * f) / total)
                self.circle(x, y, r, fill)
            done += sl
        return self

    def get(self, round_r=0.0) -> Image.Image:
        m = self.im.reduce(self.ss) if self.ss > 1 else self.im
        if round_r:
            m = m.filter(ImageFilter.GaussianBlur(round_r * self.u))
            m = m.point(lambda v: max(0, min(255, (v - 128) * 5 + 128)))
        return m


class _Layers:
    """An RGBA sprite built from shaded layers, painted back to front."""

    def __init__(self, w, h, u=1.0, tint=None):
        self.u, self.tint = u, tint
        self.w, self.h = int(round(w * u)), int(round(h * u))
        self.dw, self.dh = w, h
        self.im = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))

    def mask(self):
        return _Mask(self.dw, self.dh, self.u)

    def albedo(self, color):
        return np.zeros((self.h, self.w, 3), np.float32) + np.array(color, np.float32)

    @staticmethod
    def paint(alb, mask, color, blur=0.0):
        m = mask.get() if isinstance(mask, _Mask) else mask
        if blur:
            m = m.filter(ImageFilter.GaussianBlur(blur))
        a = np.asarray(m, np.float32)[..., None] / 255.0
        alb *= 1 - a
        alb += a * np.array(color, np.float32)
        return alb

    def add(self, mask, albedo, soft, shadow=0.0, **kw):
        m = mask.get() if isinstance(mask, _Mask) else mask
        if shadow:
            self.shadow(m, soft * self.u, shadow)
        img, off = _shade(m, albedo, soft * self.u, tint=self.tint, **kw)
        if img is not None:
            self.im.alpha_composite(img, off)
        return m

    def flat(self, mask, color, alpha=1.0, blur=0.0):
        m = mask.get() if isinstance(mask, _Mask) else mask
        if blur:
            m = m.filter(ImageFilter.GaussianBlur(blur * self.u))
        if alpha != 1.0:
            m = m.point(lambda v: int(v * alpha))
        col = color if self.tint is None else tuple(int(min(255, c * t)) for c, t in zip(color, self.tint))
        layer = Image.new("RGBA", (self.w, self.h), col + (0,))
        layer.putalpha(m)
        self.im.alpha_composite(layer)

    def shadow(self, m, soft, strength):
        """Soft contact shadow of a new part onto what is already painted (never onto empty space)."""
        r = max(2.0, soft * 0.45)
        bb = m.getbbox()
        if bb is None:
            return
        pad = int(r * 3) + 4
        box = (max(0, bb[0] - pad), max(0, bb[1] - pad), min(self.w, bb[2] + pad), min(self.h, bb[3] + pad))
        sh = np.asarray(m.crop(box).filter(ImageFilter.GaussianBlur(r)), np.float32) / 255.0
        dx, dy = int(r * 0.5), int(r * 0.9)
        sh = np.roll(np.roll(sh, dy, 0), dx, 1)
        reg = self.im.crop(box)
        arr = np.asarray(reg).astype(np.float32)
        k = 1 - strength * sh * (arr[..., 3] / 255.0)
        arr[..., :3] *= k[..., None]
        self.im.paste(Image.fromarray(arr.astype(np.uint8), "RGBA"), box[:2])


def _soft_ellipse(w, h, alpha=0.3, blur=0.18, color=(20, 30, 40)) -> Image.Image:
    """A blurred dark ellipse (drop/contact shadow), w x h pixels plus margin."""
    pad = int(max(w, h) * blur) + 4
    m = Image.new("L", (w + 2 * pad, h + 2 * pad), 0)
    ImageDraw.Draw(m).ellipse([pad, pad, pad + w, pad + h], fill=int(255 * alpha))
    m = m.filter(ImageFilter.GaussianBlur(max(w, h) * blur * 0.5))
    im = Image.new("RGBA", m.size, color + (0,))
    im.putalpha(m)
    return im


# --------------------------------------------------------------------------------------------------- characters
KINDS = ["duck", "hippo", "bear", "bunny", "cat", "dog", "elephant", "frog", "pig", "owl", "child"]
DISPLAY = {"duck": "Duck", "hippo": "Hippo", "bear": "Bear", "bunny": "Bunny", "cat": "Kitty", "dog": "Puppy",
           "elephant": "Elephant", "frog": "Froggy", "pig": "Piggy", "owl": "Owl", "child": "Little One"}
PLURAL = {"duck": "ducks", "hippo": "hippos", "bear": "bears", "bunny": "bunnies", "cat": "kittens",
          "dog": "puppies", "elephant": "elephants", "frog": "frogs", "pig": "piggies", "owl": "owls",
          "child": "children"}
BASE_COLOR = {"duck": (255, 214, 60), "hippo": (150, 135, 215), "bear": (178, 118, 72), "bunny": (246, 242, 246),
              "cat": (255, 160, 70), "dog": (232, 186, 126), "elephant": (150, 172, 212), "frog": (110, 205, 80),
              "pig": (255, 168, 190), "owl": (160, 115, 90), "child": (240, 80, 90)}
SIZE = {"duck": 0.9, "hippo": 1.1, "bear": 1.05, "bunny": 0.95, "cat": 0.95, "dog": 1.0, "elephant": 1.12,
        "frog": 0.92, "pig": 0.98, "owl": 0.95, "child": 1.0}
SKINS = [(255, 216, 186), (240, 192, 156), (206, 148, 108), (150, 100, 70)]
HAIRS = [(95, 60, 40), (40, 30, 30), (236, 190, 90), (200, 100, 50)]
INK = (62, 40, 44)


@dataclass
class Rig:
    kind: str
    color: tuple
    base: Image.Image
    arms: tuple                 # (left, right) square RGBA sprites, pivot at centre, hanging down
    shoulders: tuple            # design coords of the pivots
    eyes: dict                  # dx, y, rx, ry, style
    mouth: dict                 # x, y, w, kind
    face_box: tuple             # design coords region redrawn per face variant
    beaks: dict = field(default_factory=dict)   # mouth state -> (RGBA, offset px) for birds
    front: tuple | None = None  # overlay painted after the face (elephant trunk)
    size: float = 1.0
    head: tuple = (320, 420, 165)
    variants: dict = field(default_factory=dict)
    arm_cache: dict = field(default_factory=dict)


def _arm_sprite(kind, length, r, hand, color, tint, sleeve=None, skin=None):
    half = int(length + hand + 14)
    L = _Layers(2 * half, 2 * half, U, tint)
    c = half
    if kind == "wing":
        m = L.mask()
        m.poly(_bez((c - r * 0.9, c - 6), (c - r * 1.9, c + length * 0.7), (c + 4, c + length + 6), 20)
               + _bez((c + 4, c + length + 6), (c + r * 1.5, c + length * 0.55), (c + r * 0.9, c - 6), 20))
        m.circle(c, c, r * 0.95)
        L.add(m.get(round_r=6), color, r * 0.55, gloss=0.3)
        f = L.mask()
        for i, yy in enumerate((0.45, 0.62, 0.78)):
            f.ellipse(c + (i - 1) * r * 0.25, c + length * yy, r * 0.5, 5, rot=-25 + i * 25)
        L.flat(f, _dark(color, 0.8), 0.35, blur=2)
    else:
        col = skin or color
        m = L.mask().path([(c, c), (c, c + length)], r, r * 0.92)
        m.circle(c, c + length + 4, hand)
        L.add(m, col, r * 0.55)
        if sleeve:
            s = L.mask().path([(c, c - 4), (c, c + length * 0.48)], r * 1.22, r * 1.18)
            L.add(s, sleeve, r * 0.6, shadow=0.25)
    return L.im


def _char_palette(kind, tint, rng, avoid=()):
    main = BASE_COLOR[kind]
    if tint and kind != "child":
        main = COLORS[tint]
    p = {"main": main}
    if kind == "child":
        opts = [(240, 80, 90), (60, 170, 235), (255, 196, 40), (110, 200, 110), (180, 120, 230)]
        far = [o for o in opts if all(sum(abs(a - b) for a, b in zip(o, av)) > 160 for av in avoid)] or opts
        p["shirt"] = COLORS[tint] if tint else rng.choice(far)
        p["skin"] = rng.choice(SKINS)
        p["hair"] = rng.choice(HAIRS)
        p["main"] = p["shirt"]
    return p


def build_character(kind: str, tint: str | None = None, seed: int = 0, light=None, avoid=()) -> Rig:
    """Build an original toy-like character. kind in KINDS; tint a COLORS key or None; light an RGB multiplier;
    avoid: colours of the other characters (a child's shirt picks something different)."""
    rng = random.Random(seed)
    P = _char_palette(kind, tint, rng, avoid)
    c = P["main"]
    L = _Layers(SW, SH, U, light)
    hx, hy, hr = 320, 420, 165
    bx, by, brx, bry = 320, 645, 150, 132
    eyes = dict(dx=62, y=412, rx=40, ry=48, style="big")
    mouth = dict(x=320, y=505, w=32, kind="smile")
    feet_col = _dark(c, 0.86)
    arm = dict(kind="arm", length=112, r=33, hand=37, color=c)
    beaks, front = {}, None
    belly = _light(c, 0.5)
    cheeks = True

    # ---- behind the body / head
    if kind == "bunny":
        for s in (-1, 1):
            e = L.mask().ellipse(hx + s * 66, 190, 44, 125, rot=s * 9)
            L.add(e, c, 26)
            L.add(L.mask().ellipse(hx + s * 64, 200, 22, 92, rot=s * 9), (255, 170, 195), 10, gloss=0.15)
        hr = 158
    elif kind == "bear":
        for s in (-1, 1):
            L.add(L.mask().circle(hx + s * 122, 288, 54), c, 22)
            L.add(L.mask().circle(hx + s * 120, 292, 30), _light(c, 0.45), 10, gloss=0.1)
    elif kind == "cat":
        for s in (-1, 1):
            tri = [(hx + s * 155, 360), (hx + s * 132, 190), (hx + s * 45, 280)]
            L.add(L.mask().poly(tri).get(round_r=8), c, 22)
            inner = [(hx + s * 132, 330), (hx + s * 124, 220), (hx + s * 72, 284)]
            L.add(L.mask().poly(inner).get(round_r=5), (255, 175, 190), 8, gloss=0.1)
        tail = L.mask().path(_bez((bx + 120, by + 60), (bx + 260, by + 40), (bx + 215, by - 120), 20), 26, 22)
        L.add(tail, c, 16)
        belly = _light(c, 0.65)
    elif kind == "elephant":
        for s in (-1, 1):
            L.add(L.mask().ellipse(hx + s * 172, 425, 118, 140, rot=s * -12), c, 40)
            L.add(L.mask().ellipse(hx + s * 182, 430, 78, 100, rot=s * -12), (250, 175, 195), 26, gloss=0.12)
        hr = 162
    elif kind == "pig":
        for s in (-1, 1):
            tri = [(hx + s * 150, 330), (hx + s * 150, 210), (hx + s * 60, 280)]
            L.add(L.mask().poly(tri).get(round_r=10), _dark(c, 0.93), 20)
    elif kind == "owl":
        for s in (-1, 1):
            tri = [(hx + s * 150, 330), (hx + s * 168, 205), (hx + s * 70, 290)]
            L.add(L.mask().poly(tri).get(round_r=6), _dark(c, 0.85), 18)
        arm = dict(kind="wing", length=150, r=44, hand=10, color=_dark(c, 0.9))
        brx, bry, by = 158, 150, 625
        hr = 168
        eyes = dict(dx=70, y=410, rx=52, ry=55, style="owl")
        mouth = dict(x=320, y=478, w=24, kind="beak_owl")
        belly = _light(c, 0.55)
        feet_col = (255, 160, 50)
    elif kind == "duck":
        arm = dict(kind="wing", length=135, r=40, hand=10, color=_dark(c, 0.95))
        brx, bry = 140, 125
        hr = 150
        eyes = dict(dx=58, y=402, rx=36, ry=44, style="big")
        mouth = dict(x=320, y=488, w=60, kind="beak_duck")
        feet_col = (255, 150, 40)
        belly = _light(c, 0.35)
    elif kind == "hippo":
        for s in (-1, 1):
            L.add(L.mask().circle(hx + s * 98, 268, 32), c, 14)
            L.add(L.mask().circle(hx + s * 97, 270, 16), (250, 170, 190), 6, gloss=0.1)
        brx, bry = 168, 140
        arm.update(r=36, hand=38, length=110)
    elif kind == "frog":
        arm.update(r=29, hand=35)
        belly = _mix(c, (245, 240, 150), 0.6)
        eyes = dict(dx=86, y=318, rx=40, ry=44, style="big")
        mouth = dict(x=320, y=488, w=92, kind="wide")
    elif kind == "dog":
        tail = L.mask().path(_bez((bx + 125, by + 40), (bx + 220, by + 20), (bx + 210, by - 70), 16), 22, 14)
        L.add(tail, c, 12)
        belly = (250, 240, 228)
    elif kind == "child":
        skin, hair = P["skin"], P["hair"]
        brx, bry, by = 132, 128, 645
        arm = dict(kind="arm", length=110, r=28, hand=32, color=skin, sleeve=P["shirt"], skin=skin)
        eyes = dict(dx=58, y=430, rx=33, ry=40, style="big")
        mouth = dict(x=320, y=515, w=30, kind="smile")
        feet_col = rng.choice([(240, 70, 70), (60, 120, 220), (250, 250, 250)])
        hr = 160
        # hair behind the head (a soft bob)
        hb = L.mask().ellipse(hx, hy - 12, hr + 14, hr + 8)
        L.add(hb, hair, 34)

    # ---- body
    bm = L.mask().ellipse(bx, by, brx, bry)
    alb = L.albedo(c)
    if kind == "child":
        pants = L.mask().rect(bx - brx, by + 30, bx + brx, by + bry + 10, 0)
        L.paint(alb, pants, P.get("pants", (70, 110, 200)))
    elif kind == "owl":
        L.paint(alb, L.mask().ellipse(bx, by + 20, brx * 0.7, bry * 0.78), belly, blur=3)
        sc = L.mask()
        for row in range(3):
            for col in range(-2 + row % 2, 3, 2):
                x, y = bx + col * 30, by - 10 + row * 34
                sc.ellipse(x, y, 15, 9)
                sc.ellipse(x, y - 6, 15, 9, fill=0)
        L.paint(alb, sc, _dark(belly, 0.82), blur=1)
    else:
        L.paint(alb, L.mask().ellipse(bx, by + 18, brx * 0.66, bry * 0.72), belly, blur=4)
    L.add(bm, alb, brx * 0.42)

    # ---- feet
    for s in (-1, 1):
        if kind in ("duck", "owl", "frog"):
            fm = L.mask().ellipse(bx + s * 70, 758, 66 if kind != "owl" else 50, 26)
            for t in (-1, 0, 1):
                fm.circle(bx + s * 70 + t * 30, 770, 18)
        else:
            fm = L.mask().ellipse(bx + s * 72, 752, 62, 34)
        L.add(fm, feet_col if kind != "frog" else _dark(c, 0.92), 18, shadow=0.25)

    # ---- head
    hm = L.mask()
    halb = None
    if kind == "frog":
        hm.ellipse(hx, 440, 188, 138)
        for s in (-1, 1):
            hm.circle(hx + s * 86, 335, 64)
        hr = 170
    elif kind == "owl":
        hm.ellipse(hx, hy + 5, hr + 8, hr)
    else:
        hm.circle(hx, hy, hr)
    if kind == "cat":
        halb = L.albedo(c)
        st = L.mask()
        for i in (-1, 0, 1):
            st.ellipse(hx + i * 30, hy - hr + 34, 9, 34, rot=i * 14)
        L.paint(halb, st, _dark(c, 0.82), blur=2)
    elif kind == "owl":
        halb = L.albedo(c)
        disk = L.mask()
        for s in (-1, 1):
            disk.circle(hx + s * 68, 412, 82)
        L.paint(halb, disk, _light(c, 0.6), blur=4)
    elif kind == "dog":
        halb = L.albedo(c)
        L.paint(halb, L.mask().ellipse(hx + 64, 400, 66, 72, rot=-15), _dark(c, 0.78), blur=3)
    elif kind == "child":
        halb = L.albedo(P["skin"])
        for s in (-1, 1):
            L.add(L.mask().ellipse(hx + s * 158, 448, 26, 32), P["skin"], 10)
    L.add(hm, halb if halb is not None else (P["skin"] if kind == "child" else c), hr * 0.42, shadow=0.3)

    # ---- in front of the head
    if kind == "bear":
        L.add(L.mask().ellipse(hx, 490, 74, 56), _light(c, 0.55), 26, shadow=0.2)
        L.add(L.mask().ellipse(hx, 466, 28, 19), (60, 38, 34), 9, gloss=0.6)
        mouth.update(y=516, w=24)
    elif kind == "bunny":
        L.add(L.mask().ellipse(hx, 472, 16, 12), (250, 130, 160), 6, gloss=0.5)
        mouth.update(y=496, w=24)
    elif kind == "cat":
        L.add(L.mask().poly([(hx - 15, 466), (hx + 15, 466), (hx, 484)]).get(round_r=3), (250, 125, 150), 5,
              gloss=0.5)
        wh = L.mask()
        for s in (-1, 1):
            for j in (-1, 0, 1):
                wh.path([(hx + s * 78, 488 + j * 14), (hx + s * 150, 476 + j * 22)], 2.2)
        L.flat(wh, INK, 0.75)
        mouth.update(y=494, w=26, kind="cat")
    elif kind == "dog":
        L.add(L.mask().ellipse(hx, 492, 80, 58), (252, 244, 232), 26, shadow=0.2)
        L.add(L.mask().ellipse(hx, 462, 34, 23), (45, 35, 40), 10, gloss=0.7)
        mouth.update(y=516, w=26)
        for s in (-1, 1):
            ear = L.mask().ellipse(hx + s * 150, 410, 48, 104, rot=s * 16)
            L.add(ear, _dark(c, 0.72), 22, shadow=0.3)
    elif kind == "pig":
        L.add(L.mask().ellipse(hx, 482, 62, 44), _mix(c, (240, 120, 150), 0.35), 20, shadow=0.25)
        n = L.mask()
        for s in (-1, 1):
            n.ellipse(hx + s * 20, 482, 9, 15)
        L.flat(n, (150, 60, 80), 0.9)
        mouth.update(y=543, w=28)
        eyes.update(y=398)
    elif kind == "hippo":
        L.add(L.mask().ellipse(hx, 508, 150, 100), _light(c, 0.12), 46, shadow=0.3)
        n = L.mask()
        for s in (-1, 1):
            n.ellipse(hx + s * 44, 468, 13, 9)
        L.flat(n, _dark(c, 0.5), 0.9)
        eyes.update(y=372, dx=64, rx=36, ry=42)
        mouth.update(y=530, w=78, kind="wide")
    elif kind == "duck":
        tuft = L.mask()
        for i, (dx, rot) in enumerate(((-16, -25), (0, 0), (16, 25))):
            tuft.ellipse(hx + dx, hy - hr - 18 + abs(dx) * 0.4, 11, 32, rot=rot)
        L.add(tuft, c, 9, shadow=0.15)
        bw = 70
        closed = L.mask().ellipse(hx, 488, bw, 30)
        beaks["smile"] = _shade(closed.get(), (255, 150, 40), 16, gloss=0.55, tint=light)
        op = L.mask().ellipse(hx, 476, bw, 26)
        lo = L.mask().ellipse(hx, 512, bw * 0.82, 24)
        inside = L.mask().ellipse(hx, 496, bw * 0.7, 26)
        bl = _Layers(SW, SH, U, light)
        bl.flat(inside, (120, 40, 50))
        bl.add(lo, (245, 135, 35), 14)
        bl.add(op, (255, 150, 40), 16, gloss=0.55, shadow=0.3)
        beaks["open"] = (bl.im, (0, 0))
        cheeks = True
    elif kind == "owl":
        tri = L.mask().poly([(hx - 20, 456), (hx + 20, 456), (hx, 494)]).get(round_r=4)
        beaks["smile"] = _shade(tri, (255, 165, 50), 8, gloss=0.5, tint=light)
        bl = _Layers(SW, SH, U, light)
        bl.flat(L.mask().ellipse(hx, 488, 14, 14), (120, 40, 50))
        bl.add(L.mask().poly([(hx - 20, 452), (hx + 20, 452), (hx, 482)]).get(round_r=4), (255, 165, 50), 8,
               gloss=0.5)
        bl.add(L.mask().poly([(hx - 12, 492), (hx + 12, 492), (hx, 508)]).get(round_r=3), (240, 145, 40), 6)
        beaks["open"] = (bl.im, (0, 0))
        cheeks = False
    elif kind == "elephant":
        fl = _Layers(SW, SH, U, light)
        trunk = L.mask().path([(hx, 440), (hx + 2, 490), (hx + 10, 530), (hx + 34, 548), (hx + 56, 534),
                               (hx + 60, 512)], 34, 20)
        fl.add(trunk, c, 16, shadow=0.0)
        rings = L.mask()
        for yy in (478, 500, 520):
            rings.ellipse(hx + 4 + (yy - 478) * 0.3, yy, 22, 3)
        fl.flat(rings, _dark(c, 0.75), 0.35, blur=1.5)
        front = (fl.im, (0, 0))
        eyes.update(y=398, dx=72, rx=36, ry=43)
        mouth.update(x=hx - 34, y=548, w=26)
    elif kind == "frog":
        pass
    elif kind == "child":
        hair = P["hair"]
        fr = L.mask()
        fr.ellipse(hx, hy - 92, hr * 0.98, 82)
        for i in range(-3, 4):
            fr.circle(hx + i * 40, hy - 40 - abs(i) * 4, 34)
        fr.ellipse(hx + 10, hy - hr - 6, 26, 34, rot=30)
        L.add(fr.get(round_r=4), hair, 22, shadow=0.35)
        L.add(L.mask().ellipse(hx, 474, 17, 13), _dark(P["skin"], 0.95), 8, gloss=0.3)

    if cheeks:
        bl = L.mask()
        cy = mouth["y"] - 20 if kind not in ("hippo", "frog") else eyes["y"] + 70
        cdx = 112 if kind not in ("frog", "hippo") else 125
        for s in (-1, 1):
            bl.ellipse(hx + s * cdx, cy, 28, 18)
        L.flat(bl, (255, 110, 130), 0.42, blur=8)

    sh = (bx - brx * 0.80, by - bry * 0.55), (bx + brx * 0.80, by - bry * 0.55)
    left = _arm_sprite(arm["kind"], arm["length"], arm["r"], arm["hand"], arm["color"], light,
                       arm.get("sleeve"), arm.get("skin"))
    right = ImageOps.mirror(left)
    fb = (hx - hr - 20, eyes["y"] - eyes["ry"] - 40, hx + hr + 20, min(SH - 1, mouth["y"] + mouth["w"] + 60))
    return Rig(kind=kind, color=c, base=L.im, arms=(left, right), shoulders=sh, eyes=eyes, mouth=mouth,
               face_box=fb, beaks=beaks, front=front, size=SIZE[kind], head=(hx, hy, hr))


def _comp(dst: Image.Image, src: Image.Image, x: int, y: int) -> None:
    """alpha_composite src onto dst at (x, y), clipping anything outside dst (offsets may be negative)."""
    sx0, sy0 = max(0, -x), max(0, -y)
    sx1, sy1 = min(src.width, dst.width - x), min(src.height, dst.height - y)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    dst.alpha_composite(src, (x + sx0, y + sy0), (sx0, sy0, sx1, sy1))


def _stroke(d, pts, w, fill):
    d.line(pts, fill=fill, width=max(1, int(w)), joint="curve")
    for p in (pts[0], pts[-1]):
        d.ellipse([p[0] - w / 2, p[1] - w / 2, p[0] + w / 2, p[1] + w / 2], fill=fill)


def face_variant(rig: Rig, eyes="open", mouth="smile", gaze=0) -> Image.Image:
    """Base sprite + eyes ('open'|'blink'|'happy') + mouth ('smile'|'open') with pupils looking left/centre/right."""
    key = (eyes, mouth, gaze)
    if key in rig.variants:
        return rig.variants[key]
    im = rig.base.copy()
    if rig.beaks:
        spr, off = rig.beaks["open" if mouth == "open" else "smile"]
        im.alpha_composite(spr, off)
    x0, y0, x1, y1 = rig.face_box
    k = 3 * U
    lay = Image.new("RGBA", (int((x1 - x0) * k), int((y1 - y0) * k)), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)

    def P(x, y):
        return ((x - x0) * k, (y - y0) * k)

    e = rig.eyes
    hx = rig.head[0]
    for s in (-1, 1):
        cx, cy, rx, ry = hx + s * e["dx"], e["y"], e["rx"], e["ry"]
        if eyes == "open":
            if e["style"] == "owl":
                d.ellipse([*P(cx - rx * 1.12, cy - ry * 1.12), *P(cx + rx * 1.12, cy + ry * 1.12)],
                          fill=(255, 190, 70))
            d.ellipse([*P(cx - rx, cy - ry), *P(cx + rx, cy + ry)], fill=(214, 220, 236), outline=INK,
                      width=int(3.2 * k))
            d.ellipse([*P(cx - rx * 0.86 - rx * 0.06, cy - ry * 0.88 - ry * 0.06),
                       *P(cx + rx * 0.86 - rx * 0.06, cy + ry * 0.84 - ry * 0.06)], fill=(255, 255, 255))
            px, py = cx + gaze * rx * 0.2, cy + ry * 0.1
            prx, pry = rx * 0.64, ry * 0.66
            d.ellipse([*P(px - prx, py - pry), *P(px + prx, py + pry)], fill=(38, 26, 32))
            d.ellipse([*P(px - prx * 0.7, py + pry * 0.05), *P(px + prx * 0.7, py + pry * 0.9)], fill=(78, 50, 52))
            d.ellipse([*P(px - prx * 0.62, py - pry * 0.62), *P(px + prx * 0.62, py + pry * 0.58)],
                      fill=(30, 20, 26))
            hr1 = prx * 0.42
            d.ellipse([*P(px - prx * 0.38 - hr1, py - pry * 0.4 - hr1), *P(px - prx * 0.38 + hr1,
                                                                             py - pry * 0.4 + hr1)],
                      fill=(255, 255, 255))
            hr2 = prx * 0.17
            d.ellipse([*P(px + prx * 0.4 - hr2, py + pry * 0.38 - hr2),
                       *P(px + prx * 0.4 + hr2, py + pry * 0.38 + hr2)], fill=(255, 255, 255))
        elif eyes == "happy":
            pts = [P(cx + rx * 0.9 * math.cos(a), cy + ry * 0.2 - ry * 0.55 * math.sin(a))
                   for a in np.linspace(0.15, math.pi - 0.15, 14)]
            _stroke(d, pts, 7.5 * k, INK)
        else:  # blink / sleep
            pts = [P(cx + rx * 0.9 * math.cos(a), cy - ry * 0.05 + ry * 0.38 * math.sin(a))
                   for a in np.linspace(0.15, math.pi - 0.15, 14)]
            _stroke(d, pts, 6.5 * k, INK)
            for j in (-1, 1):
                ex = cx + j * rx * 0.85
                _stroke(d, [P(ex, cy + ry * 0.05), P(ex + j * rx * 0.25, cy - ry * 0.15)], 4 * k, INK)
    m = rig.mouth
    mx, my, mw = m["x"], m["y"], m["w"]
    if m["kind"].startswith("beak"):
        pass
    elif mouth == "open":
        top = _bez((mx - mw, my - mw * 0.15), (mx, my + mw * 0.12), (mx + mw, my - mw * 0.15), 16)
        bot = [(mx + mw * math.cos(a), my - mw * 0.1 + mw * 0.95 * math.sin(a)) for a in np.linspace(0, math.pi, 20)]
        poly = [P(*p) for p in top + bot]
        mm = Image.new("L", lay.size, 0)
        ImageDraw.Draw(mm).polygon(poly, fill=255)
        d.polygon(poly, fill=(120, 34, 48))
        tongue = Image.new("L", lay.size, 0)
        ImageDraw.Draw(tongue).ellipse([*P(mx - mw * 0.58, my + mw * 0.42), *P(mx + mw * 0.58, my + mw * 1.15)],
                                       fill=255)
        tongue = Image.fromarray(np.minimum(np.asarray(tongue), np.asarray(mm)))
        lay.paste((245, 120, 135, 255), (0, 0), tongue)
        if rig.kind == "hippo":
            for s in (-1, 1):
                d.rounded_rectangle([*P(mx + s * mw * 0.45 - 9, my - mw * 0.08), *P(mx + s * mw * 0.45 + 9,
                                                                                      my + mw * 0.2)],
                                    radius=3 * k, fill=(255, 255, 250))
        d.line(poly + [poly[0]], fill=INK, width=int(3.5 * k), joint="curve")
    elif m["kind"] == "cat":
        for s in (-1, 1):
            pts = [P(mx + s * mw * 0.5 * (1 - math.cos(a)), my + mw * 0.35 * math.sin(a))
                   for a in np.linspace(0, math.pi, 12)]
            _stroke(d, pts, 5 * k, INK)
        _stroke(d, [P(mx, my - 10), P(mx, my)], 4.5 * k, INK)
    else:
        pts = _bez((mx - mw, my - mw * 0.12), (mx, my + mw * 0.75), (mx + mw, my - mw * 0.12), 18)
        _stroke(d, [P(*p) for p in pts], max(5.0, mw * 0.17) * k, INK)
    small = lay.resize((int(round((x1 - x0) * U)), int(round((y1 - y0) * U))), LANCZOS)
    im.alpha_composite(small, (int(round(x0 * U)), int(round(y0 * U))))
    if rig.front is not None:
        im.alpha_composite(*rig.front)
    rig.variants[key] = im
    return im


def pose_sprite(rig: Rig, arm_l=0.0, arm_r=0.0, eyes="open", mouth="smile", gaze=0) -> Image.Image:
    """Full character at design resolution with arms rotated outward by the given angles (degrees, 0 = down)."""
    im = face_variant(rig, eyes, mouth, gaze).copy()
    for side, ang in ((0, arm_l), (1, arm_r)):
        a, (ox, oy) = _arm_rotated(rig, side, ang)
        sx, sy = rig.shoulders[side]
        _comp(im, a, int(round(sx * U + ox)), int(round(sy * U + oy)))
    return im


def _arm_rotated(rig: Rig, side: int, ang: float):
    """Arm sprite rotated outward by ang degrees (quantised to 3 degrees, cached, cropped to its pixels)."""
    q = int(round(ang / 3.0)) * 3
    hit = rig.arm_cache.get((side, q))
    if hit is None:
        arm = rig.arms[side]
        a = arm.rotate((-q if side == 0 else q), resample=BICUBIC) if q else arm
        bb = a.getbbox() or (0, 0, 1, 1)
        hit = rig.arm_cache[(side, q)] = (a.crop(bb), (bb[0] - arm.width / 2, bb[1] - arm.height / 2))
    return hit


# ----------------------------------------------------------------------------------------------------- settings
SETTINGS = ["meadow", "jungle", "beach", "farm", "park", "ocean", "night", "snow", "garden", "waterfall", "bedroom"]


@dataclass
class Mover:
    """A small moving prop: frames (RGBA at canvas scale) and fn(t) -> (x, y, frame_index) centre, or None."""
    frames: list
    fn: object
    key: int = 0


@dataclass
class Setting:
    name: str
    bg: Image.Image
    back: list
    front: list
    feet: float = 1600.0
    light: tuple | None = None


def _sky(top, bottom, horizon=1150):
    t = np.clip(np.linspace(0, 1, CH, dtype=np.float32) / (horizon / CH), 0, 1)[:, None, None] ** 0.85
    col = np.array(top, np.float32) * (1 - t) + np.array(bottom, np.float32) * t
    return np.repeat(col, CW, axis=1)


def _glow(arr, x, y, r, color, k=0.6, power=2.0):
    yy, xx = np.ogrid[0:arr.shape[0], 0:arr.shape[1]]
    d = np.sqrt((xx - x) ** 2 + (yy - y) ** 2) / r
    g = np.exp(-(d ** power)) * k
    arr += (np.array(color, np.float32) - arr) * g[..., None]
    return arr


def _hill(L, base, amp, color, rng, waves=2.0, soft=70, ambient=0.64, gloss=0.06):
    ph, ph2 = rng.uniform(0, 6.28), rng.uniform(0, 6.28)
    pts = [(x, base - amp * (0.55 * math.sin(x / CW * math.pi * waves + ph)
                             + 0.45 * math.sin(x / CW * math.pi * waves * 2.1 + ph2)))
           for x in range(-40, CW + 41, 16)]
    m = L.mask().poly(pts + [(CW + 40, CH + 40), (-40, CH + 40)])
    L.add(m, color, soft, ambient=ambient, gloss=gloss)


def _cloud_sprite(rng, w=340):
    h = int(w * 0.6)
    L = _Layers(w, h)
    m = L.mask()
    base = h * 0.74
    for i in range(4):
        x = w * (0.22 + 0.56 * i / 3)
        r = w * rng.uniform(0.13, 0.17) * (1.35 if i in (1, 2) else 1.0)
        m.circle(x, base - r * 0.7, r)
    m.rect(w * 0.12, base - h * 0.22, w * 0.88, base + h * 0.02, rad=h * 0.12)
    L.add(m, (255, 255, 255), h * 0.2, gloss=0.08, ambient=0.8)
    return L.im


def _tree(L, x, ground, h, crown, rng, trunk=(150, 100, 65)):
    L.add(L.mask().path([(x, ground), (x, ground - h * 0.55)], h * 0.07, h * 0.055), trunk, h * 0.04)
    m = L.mask()
    r = h * 0.3
    cy = ground - h * 0.68
    for dx, dy, k in ((0, -0.35, 1.0), (-0.55, 0.1, 0.8), (0.55, 0.1, 0.8), (-0.25, 0.25, 0.75), (0.3, 0.3, 0.75)):
        m.circle(x + dx * r, cy + dy * r, r * k)
    L.add(m, crown, r * 0.5, shadow=0.25, gloss=0.12)


def _flowers(L, rng, n, area, colors, size=(9, 15)):
    x0, y0, x1, y1 = area
    by_col = {}
    centres = L.mask()
    stems = L.mask()
    for _ in range(n):
        x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
        r = rng.uniform(*size) * (0.7 + 0.6 * (y - y0) / max(1, y1 - y0))
        col = rng.choice(colors)
        m = by_col.setdefault(col, L.mask())
        stems.path([(x, y + r * 0.5), (x, y + r * 2.6)], max(1.5, r * 0.14))
        for k in range(5):
            a = 2 * math.pi * k / 5
            m.circle(x + math.cos(a) * r * 0.75, y + math.sin(a) * r * 0.75, r * 0.55)
        centres.circle(x, y, r * 0.38)
    L.flat(stems, (70, 150, 60), 0.9)
    for col, m in by_col.items():
        L.add(m, col, 4, gloss=0.2, ambient=0.7)
    L.add(centres, (255, 190, 40), 3, gloss=0.3)


def _grass_texture(L, rng, y0, y1, color, n=420):
    m = L.mask()
    for _ in range(n):
        x, y = rng.uniform(-10, CW + 10), rng.uniform(y0, y1)
        k = 0.6 + 0.8 * (y - y0) / max(1, y1 - y0)
        for j in (-1, 0, 1):
            m.path([(x + j * 5 * k, y), (x + j * 9 * k, y - 16 * k)], 2.0 * k, 0.8 * k)
    L.flat(m, color, 0.55)


def _butterfly_frames(color):
    frames = []
    for k in (1.0, 0.7, 0.35, 0.7):
        L = _Layers(90, 72)
        m = L.mask()
        for s in (-1, 1):
            m.ellipse(45 + s * 19 * k, 28, 19 * k + 1, 18, rot=s * 18)
            m.ellipse(45 + s * 14 * k, 50, 13 * k + 1, 12, rot=-s * 18)
        L.add(m, color, 6, gloss=0.3, ambient=0.7)
        L.add(L.mask().ellipse(45, 40, 5, 18), (70, 45, 60), 3)
        frames.append(L.im)
    return frames


def _bee_frames():
    frames = []
    for k in (1.0, 0.4):
        L = _Layers(80, 64)
        L.flat(L.mask().ellipse(34, 18, 12, 16 * k + 2, rot=-20).ellipse(48, 18, 12, 16 * k + 2, rot=20),
               (235, 245, 255), 0.8)
        alb = L.albedo((255, 205, 40))
        st = L.mask()
        for x in (30, 44):
            st.rect(x - 4, 20, x + 4, 60)
        L.paint(alb, st, (60, 45, 40))
        L.add(L.mask().ellipse(40, 40, 22, 16), alb, 7, gloss=0.4)
        frames.append(L.im)
    return frames


def _twinkle_frames(color, r=14, levels=4, glow=True):
    frames = []
    for lv in range(levels):
        k = 0.3 + 0.7 * lv / (levels - 1)
        size = int(r * 4)
        im = Image.new("RGBA", (size, size), color + (0,))
        m = Image.new("L", (size * 2, size * 2), 0)
        d = ImageDraw.Draw(m)
        c = size
        rr = r * 2 * (0.75 + 0.25 * k)
        d.polygon([(c, c - rr), (c + rr * 0.22, c - rr * 0.22), (c + rr, c), (c + rr * 0.22, c + rr * 0.22),
                   (c, c + rr), (c - rr * 0.22, c + rr * 0.22), (c - rr, c), (c - rr * 0.22, c - rr * 0.22)],
                  fill=255)
        m = m.reduce(2)
        if glow:
            g = m.filter(ImageFilter.GaussianBlur(r * 0.6))
            m = Image.fromarray(np.maximum(np.asarray(m), (np.asarray(g) * 0.8).astype(np.uint8)))
        im.putalpha(m.point(lambda v: int(v * k)))
        frames.append(im)
    return frames


def _dot_frames(color, r, levels=1, glow=0.0, alpha=1.0):
    frames = []
    for lv in range(levels):
        k = (0.25 + 0.75 * lv / max(1, levels - 1)) if levels > 1 else 1.0
        pad = int(r * (1 + glow * 3)) + 2
        size = 2 * pad
        m = Image.new("L", (size, size), 0)
        ImageDraw.Draw(m).ellipse([pad - r, pad - r, pad + r, pad + r], fill=255)
        if glow:
            g = m.filter(ImageFilter.GaussianBlur(r * glow * 1.4))
            m = Image.fromarray(np.maximum(np.asarray(m.filter(ImageFilter.GaussianBlur(r * 0.25))),
                                           np.minimum(255, np.asarray(g, np.float32) * 1.6).astype(np.uint8)))
        else:
            m = m.filter(ImageFilter.GaussianBlur(max(0.6, r * 0.2)))
        im = Image.new("RGBA", (size, size), color + (0,))
        im.putalpha(m.point(lambda v: int(v * k * alpha)))
        frames.append(im)
    return frames


def _bubble_frame(r):
    size = int(r * 2 + 6)
    L = _Layers(size, size)
    c = size / 2
    L.flat(L.mask().circle(c, c, r), (200, 235, 255), 0.25)
    ring = L.mask().circle(c, c, r)
    ring.circle(c, c, r - max(2, r * 0.14), fill=0)
    L.flat(ring, (235, 250, 255), 0.85)
    L.flat(L.mask().ellipse(c - r * 0.38, c - r * 0.4, r * 0.25, r * 0.16, rot=-40), (255, 255, 255), 0.95)
    return L.im


def _fish_frames(color, w=120):
    h = int(w * 0.7)
    L = _Layers(w, h)
    L.add(L.mask().poly([(w * 0.72, h * 0.5), (w * 0.98, h * 0.18), (w * 0.94, h * 0.5), (w * 0.98, h * 0.82)])
          .get(round_r=3), _dark(color, 0.85), 6)
    alb = L.albedo(color)
    L.paint(alb, L.mask().ellipse(w * 0.42, h * 0.5, w * 0.08, h * 0.34), _light(color, 0.6), blur=1)
    L.add(L.mask().ellipse(w * 0.42, h * 0.5, w * 0.34, h * 0.3), alb, h * 0.14, gloss=0.4)
    L.flat(L.mask().circle(w * 0.24, h * 0.44, h * 0.09), (255, 255, 255))
    L.flat(L.mask().circle(w * 0.23, h * 0.45, h * 0.055), (30, 25, 35))
    return [L.im, ImageOps.mirror(L.im)]


def _sway_frames(draw, w, h, n=8):
    """Pre-render a swaying prop: draw(L, sway) for sway in -1..1."""
    out = []
    for i in range(n):
        L = _Layers(w, h)
        draw(L, math.sin(2 * math.pi * i / n))
        out.append(L.im)
    return out


def _float(seed, a, b):
    return random.Random(seed).uniform(a, b)


def _clouds(rng, n=3, y=(150, 620), speed=(8, 16)):
    out = []
    for i in range(n):
        spr = _cloud_sprite(rng, int(rng.uniform(260, 400)))
        x0, yy, sp = rng.uniform(0, CW), rng.uniform(*y), rng.uniform(*speed) * rng.choice((-1, 1))
        span = CW + spr.width + 100

        def fn(t, x0=x0, yy=yy, sp=sp, span=span, w=spr.width):
            return ((x0 + sp * t + w / 2) % span) - w / 2 - 50, yy + 6 * math.sin(t * 0.4 + x0), 0
        out.append(Mover([spr], fn))
    return out


def _butterflies(rng, n=2, area=(150, 900, 930, 1300)):
    out = []
    cols = [(255, 140, 190), (120, 180, 255), (255, 200, 60), (180, 130, 240), (255, 150, 90)]
    for i in range(n):
        frames = _butterfly_frames(rng.choice(cols))
        cx, cy = rng.uniform(area[0], area[2]), rng.uniform(area[1], area[3])
        ph = rng.uniform(0, 6.28)

        def fn(t, cx=cx, cy=cy, ph=ph):
            return (cx + 160 * math.sin(t * 0.45 + ph), cy + 70 * math.sin(t * 0.9 + ph * 2)
                    + 18 * math.sin(t * 5 + ph), int(t * 14 + ph * 3) % 4)
        out.append(Mover(frames, fn))
    return out


def _static(img, x, y):
    return Mover([img], lambda t, x=x, y=y: (x, y, 0))


def _grass_tuft(w=220, h=120, color=(80, 175, 70), seed=0):
    rng = random.Random(seed)
    L = _Layers(w, h)
    m = L.mask()
    for i in range(9):
        x = w * (0.1 + 0.8 * i / 8) + rng.uniform(-6, 6)
        tip = (x + rng.uniform(-30, 30), rng.uniform(h * 0.05, h * 0.4))
        m.path(_bez((x, h), (x + (tip[0] - x) * 0.2, h * 0.6), tip, 10), 9, 2)
    L.add(m, color, 5, gloss=0.15, ambient=0.6)
    return L.im


def _puddle(L, x, y, rx=330, ry=72):
    L.add(L.mask().ellipse(x, y, rx, ry), (110, 185, 245), 22, gloss=0.9, spec_pow=12, ambient=0.75)
    L.flat(L.mask().ellipse(x - rx * 0.3, y - ry * 0.3, rx * 0.35, ry * 0.18), (255, 255, 255), 0.45, blur=4)


def _outdoor(rng, sky, hills, ground, sun=True, horizon=1150):
    arr = _sky(*sky, horizon=horizon)
    if sun:
        _glow(arr, 860, 250, 520, (255, 250, 215), 0.55)
    bg = Image.fromarray(arr.astype(np.uint8)).convert("RGBA")
    L = _Layers(CW, CH)
    L.im = bg
    if sun:
        L.add(L.mask().circle(860, 250, 82), (255, 222, 90), 30, gloss=0.25, ambient=0.95)
    for base, amp, col, waves in hills:
        _hill(L, base, amp, col, rng, waves)
    _hill(L, ground[0], ground[1], ground[2], rng, 1.2, soft=60)
    return L


def build_setting(name: str, seed: int = 0, puddle: bool = False) -> Setting:
    rng = random.Random(seed * 7 + SETTINGS.index(name) if name in SETTINGS else seed)
    back, front, light, feet = [], [], None, 1600.0
    flower_cols = [(255, 255, 255), (255, 120, 170), (255, 220, 70), (240, 80, 90), (190, 140, 255)]
    if name in ("meadow", "farm", "park", "garden"):
        L = _outdoor(rng, ((92, 178, 250), (200, 236, 255)),
                     [(1060, 60, (160, 216, 128), 2.2), (1150, 50, (126, 200, 96), 1.6)],
                     (1290, 22, (110, 194, 82)))
        if name == "meadow":
            for x, y, h in ((140, 1105, 230), (960, 1120, 200), (760, 1150, 150)):
                _tree(L, x, y, h, (86, 176, 80), rng)
            _flowers(L, rng, 70, (0, 1310, CW, 1900), flower_cols)
        elif name == "farm":
            # a friendly red barn, fence and hay bale
            L.add(L.mask().rect(90, 860, 430, 1200, 18), (225, 70, 60), 30, gloss=0.1)
            L.add(L.mask().poly([(60, 880), (260, 690), (460, 880)]).get(round_r=8), (150, 70, 60), 26)
            L.add(L.mask().rect(195, 990, 325, 1200, 10), (250, 245, 235), 14, shadow=0.3)
            L.add(L.mask().rect(212, 1005, 308, 1200, 6), (185, 60, 55), 10)
            L.add(L.mask().circle(260, 800, 34), (250, 245, 235), 10)
            L.add(L.mask().circle(260, 800, 22), (120, 60, 50), 6)
            fence = L.mask()
            for x in range(470, CW + 60, 90):
                fence.rect(x - 14, 1130, x + 14, 1290, 10)
            fence.rect(450, 1170, CW + 40, 1196, 10).rect(450, 1236, CW + 40, 1262, 10)
            L.add(fence, (250, 248, 240), 10, shadow=0.2, gloss=0.1)
            L.add(L.mask().ellipse(880, 1290, 120, 80), (240, 200, 90), 30, gloss=0.08, shadow=0.2)
            L.flat(L.mask().path([(780, 1280), (980, 1270)], 3).path([(790, 1305), (975, 1300)], 3),
                   (200, 155, 60), 0.6)
            _flowers(L, rng, 35, (0, 1340, CW, 1900), flower_cols)
        elif name == "park":
            for x, y, h, col in ((130, 1150, 330, (80, 175, 85)), (930, 1140, 360, (100, 190, 80)),
                                 (560, 1100, 210, (70, 160, 90))):
                _tree(L, x, y, h, col, rng)
            path = L.mask().poly([(470, 1290), (610, 1290), (900, CH + 20), (180, CH + 20)])
            L.add(path.get(round_r=6), (236, 214, 170), 20, gloss=0.05, ambient=0.75)
            _flowers(L, rng, 40, (0, 1320, CW, 1900), flower_cols)
            bal = _Layers(120, 260)
            bal.flat(bal.mask().path(_bez((60, 120), (40, 190), (64, 258), 12), 1.6), (90, 90, 100), 0.8)
            bal.add(bal.mask().ellipse(60, 64, 50, 60).poly([(52, 118), (68, 118), (60, 130)]), (240, 70, 80),
                    22, gloss=0.6)
            back.append(Mover([bal.im], lambda t: (210 + 30 * math.sin(t * 0.7), 900 - 22 * t
                                                   + 8 * math.sin(t * 1.3), 0)))
        else:  # garden
            hedge = L.mask()
            for x in range(-40, CW + 60, 70):
                hedge.circle(x, 1110 + 10 * math.sin(x), 62)
            hedge.rect(-40, 1110, CW + 40, 1260)
            L.add(hedge, (70, 160, 75), 40, gloss=0.08)
            fence = L.mask()
            for x in range(20, CW + 40, 64):
                fence.poly([(x - 20, 1300), (x - 20, 1170), (x, 1145), (x + 20, 1170), (x + 20, 1300)])
            fence.rect(-10, 1195, CW + 10, 1215, 6).rect(-10, 1255, CW + 10, 1275, 6)
            L.add(fence.get(round_r=3), (252, 250, 245), 8, shadow=0.25, gloss=0.1)
            for x in (80, 1000):
                L.add(L.mask().path([(x, 1500), (x + 6, 1010)], 9, 7), (80, 160, 60), 6)
                pet = L.mask()
                for k in range(12):
                    a = 2 * math.pi * k / 12
                    pet.ellipse(x + 6 + math.cos(a) * 60, 990 + math.sin(a) * 60, 34, 16, rot=math.degrees(a))
                L.add(pet, (255, 205, 40), 10, gloss=0.2)
                L.add(L.mask().circle(x + 6, 990, 40), (150, 90, 40), 16, gloss=0.2)
            _flowers(L, rng, 90, (0, 1320, CW, 1900), flower_cols, size=(11, 19))
            back.append(Mover(_bee_frames(), lambda t: (300 + 220 * math.sin(t * 0.5), 1000
                                                        + 60 * math.sin(t * 1.4), int(t * 20) % 2)))
            back.append(Mover(_bee_frames(), lambda t: (800 - 200 * math.sin(t * 0.4 + 2), 880
                                                        + 50 * math.sin(t * 1.2), int(t * 20 + 1) % 2)))
        _grass_texture(L, rng, 1300, CH, (80, 165, 65))
        if puddle:
            _puddle(L, 540, 1600, 440, 95)
        back += _clouds(rng, 3)
        back += _butterflies(rng, 2 if name != "garden" else 3)
        front += [_static(_grass_tuft(seed=1), 70, 1880), _static(_grass_tuft(seed=2), 1010, 1885)]
    elif name == "jungle":
        L = _outdoor(rng, ((140, 215, 200), (215, 245, 205)),
                     [(1000, 120, (60, 140, 90), 3.0), (1120, 90, (80, 165, 85), 2.4)],
                     (1290, 20, (104, 176, 70)), sun=False)
        for x in (60, 330, 760, 1020):
            L.add(L.mask().path([(x, 1300), (x + 10, 400)], 34, 26), (120, 85, 60), 18)
        leaves = L.mask()
        for _ in range(26):
            x, y = rng.uniform(-40, CW + 40), rng.uniform(-60, 420)
            leaves.ellipse(x, y, rng.uniform(90, 150), rng.uniform(40, 60), rot=rng.uniform(-50, 50))
        L.add(leaves, (60, 155, 75), 26, gloss=0.15, shadow=0.2)
        vines = L.mask()
        for x in (200, 520, 880):
            pts = [(x + 25 * math.sin(y / 90), y) for y in range(0, 720, 30)]
            vines.path(pts, 6)
            for y in range(120, 700, 90):
                vines.ellipse(x + 25 * math.sin(y / 90) + 18, y, 22, 11, rot=30)
        L.add(vines, (70, 150, 60), 5, gloss=0.2)
        _flowers(L, rng, 25, (0, 1320, CW, 1900), [(240, 70, 90), (255, 140, 40), (255, 90, 160)], size=(13, 20))
        _grass_texture(L, rng, 1300, CH, (70, 150, 55))

        def big_leaf(Lf, sway, side=1):
            bx, by = (60 if side > 0 else 440), 430
            for j, (ang, ln, col) in enumerate(((-38, 300, (45, 140, 65)), (-8, 360, (60, 160, 75)),
                                                 (24, 290, (52, 150, 70)))):
                a = math.radians((ang + sway * 5) * side + (14 if side > 0 else -14))
                dx, dy = math.sin(a), -math.cos(a)
                nx, ny = -dy, dx
                tip = (bx + dx * ln, by + dy * ln)
                wdt = ln * 0.24
                mid = (bx + dx * ln * 0.45, by + dy * ln * 0.45)
                pts = (_bez((bx, by), (mid[0] + nx * wdt * 1.6, mid[1] + ny * wdt * 1.6), tip, 16)
                       + _bez(tip, (mid[0] - nx * wdt * 1.6, mid[1] - ny * wdt * 1.6), (bx, by), 16))
                Lf.add(Lf.mask().poly(pts), col, 18, gloss=0.3, shadow=0.2)
                Lf.flat(Lf.mask().path([(bx, by), (bx + dx * ln * 0.85, by + dy * ln * 0.85)], 3.5, 1.5),
                        (120, 200, 110), 0.7)
        fr = _sway_frames(lambda Lf, s: big_leaf(Lf, s, 1), 500, 440)
        fl = _sway_frames(lambda Lf, s: big_leaf(Lf, s, -1), 500, 440)
        front.append(Mover(fr, lambda t: (190, 1760, int((t * 6) % 8))))
        front.append(Mover(fl, lambda t: (890, 1770, int((t * 6 + 3) % 8))))
        back += _butterflies(rng, 3, (100, 700, 980, 1250))
    elif name == "beach":
        arr = _sky((90, 185, 250), (195, 238, 255), horizon=1000)
        _glow(arr, 860, 250, 520, (255, 250, 215), 0.55)
        y = np.arange(CH)[:, None]
        sea = (y >= 990) & (y < 1250)
        t = np.clip((y - 990) / 260.0, 0, 1)[..., None]
        seacol = np.array((30, 150, 215), np.float32) * (1 - t) + np.array((90, 215, 225), np.float32) * t
        arr = np.where(sea[..., None], np.broadcast_to(seacol, arr.shape), arr)
        L = _Layers(CW, CH)
        L.im = Image.fromarray(arr.astype(np.uint8)).convert("RGBA")
        L.add(L.mask().circle(860, 250, 82), (255, 222, 90), 30, gloss=0.25, ambient=0.95)
        sand = L.mask().poly([(x, 1240 + 14 * math.sin(x / 120)) for x in range(-40, CW + 41, 20)]
                             + [(CW + 40, CH + 40), (-40, CH + 40)])
        L.add(sand, (250, 222, 160), 50, gloss=0.04, ambient=0.72)
        dots = L.mask()
        for _ in range(260):
            dots.circle(rng.uniform(0, CW), rng.uniform(1270, CH), rng.uniform(1.5, 3))
        L.flat(dots, (220, 180, 120), 0.6)
        # palm tree
        trunk = [(960 + 60 * (1 - (i / 10)) ** 2 - 60, 1330 - i * 62) for i in range(11)]
        L.add(L.mask().path(trunk, 30, 20), (190, 140, 90), 14)
        fr = L.mask()
        tx, ty = trunk[-1]
        for ang in (-150, -110, -60, -20, 20):
            a = math.radians(ang)
            fr.ellipse(tx + math.cos(a) * 120, ty + math.sin(a) * 50 + 40, 140, 34, rot=ang if abs(ang) < 90
                       else ang + 180)
        L.add(fr, (60, 170, 80), 18, gloss=0.2, shadow=0.2)
        # beach ball and shells
        bm = L.mask().circle(170, 1420, 62)
        alb = L.albedo((255, 255, 255))
        L.paint(alb, L.mask().poly([(170, 1420), (100, 1360), (130, 1345)]).poly([(170, 1420), (240, 1400),
                                                                                   (235, 1440)]), (240, 70, 70))
        L.paint(alb, L.mask().poly([(170, 1420), (150, 1490), (195, 1488)]), (60, 140, 240))
        L.add(bm, alb, 26, gloss=0.6, shadow=0.0)
        L.add(L.mask().ellipse(880, 1480, 26, 20), (255, 180, 190), 8, gloss=0.4)
        L.add(L.mask().ellipse(300, 1820, 22, 17), (255, 230, 200), 7, gloss=0.4)
        foam = []
        for i, yy in enumerate((1060, 1130, 1200)):
            f = _Layers(CW + 200, 40)
            m = f.mask()
            for x in range(0, CW + 200, 60):
                m.ellipse(x + 30, 20, 34, 5 + 2 * (i + 1))
            f.flat(m, (255, 255, 255), 0.55 + 0.1 * i, blur=1.5)
            foam.append((f.im, yy, i))
        for im, yy, i in foam:
            back.append(Mover([im], lambda t, yy=yy, i=i: (CW / 2 + 40 * math.sin(t * (0.6 + 0.2 * i) + i),
                                                           yy + 5 * math.sin(t * 1.1 + i), 0)))
        wash = _Layers(CW + 200, 60)
        wm = wash.mask()
        for x in range(0, CW + 200, 50):
            wm.circle(x + 25, 30, 16)
        wm.rect(0, 30, CW + 200, 60)
        wash.flat(wm, (255, 255, 255), 0.75, blur=2)
        back.append(Mover([wash.im], lambda t: (CW / 2, 1262 + 14 * math.sin(t * 0.9), 0)))
        back += _clouds(rng, 3, (120, 560))
    elif name == "ocean":
        arr = _sky((70, 190, 230), (20, 90, 170), horizon=1500)
        for x, k in ((250, 0.18), (520, 0.14), (820, 0.16)):
            yy, xx = np.ogrid[0:CH, 0:CW]
            d = np.abs((xx - x) - (yy * 0.25))
            g = np.clip(1 - d / (70 + yy * 0.08), 0, 1) * (1 - yy / CH) * k
            arr += (255 - arr) * g[..., None]
        L = _Layers(CW, CH)
        L.im = Image.fromarray(arr.astype(np.uint8)).convert("RGBA")
        light = (0.88, 0.97, 1.08)
        sand = L.mask().poly([(x, 1290 + 30 * math.sin(x / 160)) for x in range(-40, CW + 41, 20)]
                             + [(CW + 40, CH + 40), (-40, CH + 40)])
        L.add(sand, (225, 210, 160), 50, gloss=0.04, ambient=0.7)
        for x, y, r, col in ((120, 1300, 120, (120, 130, 150)), (980, 1330, 90, (130, 120, 140))):
            L.add(L.mask().ellipse(x, y, r * 1.3, r), col, r * 0.4, gloss=0.2)
        coral = L.mask()
        for x0, y0 in ((240, 1320), (870, 1300)):
            for k in range(5):
                a = math.radians(-90 + (k - 2) * 28)
                coral.path([(x0, y0), (x0 + math.cos(a) * 90, y0 + math.sin(a) * 120)], 18, 12)
                coral.circle(x0 + math.cos(a) * 90, y0 + math.sin(a) * 120, 16)
        L.add(coral, (255, 120, 140), 10, gloss=0.3)
        L.add(L.mask().circle(700, 1350, 26).circle(740, 1360, 20), (255, 170, 60), 10, gloss=0.4)

        def weed(Lw, sway):
            pts = [(60 + sway * 30 * (1 - y / 520) ** 2 + 12 * math.sin(y / 50), y) for y in range(520, 0, -20)]
            Lw.add(Lw.mask().path(pts, 16, 7), (60, 170, 110), 8, gloss=0.25)
        wf = _sway_frames(weed, 120, 540)
        for x, ph in ((60, 0), (150, 3), (950, 5), (1030, 2)):
            back.append(Mover(wf, lambda t, x=x, ph=ph: (x, 1080 + ph * 8, int((t * 5 + ph) % 8))))
        for i in range(4):
            fr = _fish_frames(rng.choice([(255, 150, 50), (255, 210, 60), (120, 200, 255), (255, 120, 170)]))
            y0, sp, x0 = rng.uniform(450, 1100), rng.uniform(40, 80) * rng.choice((-1, 1)), rng.uniform(0, CW)
            back.append(Mover(fr, lambda t, y0=y0, sp=sp, x0=x0: (((x0 + sp * t) % (CW + 300)) - 150,
                                                                  y0 + 20 * math.sin(t * 1.5 + x0),
                                                                  0 if sp < 0 else 1)))
        bubbles = [_bubble_frame(r) for r in (8, 12, 18)]
        for i in range(16):
            x0, sp, ph = rng.uniform(40, CW - 40), rng.uniform(60, 130), rng.uniform(0, 2000)
            front.append(Mover([bubbles[i % 3]], lambda t, x0=x0, sp=sp, ph=ph: (
                x0 + 14 * math.sin(t * 2 + ph), CH + 40 - ((ph + sp * t) % (CH + 80)), 0)))
    elif name == "night":
        L = _outdoor(rng, ((18, 26, 78), (80, 70, 150)),
                     [(1060, 70, (45, 60, 120), 2.0), (1160, 60, (50, 80, 130), 1.5)],
                     (1290, 20, (50, 105, 105)), sun=False)
        arr = np.asarray(L.im).astype(np.float32)[..., :3]
        _glow(arr, 820, 300, 300, (200, 210, 255), 0.35)
        L.im = Image.fromarray(arr.astype(np.uint8)).convert("RGBA")
        moon = L.mask().circle(820, 300, 95)
        moon.circle(860, 270, 88, fill=0)
        L.add(moon, (255, 240, 170), 22, gloss=0.2, ambient=0.9)
        _flowers(L, rng, 25, (0, 1320, CW, 1900), [(200, 200, 255), (255, 200, 230)])
        _grass_texture(L, rng, 1300, CH, (40, 90, 85))
        light = (0.84, 0.86, 1.02)
        star_frames = _twinkle_frames((255, 250, 210), 10)
        for i in range(34):
            x, y, ph, w = rng.uniform(20, CW - 20), rng.uniform(30, 980), rng.uniform(0, 6.3), rng.uniform(1.5, 4)
            back.append(Mover(star_frames, lambda t, x=x, y=y, ph=ph, w=w: (
                x, y, int((0.5 + 0.5 * math.sin(t * w + ph)) * 3.99))))
        ff = _dot_frames((255, 240, 120), 5, levels=4, glow=1.5)
        for i in range(10):
            x, y, ph = rng.uniform(60, CW - 60), rng.uniform(1100, 1700), rng.uniform(0, 6.3)
            front.append(Mover(ff, lambda t, x=x, y=y, ph=ph: (
                x + 50 * math.sin(t * 0.5 + ph), y + 30 * math.sin(t * 0.8 + ph * 2),
                int((0.5 + 0.5 * math.sin(t * 3 + ph)) * 3.99))))
    elif name == "snow":
        L = _outdoor(rng, ((150, 195, 240), (225, 238, 252)),
                     [(1060, 90, (225, 235, 250), 2.0), (1160, 60, (238, 244, 255), 1.4)],
                     (1290, 20, (246, 249, 255)), sun=True)
        for x, y, h in ((110, 1150, 330), (980, 1140, 300), (300, 1080, 190), (800, 1070, 170)):
            L.add(L.mask().rect(x - 12, y - 40, x + 12, y, 4), (130, 90, 60), 8)
            for k in range(3):
                w2, top = h * (0.42 - k * 0.1), y - 30 - k * h * 0.26
                L.add(L.mask().poly([(x - w2, top), (x + w2, top), (x, top - h * 0.42)]).get(round_r=6),
                      (60, 140, 100), 14, shadow=0.2)
                L.add(L.mask().poly([(x - w2 * 0.55, top - h * 0.18), (x + w2 * 0.55, top - h * 0.18),
                                     (x, top - h * 0.42)]).get(round_r=5), (250, 252, 255), 8)
        sm = L.mask()
        sm.circle(200, 1420, 80).circle(200, 1310, 58)
        L.add(sm, (250, 252, 255), 30, gloss=0.2, shadow=0.15)
        L.flat(L.mask().circle(182, 1300, 7).circle(218, 1300, 7).circle(200, 1400, 7).circle(200, 1440, 7),
               (50, 50, 60))
        L.add(L.mask().poly([(200, 1315), (200, 1330), (250, 1322)]).get(round_r=2), (255, 140, 40), 4)
        light = (0.97, 1.0, 1.06)
        flakes = _dot_frames((255, 255, 255), 6)
        flakes_big = _dot_frames((255, 255, 255), 9)
        for i in range(46):
            x0, sp, ph = rng.uniform(0, CW), rng.uniform(50, 110), rng.uniform(0, 3000)
            (front if i % 3 == 0 else back).append(Mover(flakes_big if i % 3 == 0 else flakes,
                                                         lambda t, x0=x0, sp=sp, ph=ph: (
                x0 + 30 * math.sin(t * 0.8 + ph), ((ph + sp * t) % (CH + 60)) - 30, 0)))
    elif name == "waterfall":
        L = _outdoor(rng, ((100, 185, 250), (205, 238, 255)), [], (1300, 20, (110, 194, 82)), sun=True)
        arr = np.asarray(L.im).astype(np.float32)
        rb = np.zeros((CH, CW), np.float32)
        yy, xx = np.ogrid[0:CH, 0:CW]
        d = np.sqrt((xx - 540) ** 2 + (yy - 820) ** 2)
        for i, col in enumerate([(255, 90, 90), (255, 170, 60), (255, 230, 80), (110, 210, 110), (90, 160, 255),
                                 (170, 120, 230)]):
            band = np.clip(1 - np.abs(d - (640 - i * 24)) / 13, 0, 1) * 0.38 * (yy < 820)
            arr[..., :3] += (np.array(col, np.float32) - arr[..., :3]) * band[..., None]
        L.im = Image.fromarray(arr.astype(np.uint8), "RGBA")
        rock = L.mask()
        rock.ellipse(240, 820, 260, 420).ellipse(840, 820, 260, 420).ellipse(540, 520, 330, 220)
        rock.rect(0, 800, CW, 1250)
        L.add(rock, (150, 140, 135), 90, gloss=0.08)
        moss = L.mask()
        for x in range(-20, CW + 40, 60):
            moss.circle(x, 430 + 140 * abs(math.sin(x / 300)) + (0 if 380 < x < 700 else 100), 46)
        L.add(moss, (90, 175, 80), 24, gloss=0.1, shadow=0.15)
        L.add(L.mask().ellipse(540, 1270, 440, 90), (90, 175, 240), 30, gloss=0.8, spec_pow=10)
        stones = L.mask()
        for x in (120, 290, 800, 980):
            stones.ellipse(x, 1300 + rng.uniform(-10, 20), 70, 34)
        L.add(stones, (165, 160, 160), 20, gloss=0.2)
        _flowers(L, rng, 30, (0, 1360, CW, 1900), flower_cols)
        _grass_texture(L, rng, 1340, CH, (80, 165, 65))
        fw, fh = 230, 900
        frames = []
        base_x = np.linspace(-1, 1, fw, dtype=np.float32)[None, :]
        for k in range(8):
            yv = np.arange(fh, dtype=np.float32)[:, None]
            streak = 0.5 + 0.5 * np.sin(base_x * 23 + np.sin(base_x * 7) * 2)
            flow = 0.5 + 0.5 * np.sin((yv - k * 30) / 18 + base_x * 9)
            v = np.clip(0.55 + 0.35 * streak * flow, 0, 1)
            rgb = np.dstack([140 + 115 * v, 200 + 55 * v, np.full_like(v, 255)])
            edge = np.clip((1 - np.abs(base_x) ** 6) * 1.0, 0, 1) * np.ones_like(yv)
            a = (edge * 235).astype(np.uint8)
            frames.append(Image.fromarray(np.dstack([rgb.astype(np.uint8), a]), "RGBA"))
        back.append(Mover(frames, lambda t: (540, 380 + fh / 2 + 20, int(t * 16) % 8)))
        mist = _dot_frames((255, 255, 255), 40, alpha=0.5)
        for i in range(7):
            ph = rng.uniform(0, 6.3)
            back.append(Mover(mist, lambda t, i=i, ph=ph: (540 + (i - 3) * 50 + 15 * math.sin(t + ph),
                                                           1230 + 12 * math.sin(t * 1.7 + ph), 0)))
        back += _clouds(rng, 2, (80, 300))
        back += _butterflies(rng, 2, (120, 1000, 960, 1300))
    elif name == "bedroom":
        arr = np.zeros((CH, CW, 3), np.float32) + np.array((255, 226, 205), np.float32)
        yy, xx = np.ogrid[0:CH, 0:CW]
        stripes = ((xx // 60) % 2 == 0) & (yy < 1250)
        arr[stripes] = (255, 236, 220)
        L = _Layers(CW, CH)
        L.im = Image.fromarray(arr.astype(np.uint8)).convert("RGBA")
        L.add(L.mask().rect(-40, 1240, CW + 40, CH + 40), (215, 160, 110), 30, gloss=0.08)
        planks = L.mask()
        for y in range(1300, CH, 90):
            planks.rect(0, y, CW, y + 4)
        L.flat(planks, (175, 120, 80), 0.5)
        L.add(L.mask().rect(570, 280, 920, 720, 30), (255, 255, 255), 16, gloss=0.2)
        L.flat(L.mask().rect(600, 310, 890, 690, 16), (140, 205, 255))
        L.flat(L.mask().circle(680, 420, 34).circle(720, 400, 42).circle(765, 425, 30).rect(660, 420, 790, 455, 15),
               (255, 255, 255), 0.95)
        L.flat(L.mask().rect(741, 300, 749, 700), (255, 255, 255))
        L.add(L.mask().rect(20, 1120, 480, 1236, 18), (205, 150, 100), 24, gloss=0.1)
        for x in (40, 456):
            L.add(L.mask().rect(x - 16, 1200, x + 16, 1262, 8), (170, 115, 75), 8)
        L.add(L.mask().rect(10, 820, 96, 1250, 36).circle(53, 820, 52), (230, 175, 120), 26, shadow=0.2)
        L.add(L.mask().rect(80, 1030, 474, 1140, 30), (255, 245, 240), 30, shadow=0.25)
        L.add(L.mask().ellipse(190, 1010, 100, 50), (255, 255, 255), 30, shadow=0.25)
        L.add(L.mask().rect(240, 1010, 484, 1170, 44), (120, 170, 245), 40, shadow=0.3, gloss=0.15)
        dots = L.mask()
        for x in range(275, 470, 50):
            for y in (1050, 1100, 1145):
                dots.circle(x + (y // 50 % 2) * 20, y, 9)
        L.flat(dots, (255, 255, 255), 0.7)
        L.add(L.mask().ellipse(540, 1620, 470, 150), (190, 225, 170), 40, gloss=0.05, ambient=0.7)
        blocks = [((850, 1390), (255, 90, 90)), ((960, 1390), (80, 160, 250)), ((905, 1290), (255, 210, 60))]
        for (x, y), col in blocks:
            L.add(L.mask().rect(x - 50, y - 50, x + 50, y + 50, 16), col, 22, gloss=0.3, shadow=0.25)
        L.add(L.mask().circle(110, 1460, 60), (120, 210, 120), 26, gloss=0.6)
        light = (1.03, 0.99, 0.95)
        sp = _twinkle_frames((255, 240, 180), 9)
        for i in range(14):
            x, y, ph = rng.uniform(40, CW - 40), rng.uniform(100, 1000), rng.uniform(0, 6.3)
            back.append(Mover(sp, lambda t, x=x, y=y, ph=ph: (x, y + 10 * math.sin(t + ph),
                                                              int((0.5 + 0.5 * math.sin(t * 2.5 + ph)) * 3.99))))
    else:
        return build_setting("meadow", seed, puddle)
    # soft vignette baked in
    arr = np.asarray(L.im.convert("RGB")).astype(np.float32)
    yy, xx = np.ogrid[0:CH, 0:CW]
    v = 1 - 0.16 * (((xx - CW / 2) / (CW * 0.75)) ** 2 + ((yy - CH * 0.55) / (CH * 0.7)) ** 2)
    arr *= np.clip(v, 0.75, 1)[..., None]
    for i, m in enumerate(back + front):
        m.key = i
    return Setting(name, Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)), back, front, feet, light)


# --------------------------------------------------------------------------------------------------- idea parsing
_KIND_WORDS = {
    "duck": ["duck", "ducks", "duckling", "ducklings", "ducky", "duckie"],
    "hippo": ["hippo", "hippos", "hippopotamus", "hippopotamuses"],
    "bear": ["bear", "bears", "teddy", "teddies", "cub", "cubs"],
    "bunny": ["bunny", "bunnies", "rabbit", "rabbits", "bunnie"],
    "cat": ["cat", "cats", "kitten", "kittens", "kitty", "kitties"],
    "dog": ["dog", "dogs", "puppy", "puppies", "doggy", "doggie", "pup", "pups"],
    "elephant": ["elephant", "elephants", "ellie"],
    "frog": ["frog", "frogs", "froggy", "froggie", "toad", "toads"],
    "pig": ["pig", "pigs", "piggy", "piggies", "piglet", "piglets"],
    "owl": ["owl", "owls", "owlet", "owlets"],
    "child": ["toddler", "toddlers", "child", "children", "kid", "kids", "baby", "babies", "boy", "girl", "boys",
              "girls", "tot", "tots", "little one"],
}
_WORD_KIND = {w: k for k, ws in _KIND_WORDS.items() for w in ws}
_SETTING_WORDS = {
    "meadow": ["meadow", "field", "fields", "grass", "grassy", "hill", "hills", "countryside", "puddle", "puddles",
               "pond", "rain", "rainy"],
    "jungle": ["jungle", "rainforest", "tropical", "forest", "woods", "vines", "treehouse"],
    "beach": ["beach", "sand", "sandy", "seaside", "shore", "sandcastle", "seashore", "seashells", "shells"],
    "farm": ["farm", "barn", "farmyard", "tractor", "hay", "haystack"],
    "park": ["park", "playground", "swing", "swings", "slide", "seesaw", "picnic"],
    "ocean": ["ocean", "underwater", "undersea", "sea", "reef", "coral", "fishes", "submarine", "seabed"],
    "night": ["night", "stars", "star", "moon", "bedtime", "starry", "nighttime", "twinkle", "twinkly", "sky",
              "moonlight"],
    "snow": ["snow", "snowy", "winter", "snowman", "ice", "icy", "snowflakes", "snowflake", "frosty", "sledge",
             "sled"],
    "garden": ["garden", "flowers", "flower", "bees", "bee", "butterflies", "butterfly", "vegetables", "tulips",
               "sunflowers"],
    "waterfall": ["waterfall", "waterfalls", "river", "falls", "stream", "cascade", "rainbow"],
    "bedroom": ["bedroom", "bed", "room", "nursery", "toys", "toy", "home", "house", "blocks", "playroom"],
}
_WORD_SETTING = {}
for _k, _ws in _SETTING_WORDS.items():
    for _w in _ws:
        _WORD_SETTING.setdefault(_w, _k)
_ACTION_WORDS = {
    "dance": ["dance", "dances", "dancing", "danced", "wiggle", "wiggles", "wiggling", "boogie", "shake", "groove",
              "sway", "swaying", "party"],
    "jump": ["jump", "jumps", "jumping", "jumped", "hop", "hops", "hopping", "bounce", "bounces", "bouncing",
             "leap", "leaps", "leaping", "splash", "splashes", "splashing", "skip", "skipping"],
    "clap": ["clap", "claps", "clapping", "clapped", "applaud", "cheer", "cheering", "hooray", "yay"],
    "wave": ["wave", "waves", "waving", "hello", "hi", "goodbye", "bye", "greet", "greets", "friends", "meet",
             "meets"],
    "sing": ["sing", "sings", "singing", "song", "songs", "music", "hum", "humming", "la"],
    "giggle": ["giggle", "giggles", "giggling", "laugh", "laughs", "laughing", "tickle", "tickles", "funny",
               "silly", "smile", "smiles", "happy"],
    "spin": ["spin", "spins", "spinning", "twirl", "twirls", "twirling", "roll", "rolls", "rolling", "whirl"],
    "sleep": ["sleep", "sleeps", "sleeping", "sleepy", "nap", "naps", "snooze", "dream", "dreams", "dreaming",
              "yawn", "lullaby", "goodnight"],
}
_WORD_ACTION = {w: k for k, ws in _ACTION_WORDS.items() for w in ws}
_NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
            "ten": 10, "a": 1, "an": 1, "couple": 2, "pair": 2, "few": 3, "some": 3, "many": 5, "lots": 5}
_DEFAULT_PAIRS = [("hippo", "duck"), ("bear", "bunny"), ("elephant", "frog"), ("pig", "dog"), ("cat", "owl"),
                  ("duck", "bear"), ("bunny", "frog")]
MAX_ACTORS = 5


@dataclass
class CharSpec:
    kind: str
    tint: str | None = None
    count: int = 1
    word: str = ""

    @property
    def name(self) -> str:
        return DISPLAY[self.kind]


@dataclass
class Scene:
    characters: list
    setting: str
    actions: list
    puddle: bool = False
    defaulted: bool = False

    @property
    def kinds(self) -> list:
        return [c.kind for c in self.characters]


def _seed(text: str) -> int:
    return int(hashlib.md5(text.lower().encode()).hexdigest()[:8], 16)


def parse_idea(idea: str) -> Scene:
    """Pick characters (with colour tints and counts), a setting and action words from a plain-English idea."""
    words = re.findall(r"[a-z]+|\d+", idea.lower())
    chars: list[CharSpec] = []
    for i, w in enumerate(words):
        kind = _WORD_KIND.get(w)
        if not kind:
            continue
        if kind == "child" and w in ("baby", "babies") and i + 1 < len(words) and words[i + 1] in _WORD_KIND:
            continue  # "baby duck" is a duckling, not a toddler
        tint, count = None, 1
        for j in range(i - 1, max(-1, i - 4), -1):
            pw = words[j]
            if pw in _WORD_KIND:
                break
            if tint is None and pw in COLORS:
                tint = "grey" if pw == "gray" else pw
            if pw.isdigit():
                count = int(pw)
                break
            if pw in _NUMBERS:
                count = _NUMBERS[pw]
                break
        if count == 1 and (w.endswith("s") and w not in ("hippopotamus",)) and w in (
                "ducks", "ducklings", "hippos", "bears", "bunnies", "rabbits", "cats", "kittens", "dogs", "puppies",
                "elephants", "frogs", "pigs", "piggies", "piglets", "owls", "children", "kids", "toddlers", "babies",
                "boys", "girls", "cubs", "pups", "teddies", "toads", "owlets", "kitties", "tots"):
            count = 2
        existing = next((c for c in chars if c.kind == kind and c.tint == tint), None)
        if existing:
            existing.count = max(existing.count, count)
            continue
        chars.append(CharSpec(kind, tint, max(1, min(count, MAX_ACTORS)), w))
    defaulted = False
    if not chars:
        a, b = _DEFAULT_PAIRS[_seed(idea) % len(_DEFAULT_PAIRS)]
        chars = [CharSpec(a), CharSpec(b)]
        defaulted = True
    # keep the total on screen small enough to stay readable
    total = sum(c.count for c in chars)
    while total > MAX_ACTORS:
        big = max(chars, key=lambda c: c.count)
        if big.count > 1:
            big.count -= 1
        else:
            chars.pop()
        total = sum(c.count for c in chars)
    # Score every place word (the place's own name counts triple, e.g. "jungle" beats the activity word "swing");
    # ties go to the place mentioned first.
    score, first = {}, {}
    for i, w in enumerate(words):
        k = _WORD_SETTING.get(w)
        if k:
            score[k] = score.get(k, 0) + (3 if w == k else 1)
            first.setdefault(k, i)
    setting = max(score, key=lambda k: (score[k], -first[k])) if score else "meadow"
    if "sea" in words and "beach" not in words and any(w in words for w in ("by", "beside", "seaside")):
        setting = "beach"
    actions = []
    for w in words:
        a = _WORD_ACTION.get(w)
        if a and a not in actions:
            actions.append(a)
    puddle = setting in ("meadow", "farm", "park", "garden") and any(
        w in words for w in ("puddle", "puddles", "pond", "splash", "splashes", "splashing", "splashy"))
    return Scene(chars, setting, actions, puddle, defaulted)


# --------------------------------------------------------------------------------------------- actors and camera
@dataclass
class Actor:
    rig: Rig
    x: float
    feet: float
    scale: float                       # canvas units per design unit
    idx: int
    blinks: list = field(default_factory=list)
    shadow: Image.Image | None = None

    @property
    def head_y(self) -> float:
        return self.feet - (AY - self.rig.head[1]) * self.scale

    @property
    def top(self) -> float:
        return self.feet - (AY - 240) * self.scale


def _layout(scene: Scene, setting: Setting, seed: int) -> list:
    specs = []
    for c in scene.characters:
        specs += [c] * c.count
    n = len(specs)
    shrink = {1: 1.12, 2: 1.0, 3: 0.86, 4: 0.72, 5: 0.62}[n]
    span = {1: 0, 2: 340, 3: 600, 4: 700, 5: 760}[n]
    xs = [CW / 2] if n == 1 else [CW / 2 - span / 2 + span * i / (n - 1) for i in range(n)]
    actors = []
    rigs: dict = {}
    for i, (sp, x) in enumerate(zip(specs, xs)):
        key = (sp.kind, sp.tint)
        if key not in rigs:
            others = [COLORS[o.tint] if o.tint else BASE_COLOR[o.kind] for o in specs if o.kind != sp.kind]
            rigs[key] = build_character(sp.kind, sp.tint, seed + len(rigs), setting.light, others)
        rig = rigs[key]
        feet = setting.feet - (45 if (n >= 4 and i % 2 == 1) else 0)
        scale = CHAR_SCALE * rig.size * shrink * (0.94 if (n >= 4 and i % 2 == 1) else 1.0)
        rng = random.Random(seed * 31 + i)
        blinks, t = [], rng.uniform(0.6, 2.0)
        while t < 400:
            blinks.append(t)
            t += rng.uniform(2.0, 4.2)
        sw = int(300 * scale / CHAR_SCALE * rig.size)
        actors.append(Actor(rig, x, feet, scale, i, blinks, _soft_ellipse(sw, int(sw * 0.2), 0.32)))
    return actors


@dataclass
class Cut:
    t0: float
    t1: float
    shot: str
    focus: int | None
    action: str
    width: float
    cam0: tuple
    cam1: tuple


class _Beats:
    def __init__(self, beats, seconds):
        b = sorted(float(x) for x in (beats or []) if x >= 0)
        if len(b) < 2:
            b = [i * 0.5 for i in range(int(seconds / 0.5) + 3)]
        step = b[-1] - b[-2]
        while b[-1] < seconds + 2:
            b.append(b[-1] + step)
        if b[0] > 0:
            first = b[1] - b[0]
            while b[0] > 0:
                b.insert(0, b[0] - first)
        self.b = b

    def pos(self, t):
        b = self.b
        i = max(0, min(len(b) - 2, bisect.bisect_right(b, t) - 1))
        return i + (t - b[i]) / (b[i + 1] - b[i])

    def time(self, p):
        b = self.b
        i = max(0, min(len(b) - 2, int(math.floor(p))))
        return b[i] + (p - i) * (b[i + 1] - b[i])


CLOSE_OK = ("wave", "giggle", "sing", "clap", "dance", "sleep")
DEFAULT_ACTIONS = ["wave", "dance", "giggle", "jump", "clap", "spin", "sing"]


def plan_cuts(seconds, beats: _Beats, actors, actions=None, rng=None) -> list:
    rng = rng or random.Random(0)
    n = 3 if seconds <= 6.5 else 4 if seconds <= 14 else 5
    shots = {3: ["wide", "medium", "close"], 4: ["wide", "medium", "close", "close"],
             5: ["wide", "medium", "close", "close", "wide"]}[n]
    cuts_t = [0.0]
    for i in range(1, n):
        target = seconds * i / n
        p = beats.pos(target)
        t = beats.time(round(p))
        if t - cuts_t[-1] < 0.8 or seconds - t < 0.8:
            t = target
        cuts_t.append(t)
    cuts_t.append(seconds)
    idea_acts = list(actions or [])
    pool = idea_acts + [a for a in DEFAULT_ACTIONS if a not in idea_acts]
    chosen, used = [], []
    for i, shot in enumerate(shots):
        if idea_acts and i % 2 == 0:
            cand = [idea_acts[(i // 2) % len(idea_acts)]] + pool
        else:
            cand = [a for a in pool if a not in used] + pool
        if shot == "close":
            cand = [a for a in cand if a in CLOSE_OK and a not in used[-1:]] + [a for a in cand if a in CLOSE_OK]
        act = cand[0]
        if "sleep" in idea_acts and act in ("jump", "spin"):
            act = "sleep"
        chosen.append(act)
        used.append(act)
    xs = [a.x for a in actors]
    gx = (min(xs) + max(xs)) / 2
    feet = max(a.feet for a in actors)
    group_w = max(xs) - min(xs) + 2 * 190 * actors[0].scale / CHAR_SCALE
    focus_order = list(range(len(actors)))
    if len(actors) > 2:
        mid = len(actors) // 2
        focus_order = [mid] + [i for i in range(len(actors)) if i != mid]
    cuts, closes = [], 0
    for i, shot in enumerate(shots):
        t0, t1 = cuts_t[i], cuts_t[i + 1]
        focus = None
        if shot == "wide":
            w = 1040
            c0, c1 = (CW / 2 - 14, CH / 2 + 18), (CW / 2 + 14, CH / 2 - 18)
            if i > 0:
                c0, c1 = c1, c0
        elif shot == "medium":
            w = float(min(1000, max(760, group_w + 120))) if len(actors) < 4 else 800.0
            hgt = w * 16 / 9
            cy = feet - 0.30 * hgt
            c0, c1 = (gx - 18, cy + 10), (gx + 18, cy - 10)
        else:
            focus = focus_order[closes % len(focus_order)]
            closes += 1
            a = actors[focus]
            w = 430 * a.scale / CHAR_SCALE * a.rig.size
            w = max(380.0, min(560.0, w))
            hgt = w * 16 / 9
            cy = a.head_y + 0.12 * hgt
            c0, c1 = (a.x - 8, cy + 14), (a.x + 8, cy - 4)
        cuts.append(Cut(t0, t1, shot, focus, chosen[i], w, c0, c1))
    return cuts


# ------------------------------------------------------------------------------------------------------ animation
@dataclass
class Pose:
    dx: float = 0.0
    dy: float = 0.0
    sx: float = 1.0
    sy: float = 1.0
    lean: float = 0.0
    arm_l: float = 8.0
    arm_r: float = 8.0
    eyes: str = "open"
    mouth: str = "smile"
    flip: bool = False


def _pose(action, t, beats: _Beats, actor: Actor, cut: Cut, singing: bool) -> Pose:
    p = Pose()
    bp = beats.pos(t)
    f = bp % 1.0
    i = actor.idx
    side = 1 if i % 2 == 0 else -1
    k = actor.scale / CHAR_SCALE
    hop = math.sin(math.pi * f)
    contact = math.exp(-((min(f, 1 - f) / 0.1) ** 2))
    p.dy = 14 * hop * k
    p.sy = 1 - 0.07 * contact + 0.03 * hop
    p.sx = 1 + 0.06 * contact - 0.02 * hop
    sw = math.sin(math.pi * bp)
    p.arm_l = p.arm_r = 10 + 6 * math.sin(2 * math.pi * t * 0.8 + i)
    lt = t - cut.t0
    if action == "dance":
        p.dy = 24 * hop * k
        p.lean = 8 * sw * side
        p.dx = 16 * sw * side * k
        p.arm_l = 118 + 42 * sw * side
        p.arm_r = 118 - 42 * sw * side
        p.mouth = "open" if (int(bp) % 2 == 0 and f < 0.6) else "smile"
    elif action == "jump":
        u = ((bp + (0.0 if i % 2 == 0 else 0.25)) % 2.0) / 2.0
        if u < 0.18:
            c = math.sin(math.pi * u / 0.18)
            p.sy, p.sx, p.dy = 1 - 0.15 * c, 1 + 0.12 * c, 0
            p.arm_l = p.arm_r = 20 - 25 * c
        elif u < 0.82:
            v = (u - 0.18) / 0.64
            p.dy = 150 * math.sin(math.pi * v) * k
            st = 1 - abs(2 * v - 1)
            p.sy = 1.08 - 0.08 * st if v < 0.5 else 1.0 + 0.06 * (v - 0.5)
            p.sx = 2 - p.sy
            p.arm_l = p.arm_r = 150 - 20 * math.sin(math.pi * v)
            p.mouth = "open"
            p.eyes = "happy" if 0.3 < v < 0.7 else "open"
        else:
            c = math.sin(math.pi * (u - 0.82) / 0.18)
            p.sy, p.sx, p.dy = 1 - 0.16 * c, 1 + 0.13 * c, 0
            p.arm_l = p.arm_r = 60 - 40 * c
            p.mouth = "open"
    elif action == "clap":
        p.arm_l = p.arm_r = -54 + 62 * abs(math.sin(math.pi * f))
        p.mouth = "open" if f < 0.35 else "smile"
        p.eyes = "happy" if int(bp) % 4 == 3 else "open"
    elif action == "wave":
        wave = 140 + 24 * math.sin(2 * math.pi * 2.0 * lt)
        if (actor.x < CW / 2) == (i % 2 == 0) or len(cut.__dict__) < 0:
            p.arm_l = wave
        else:
            p.arm_r = wave
        p.lean = 3 * math.sin(2 * math.pi * 1.0 * lt)
        p.mouth = "open" if lt < 0.6 or (int(bp) % 4 == 0 and f < 0.5) else "smile"
    elif action == "giggle":
        p.eyes = "happy"
        p.mouth = "open"
        jig = abs(math.sin(2 * math.pi * 5.5 * lt))
        p.dy = 8 * jig * k
        p.sy = 1 - 0.035 * (1 - jig)
        p.sx = 1 + 0.03 * (1 - jig)
        p.lean = 4 * math.sin(2 * math.pi * 1.6 * lt + i)
        p.arm_l = p.arm_r = -32 + 6 * math.sin(2 * math.pi * 5.5 * lt)
    elif action == "spin":
        u = (bp % 4.0) / 4.0
        if u < 0.5:
            ang = 2 * math.pi * (u / 0.5)
            c = math.cos(ang)
            p.sx *= max(0.12, abs(c))
            p.flip = c < 0
            p.dy = 40 * math.sin(math.pi * u / 0.5) * k
            p.arm_l = p.arm_r = 85
            p.eyes = "happy"
            p.mouth = "open"
        else:
            p.arm_l = p.arm_r = 60 + 30 * math.sin(math.pi * bp)
    elif action == "sing":
        p.mouth = "open" if (singing or f < 0.55) else "smile"
        p.lean = 6 * sw * side
        p.arm_l = 45 + 12 * sw
        p.arm_r = 45 - 12 * sw
    elif action == "sleep":
        br = math.sin(2 * math.pi * lt / 2.6 + i)
        p.dy = 0
        p.sy = 1 + 0.025 * br
        p.sx = 1 - 0.015 * br
        p.lean = 5 * math.sin(2 * math.pi * lt / 5.0 + i)
        p.eyes = "blink"
        p.mouth = "smile"
        p.arm_l = p.arm_r = -30
    if singing and action in ("dance", "clap", "sing", "wave"):
        p.mouth = "open"
    if p.eyes == "open" and any(0 <= t - b < 0.13 for b in actor.blinks[:200]):
        p.eyes = "blink"
    return p


def cut_events(cut: Cut, beats: _Beats, n_actors: int) -> list:
    """Sound-effect cues timed with the animation: [{t, kind}] (boing, pop, clap, giggle, chirp, whee)."""
    ev = []
    if cut.t0 > 0:
        ev.append({"t": cut.t0, "kind": "pop"})
    p0, p1 = beats.pos(cut.t0), beats.pos(cut.t1 - 0.05)
    a = cut.action
    if a == "jump":
        for k in range(int(math.floor(p0 / 2)) - 1, int(p1 / 2) + 2):
            for off in ((0.0, 0.25) if n_actors > 1 else (0.0,)):
                take = beats.time(2 * k + 0.36 - off * 2)
                land = beats.time(2 * k + 1.64 - off * 2)
                if cut.t0 <= take < cut.t1:
                    ev.append({"t": take, "kind": "boing"})
                if cut.t0 <= land < cut.t1 and off == 0.0:
                    ev.append({"t": land, "kind": "thud"})
    elif a == "clap":
        for k in range(int(math.ceil(p0)), int(p1) + 1):
            tt = beats.time(k)
            if cut.t0 <= tt < cut.t1:
                ev.append({"t": tt, "kind": "clap"})
    elif a == "giggle":
        tt = cut.t0 + 0.1
        while tt < cut.t1 - 0.4:
            ev.append({"t": tt, "kind": "giggle"})
            tt += 2.2
    elif a == "wave":
        ev.append({"t": cut.t0 + 0.15, "kind": "chirp"})
    elif a == "spin":
        for k in range(int(math.floor(p0 / 4)), int(p1 / 4) + 1):
            tt = beats.time(4 * k)
            if cut.t0 <= tt < cut.t1:
                ev.append({"t": tt, "kind": "whee"})
    elif a == "dance":
        for k in range(int(math.ceil(p0 / 4)), int(p1 / 4) + 1):
            tt = beats.time(4 * k)
            if cut.t0 <= tt < cut.t1:
                ev.append({"t": tt, "kind": "chirp"})
    return ev


# ---------------------------------------------------------------------------------------------------- rendering
def _scaled(img: Image.Image, s: float) -> Image.Image:
    w, h = max(1, int(round(img.width * s))), max(1, int(round(img.height * s)))
    return img.resize((w, h), LANCZOS if s < 1 else BICUBIC)


def _draw_actor(frame, actor: Actor, pose: Pose, s: float, ox: float, oy: float, gaze: int):
    spr = pose_sprite(actor.rig, pose.arm_l, pose.arm_r, pose.eyes, pose.mouth, gaze)
    if pose.flip:
        spr = ImageOps.mirror(spr)
    bb = spr.getbbox() or (0, 0, 2, 2)
    spr = spr.crop(bb)
    k = s * actor.scale / U
    w = max(2, int(round(spr.width * k * pose.sx)))
    h = max(2, int(round(spr.height * k * pose.sy)))
    im = spr.resize((w, h), BILINEAR, reducing_gap=2.0 if k < 0.6 else None)
    ax, ay = (AX * U - bb[0]) * k * pose.sx, (AY * U - bb[1]) * k * pose.sy  # feet anchor in the scaled sprite
    if abs(pose.lean) > 0.4:
        cx, cy = w / 2, h / 2
        im = im.rotate(pose.lean, resample=BILINEAR, expand=True)
        r = math.radians(pose.lean)
        vx, vy = ax - cx, ay - cy
        ax = im.width / 2 + vx * math.cos(r) + vy * math.sin(r)
        ay = im.height / 2 - vx * math.sin(r) + vy * math.cos(r)
    px = (actor.x + pose.dx) * s - ox - ax
    py = (actor.feet - pose.dy) * s - oy - ay
    frame.paste(im, (int(round(px)), int(round(py))), im)


def render_scene(idea: str, seconds: float, out: str | Path, beats=None, fps: int = FPS, progress=None,
                 actions=None, sing_times=None, scene: Scene | None = None, seed: int | None = None) -> dict:
    """Render a silent 720x1280 cartoon of the idea. beats: beat times in seconds (or None for 120 bpm).
    Returns {"video", "characters", "setting", "scene", "events", "cuts"}."""
    out = Path(out)
    scene = scene or parse_idea(idea)
    seed = _seed(idea) if seed is None else seed
    rng = random.Random(seed)
    setting = build_setting(scene.setting, seed, scene.puddle)
    actors = _layout(scene, setting, seed)
    bt = _Beats(beats, seconds)
    cuts = plan_cuts(seconds, bt, actors, actions if actions is not None else scene.actions, rng)
    events = []
    for c in cuts:
        events += cut_events(c, bt, len(actors))
    sing = sorted(sing_times or [])
    n_frames = max(1, int(round(seconds * fps)))
    xs = [a.x for a in actors]
    gx = sum(xs) / len(xs)
    done = 0
    with ffmpeg.FrameWriter(out, W, H, fps) as fw:
        for cut in cuts:
            f0, f1 = int(round(cut.t0 * fps)), int(round(cut.t1 * fps))
            if f1 <= f0:
                continue
            s = W / cut.width
            bg = np.asarray(setting.bg.resize((int(round(CW * s)), int(round(CH * s))), BILINEAR))
            cache: dict = {}
            shadow_cache: dict = {}
            for fi in range(f0, min(f1, n_frames)):
                t = fi / fps
                u = (t - cut.t0) / max(1e-6, cut.t1 - cut.t0)
                e = u * u * (3 - 2 * u)
                cx = cut.cam0[0] + (cut.cam1[0] - cut.cam0[0]) * e
                cy = cut.cam0[1] + (cut.cam1[1] - cut.cam0[1]) * e
                ox = int(round(min(max(cx * s - W / 2, 0), bg.shape[1] - W)))
                oy = int(round(min(max(cy * s - H / 2, 0), bg.shape[0] - H)))
                frame = Image.fromarray(np.ascontiguousarray(bg[oy:oy + H, ox:ox + W]))
                for group in (setting.back, None, setting.front):
                    if group is None:
                        singing = any(a <= t < b for a, b in sing)
                        poses = [(a, _pose(cut.action, t, bt, a, cut, singing)) for a in actors]
                        for a, p in poses:
                            lift = max(0.35, 1 - p.dy / (420 * a.scale))
                            key = (a.idx, round(lift, 2))
                            sh = shadow_cache.get(key)
                            if sh is None:
                                sh = shadow_cache[key] = _scaled(a.shadow, s * lift)
                            frame.paste(sh, (int((a.x + p.dx) * s - ox - sh.width / 2),
                                             int(a.feet * s - oy - sh.height / 2)), sh)
                        for a, p in sorted(poses, key=lambda ap: ap[0].feet):
                            if cut.shot == "close" and cut.focus == a.idx:
                                gaze = 0
                            else:
                                gaze = 0 if len(actors) == 1 or abs(a.x - gx) < 1 else (1 if gx > a.x else -1)
                            _draw_actor(frame, a, p, s, ox, oy, gaze)
                        continue
                    for m in group:
                        r = m.fn(t)
                        if r is None:
                            continue
                        x, y, idx = r
                        ck = (m.key, idx)
                        spr = cache.get(ck)
                        if spr is None:
                            spr = cache[ck] = _scaled(m.frames[idx], s)
                        px, py = int(x * s - ox - spr.width / 2), int(y * s - oy - spr.height / 2)
                        if px < W and py < H and px + spr.width > 0 and py + spr.height > 0:
                            frame.paste(spr, (px, py), spr)
                fw.write(frame)
                done += 1
                if progress and done % 12 == 0:
                    progress(done / n_frames)
        while done < n_frames:  # safety: never short
            fw.write(frame)
            done += 1
    return {"video": out, "characters": [{"kind": c.kind, "tint": c.tint, "count": c.count, "name": c.name}
                                         for c in scene.characters],
            "setting": scene.setting, "scene": scene, "events": sorted(events, key=lambda e: e["t"]),
            "cuts": [{"t0": c.t0, "t1": c.t1, "shot": c.shot, "action": c.action, "focus": c.focus} for c in cuts]}
