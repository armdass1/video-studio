"""AI video through OpenRouter (one key for Seedance, Veo, Wan, Kling...), with price estimates and quality levels.

Features use:
    ai.quality_param(kind)                 -> a PARAMS entry ("quality" select: free / draft / good / best)
    ai.plan(kind, quality, seconds)        -> Plan(model, resolution, clips=[secs...], est_usd, label)
    ai.generate(plan, prompt, out, job, clip_seconds=None, audio=True, aspect="9:16") -> (Path, cost_usd)
    ai.estimate_text(plan)                 -> "about $0.97 · Seedance 2.0 Fast · 720p · 8 s"
"kind" is one of: "kids", "footage", "ambient".
Errors are raised as AIError (a ValueError), so the job shows the plain-English message.
"""
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from .. import config

API = "https://openrouter.ai/api/v1"


class AIError(ValueError):
    pass


# Prices from https://openrouter.ai/api/v1/videos/models (checked 2026-11-28). Seedance is billed in "video tokens"
# (width x height x fps x seconds / 1024); the others per second. Estimates only: the real cost of each video is read
# back from OpenRouter after it is made.
MODELS = {
    "bytedance/seedance-2.5": {"name": "Seedance 2.5", "durations": list(range(4, 31)),
                               "resolutions": ["480p", "720p"], "token_usd": 0.0000107},
    "bytedance/seedance-2.0": {"name": "Seedance 2.0", "durations": list(range(4, 16)),
                               "resolutions": ["480p", "720p", "1080p"], "token_usd": 0.000007},
    "bytedance/seedance-2.0-fast": {"name": "Seedance 2.0 Fast", "durations": list(range(4, 16)),
                                    "resolutions": ["480p", "720p"], "token_usd": 0.0000056},
    "bytedance/seedance-2.0-mini": {"name": "Seedance 2.0 Mini", "durations": list(range(4, 16)),
                                    "resolutions": ["480p", "720p"], "token_usd": 0.0000035},
    "google/veo-3.1-lite": {"name": "Veo 3.1 Lite", "durations": [4, 6, 8], "resolutions": ["720p", "1080p"],
                            "sec_usd": {"720p": 0.05, "1080p": 0.08}, "sec_usd_silent": {"720p": 0.03, "1080p": 0.05}},
    "alibaba/wan-3.0": {"name": "Wan 3.0", "durations": list(range(2, 31)), "resolutions": ["480p", "720p", "1080p"],
                        "sec_usd": {"480p": 0.05, "720p": 0.1, "1080p": 0.2}},
}
_DIMS = {"480p": (480, 854), "720p": (720, 1280), "1080p": (1080, 1920)}

# Which model each quality level uses, per kind of video. Change these to taste.
PROFILES = {
    "kids": {"draft": ("bytedance/seedance-2.0-mini", "480p"), "good": ("bytedance/seedance-2.0-fast", "720p"),
             "best": ("bytedance/seedance-2.5", "720p")},
    "footage": {"draft": ("alibaba/wan-3.0", "480p"), "good": ("bytedance/seedance-2.0-fast", "720p"),
                "best": ("bytedance/seedance-2.5", "720p")},
    "ambient": {"draft": ("bytedance/seedance-2.0-mini", "480p"), "good": ("google/veo-3.1-lite", "720p"),
                "best": ("bytedance/seedance-2.0", "720p")},
}
QUALITY_LABELS = {"free": "Free (drawn by the app, no AI)", "draft": "AI · Draft (cheapest)",
                  "good": "AI · Good", "best": "AI · Best (Kixy-level, costs most)"}


def available() -> bool:
    return bool(config.OPENROUTER_API_KEY)


def quality_param(kind: str) -> dict:
    return {"name": "quality", "type": "select", "label": "Quality",
            "options": [{"value": q, "label": QUALITY_LABELS[q]} for q in ("free", "draft", "good", "best")],
            "default": "good" if available() else "free",
            "help": "AI levels use your OpenRouter credits; the estimated price is shown below before you make it."}


@dataclass
class Plan:
    model: str
    resolution: str
    clips: list = field(default_factory=list)  # seconds of each clip to generate
    est_usd: float = 0.0
    audio: bool = True

    @property
    def name(self) -> str:
        return MODELS[self.model]["name"]

    @property
    def label(self) -> str:
        return f"{self.name} · {self.resolution}"


def clip_cost(model: str, resolution: str, seconds: float, audio: bool = True) -> float:
    m = MODELS[model]
    if "token_usd" in m:
        w, h = _DIMS[resolution]
        return w * h * 24 * seconds / 1024 * m["token_usd"]
    table = m["sec_usd"] if audio or "sec_usd_silent" not in m else m["sec_usd_silent"]
    return table.get(resolution, max(table.values())) * seconds


def split(model: str, seconds: float) -> list:
    """Clip lengths (each one the model accepts) that together cover `seconds`, using as few clips as possible."""
    allowed = sorted(MODELS[model]["durations"])
    lo, hi = allowed[0], allowed[-1]
    n = max(1, math.ceil(seconds / hi))
    each = seconds / n
    best = min((d for d in allowed if d >= each), default=hi)
    return [max(lo, best)] * n


def plan(kind: str, quality: str, seconds: float, audio: bool = True) -> Plan | None:
    """None for the free quality level."""
    if quality == "free":
        return None
    if quality not in PROFILES[kind]:
        raise AIError("Unknown quality level.")
    model, res = PROFILES[kind][quality]
    clips = split(model, seconds)
    return Plan(model, res, clips, sum(clip_cost(model, res, c, audio) for c in clips), audio)


def estimate_text(p: Plan | None) -> str:
    if p is None:
        return "Free: drawn by the app, no AI cost."
    secs = sum(p.clips)
    parts = f"{len(p.clips)} clips of {p.clips[0]} s" if len(p.clips) > 1 else f"{secs} s"
    return f"About ${p.est_usd:.2f} · {p.label} · {parts}"


def require(p: Plan | None) -> None:
    if p is not None and not available():
        raise AIError("AI quality needs an OpenRouter key. Add OPENROUTER_API_KEY to the .env file and restart, "
                      "or choose the Free quality.")


def _headers() -> dict:
    return {"Authorization": f"Bearer {config.OPENROUTER_API_KEY}", "X-Title": "Video Studio",
            "HTTP-Referer": "http://127.0.0.1:8000"}


def _error_text(r: httpx.Response) -> str:
    try:
        e = r.json().get("error")
        msg = e.get("message") if isinstance(e, dict) else e
    except Exception:
        msg = None
    msg = msg or r.text[:300] or r.reason_phrase
    if r.status_code == 402:
        return f"Your OpenRouter account is out of credits ({msg}). Top up at openrouter.ai/credits."
    if r.status_code == 401:
        return "OpenRouter refused the API key. Check OPENROUTER_API_KEY in .env."
    return f"OpenRouter error {r.status_code}: {msg}"


def generate(p: Plan, prompt: str, out: Path, job=None, clip_seconds: int | None = None, aspect: str = "9:16",
             progress_span: tuple = (0.1, 0.8), timeout: int = 1800) -> tuple[Path, float]:
    """Make one clip with the plan's model. Returns (mp4 path, cost in USD). Raises AIError."""
    require(p)
    secs = clip_seconds or p.clips[0]
    allowed = MODELS[p.model]["durations"]
    secs = min(allowed, key=lambda d: (abs(d - secs), -d))
    body = {"model": p.model, "prompt": prompt[:4000], "duration": int(secs), "resolution": p.resolution,
            "aspect_ratio": aspect, "generate_audio": p.audio}
    lo, hi = progress_span
    with httpx.Client(timeout=60, follow_redirects=True) as c:
        r = c.post(f"{API}/videos", headers=_headers(), json=body)
        if r.status_code >= 400:
            raise AIError(_error_text(r))
        sub = r.json()
        job_id = sub.get("id")
        poll = sub.get("polling_url") or f"{API}/videos/{job_id}"
        start, wait = time.time(), 4
        while True:
            if time.time() - start > timeout:
                raise AIError(f"{p.name} took longer than {timeout // 60} minutes. Please try again.")
            time.sleep(wait)
            wait = min(wait + 2, 10)
            s = c.get(poll, headers=_headers())
            if s.status_code >= 400:
                raise AIError(_error_text(s))
            st = s.json()
            status = st.get("status")
            if job:
                frac = min(0.95, (time.time() - start) / 180)
                job.progress(lo + (hi - lo) * frac, f"{p.name} is making the video ({status})…")
            if status == "completed":
                break
            if status in ("failed", "cancelled", "expired"):
                err = st.get("error")
                err = err.get("message") if isinstance(err, dict) else err
                raise AIError(f"{p.name} could not make this video: {err or status}. "
                              "Try rewording the idea or another quality level.")
        d = c.get(f"{API}/videos/{job_id}/content", params={"index": 0}, headers=_headers(), timeout=600)
        if d.status_code >= 400 and st.get("unsigned_urls"):
            d = c.get(st["unsigned_urls"][0], headers=_headers(), timeout=600)
        if d.status_code >= 400 or len(d.content) < 1000:
            raise AIError(f"The finished video could not be downloaded ({d.status_code}).")
        out.write_bytes(d.content)
    cost = (st.get("usage") or {}).get("cost")
    try:
        cost = float(cost)
    except (TypeError, ValueError):
        cost = clip_cost(p.model, p.resolution, secs, p.audio)
    if job is not None and hasattr(job, "keep"):  # paid for: offer it for download even if a later step fails
        job.keep(out, f"Raw AI clip · {p.name} · ${cost:.2f}")
    return out, cost
