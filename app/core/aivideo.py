"""Optional AI text-to-video through fal.ai (Kling, Seedance, etc.). Returns None when unavailable or failed,
so callers fall back to local rendering."""
import time
from pathlib import Path

import httpx

from .. import config


def available() -> bool:
    return bool(config.FAL_KEY)


def generate(prompt: str, out: Path, seconds: int = 5, aspect: str = "9:16", timeout: int = 900) -> Path | None:
    if not available():
        return None
    headers = {"Authorization": f"Key {config.FAL_KEY}"}
    try:
        r = httpx.post(f"https://queue.fal.run/{config.FAL_VIDEO_MODEL}", headers=headers,
                       json={"prompt": prompt, "duration": str(5 if seconds <= 5 else 10), "aspect_ratio": aspect},
                       timeout=60)
        r.raise_for_status()
        job = r.json()
        status_url, result_url = job["status_url"], job["response_url"]
        deadline = time.time() + timeout
        while time.time() < deadline:
            s = httpx.get(status_url, headers=headers, timeout=30).json()
            if s.get("status") == "COMPLETED":
                break
            if s.get("status") in ("FAILED", "ERROR"):
                return None
            time.sleep(5)
        else:
            return None
        res = httpx.get(result_url, headers=headers, timeout=60).json()
        url = (res.get("video") or {}).get("url")
        if not url:
            return None
        out.write_bytes(httpx.get(url, timeout=300, follow_redirects=True).content)
        return out
    except Exception:
        return None
