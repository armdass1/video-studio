import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DATA_DIR", str(ROOT / "data-test"))
# Tests always exercise free local mode, whatever keys are in .env.
for k in ("ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "ELEVENLABS_API_KEY"):
    os.environ[k] = ""


class FakeJob:
    def __init__(self, path: Path):
        self.id = path.name
        self.dir = path
        self.updates = []

    def progress(self, fraction, message=""):
        assert 0 <= fraction <= 1
        self.updates.append((fraction, message))


@pytest.fixture
def job(tmp_path):
    return FakeJob(tmp_path)


def assert_video(path, min_seconds=1.0, max_seconds=None, size=None, audio=True):
    """Shared check: the file is a real, playable MP4 with the expected length/size/audio."""
    from app.core import ffmpeg
    path = Path(path)
    assert path.exists() and path.stat().st_size > 10_000, f"{path} missing or tiny"
    d = ffmpeg.duration(path)
    assert d >= min_seconds, f"{path.name} is {d:.1f}s, expected >= {min_seconds}"
    if max_seconds:
        assert d <= max_seconds + 0.5, f"{path.name} is {d:.1f}s, expected <= {max_seconds}"
    if size:
        assert ffmpeg.video_size(path) == tuple(size)
    if audio:
        assert ffmpeg.has_audio(path), f"{path.name} has no audio"
    return d


@pytest.fixture
def fake_ai(monkeypatch):
    """Pretend OpenRouter is configured; ai.generate makes a local test clip (colour bars + tone) instead of paying.
    Returns the list of calls: dicts with plan, prompt, seconds, aspect."""
    from app import config
    from app.core import ai, ffmpeg

    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "test-key")
    calls = []

    def fake_generate(p, prompt, out, job=None, clip_seconds=None, aspect="9:16", progress_span=(0.1, 0.8),
                      timeout=1800):
        secs = clip_seconds or p.clips[0]
        w, h = (720, 1280) if aspect == "9:16" else (1280, 720)
        ffmpeg.run(["-f", "lavfi", "-i", f"testsrc2=s={w}x{h}:r=24:d={secs}", "-f", "lavfi", "-i",
                    f"sine=frequency=440:duration={secs}", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-shortest", out])
        calls.append({"plan": p, "prompt": prompt, "seconds": secs, "aspect": aspect})
        return Path(out), 0.11

    monkeypatch.setattr(ai, "generate", fake_generate)
    return calls
