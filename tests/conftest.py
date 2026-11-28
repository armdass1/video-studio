import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DATA_DIR", str(ROOT / "data-test"))
# Tests always exercise free local mode, whatever keys are in .env.
for k in ("ANTHROPIC_API_KEY", "FAL_KEY", "ELEVENLABS_API_KEY"):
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
