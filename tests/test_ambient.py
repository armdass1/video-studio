import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.core import aivideo, ffmpeg
from app.features import ambient
from conftest import assert_video

PREVIEWS = Path(__file__).resolve().parent.parent / "data-test" / "ambient-previews"


def _params(**kw):
    return {"scene": "rain-window", "idea": "", "length": 30, "orientation": "vertical", "sound_volume": 80, **kw}


def _grab(video: Path, at: float, out: Path) -> np.ndarray:
    ffmpeg.thumbnail(video, out, at=at)
    return np.asarray(Image.open(out).convert("RGB"), np.float32)


@pytest.mark.parametrize("scene", list(ambient.SCENE_CLASSES))
def test_each_scene_makes_a_30_second_video(job, scene):
    outs = ambient.run(job, _params(scene=scene))
    video = Path(outs[0]["path"])
    assert_video(video, 29, 30.5, size=(720, 1280), audio=True)
    assert Path(outs[1]["path"]).exists()
    assert outs[0]["label"].startswith(ambient.SHORT[scene])
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    ffmpeg.thumbnail(video, PREVIEWS / f"{scene}.png", at=15)


def test_horizontal_is_widescreen(job):
    outs = ambient.run(job, _params(scene="ocean", orientation="horizontal"))
    assert_video(outs[0]["path"], 29, 30.5, size=(1280, 720), audio=True)


def test_ten_minutes_is_fast(job):
    start = time.time()
    outs = ambient.run(job, _params(scene="snow", length=600))
    elapsed = time.time() - start
    assert_video(outs[0]["path"], 599, 600.5, size=(720, 1280), audio=True)
    assert elapsed < 120, f"10 minute video took {elapsed:.0f}s"


def test_loop_joins_up_invisibly(job):
    """The last frame of the loop must look like the first frame, as much as two neighbouring frames do."""
    ambient.run(job, _params(scene="rain-window"))
    loop = job.dir / ambient.LOOP_FILE
    last_t = ambient.LOOP - 1.5 / ambient.FPS  # seeks to the final frame (it starts at LOOP - 1/FPS)
    first = _grab(loop, 0.0, job.dir / "first.png")
    last = _grab(loop, last_t, job.dir / "last.png")
    mid_a = _grab(loop, 6.0, job.dir / "mid_a.png")
    mid_b = _grab(loop, 6.0 + 1 / ambient.FPS, job.dir / "mid_b.png")
    seam = float(np.mean(np.abs(first - last)))
    step = float(np.mean(np.abs(mid_a - mid_b)))
    print(f"seam diff {seam:.2f}, one-frame diff {step:.2f}")
    assert seam <= 2.5 * step + 1.0


def test_ai_base_path_still_loops(job, monkeypatch, tmp_path):
    """With an AI clip (here a stand-in made locally), the clip is turned into a seamless loop and muxed."""
    clip = tmp_path / "stand_in.mp4"
    ffmpeg.run(["-f", "lavfi", "-i", "testsrc2=size=720x1280:rate=24:duration=5", "-an", "-c:v", "libx264",
                "-pix_fmt", "yuv420p", clip])
    monkeypatch.setattr(aivideo, "available", lambda: True)
    monkeypatch.setattr(aivideo, "generate", lambda prompt, out, seconds=5, aspect="9:16", timeout=900: clip)
    outs = ambient.run(job, _params(scene="ocean", length=30))
    assert_video(outs[0]["path"], 29, 30.5, size=(720, 1280), audio=True)


def test_bad_input_is_a_friendly_error(job):
    with pytest.raises(ValueError):
        ambient.run(job, _params(scene="dragons"))
    with pytest.raises(ValueError):
        ambient.run(job, _params(length=45))
    with pytest.raises(ValueError):
        ambient.run(job, _params(sound_volume=150))
