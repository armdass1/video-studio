import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app import config
from app.core import ffmpeg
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


def test_ai_makes_one_clip_and_loops_it(job, fake_ai):
    outs = ambient.run(job, _params(quality="good", scene="rain-window", length=60))
    assert_video(outs[0]["path"], 59, 60.5, size=(720, 1280), audio=True)
    assert len(fake_ai) == 1
    prompt = fake_ai[0]["prompt"].lower()
    assert "rain" in prompt and "no people" in prompt
    assert (job.dir / "prompt.txt").read_text(encoding="utf-8") == fake_ai[0]["prompt"]
    assert fake_ai[0]["aspect"] == "9:16"
    assert "AI cost $" in outs[0]["label"]
    assert Path(outs[1]["path"]).exists()


def test_ai_horizontal_asks_for_widescreen(job, fake_ai):
    outs = ambient.run(job, _params(quality="good", scene="ocean", orientation="horizontal"))
    assert_video(outs[0]["path"], 29, 30.5, size=(1280, 720), audio=True)
    assert fake_ai[-1]["aspect"] == "16:9"


def test_ai_one_hour_is_fast(job, fake_ai):
    start = time.time()
    outs = ambient.run(job, _params(quality="good", scene="snow", length=3600))
    elapsed = time.time() - start
    assert_video(outs[0]["path"], 3599, 3600.5, size=(720, 1280), audio=True)
    assert elapsed < 120, f"1 hour AI video took {elapsed:.0f}s"


def test_ai_needs_an_openrouter_key(job, monkeypatch):
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "")
    with pytest.raises(ValueError, match="OpenRouter"):
        ambient.run(job, _params(quality="draft"))


def test_estimate_text():
    paid = ambient.estimate({"quality": "good", "length": 60})
    assert "$" in paid and "looped" in paid
    assert "Free" in ambient.estimate({"quality": "free", "length": 60})


def test_bad_input_is_a_friendly_error(job):
    with pytest.raises(ValueError):
        ambient.run(job, _params(scene="dragons"))
    with pytest.raises(ValueError):
        ambient.run(job, _params(length=45))
    with pytest.raises(ValueError):
        ambient.run(job, _params(sound_volume=150))
