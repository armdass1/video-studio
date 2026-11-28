import time
from pathlib import Path

import pytest

from app.core import ffmpeg
from app.features import _cartoon_art as art
from app.features import cartoon
from conftest import ROOT, assert_video

PREVIEWS = ROOT / "data-test" / "previews"


def test_parse_characters_setting_and_tint():
    s = art.parse_idea("a blue hippo in the jungle")
    assert s.kinds == ["hippo"]
    assert s.setting == "jungle"
    assert s.characters[0].tint == "blue"
    s = art.parse_idea("A curious toddler and a big friendly blue hippo dance at the beach")
    assert s.kinds == ["child", "hippo"] and s.characters[1].tint == "blue" and s.characters[0].tint is None
    assert s.setting == "beach" and "dance" in s.actions
    s = art.parse_idea("five little ducks splash in a puddle")
    assert s.kinds == ["duck"] and s.characters[0].count == 5 and s.puddle
    s = art.parse_idea("something lovely happens")
    assert len(s.characters) == 2 and s.setting == "meadow" and s.defaulted


def test_every_character_and_setting_builds():
    for k in art.KINDS:
        rig = art.build_character(k, "green" if k == "frog" else None)
        im = art.pose_sprite(rig, 20, 140, "happy", "open", 1)
        assert im.getbbox() is not None
    assert len(art.KINDS) >= 11 and len(art.SETTINGS) >= 11


def test_kids_safety_rejects_unsuitable_idea(job):
    with pytest.raises(ValueError):
        cartoon.run(job, {"idea": "a duck with a gun", "duration": 5, "music": True})


def test_cartoon_video(job):
    t = time.time()
    outs = cartoon.run(job, {"idea": "A curious toddler and a big friendly blue hippo dance in the jungle",
                             "duration": 5, "music": True})
    elapsed = time.time() - t
    video = Path(next(o["path"] for o in outs if o["kind"] == "video"))
    assert_video(video, 5 - 0.6, 5 + 0.1, size=(720, 1280), audio=True)
    assert Path(next(o["path"] for o in outs if o["kind"] == "image")).exists()
    assert elapsed < 60, f"5 s cartoon took {elapsed:.1f}s"
    assert job.updates and job.updates[-1][0] == 1.0
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    ffmpeg.run(["-ss", "2.6", "-i", video, "-frames:v", "1", PREVIEWS / "cartoon_mid.png"])
    assert (PREVIEWS / "cartoon_mid.png").exists()


def test_cartoon_without_music_still_has_sound(job):
    outs = cartoon.run(job, {"idea": "a pink pig and a bunny clap under the stars", "duration": 5, "music": False})
    assert_video(outs[0]["path"], 4.4, 5.1, size=(720, 1280), audio=True)


def test_setting_prefers_named_place_over_activity_word():
    from app.features._cartoon_art import parse_idea
    assert parse_idea("a toddler and a blue hippo swing on jungle vines").setting == "jungle"
    assert parse_idea("kids on the swings at the park").setting == "park"
    assert parse_idea("a bear in the snowy forest").setting == "snow"


IDEA = "A curious toddler and a big friendly blue hippo dance in the jungle"


def test_cartoon_ai_video_one_clip(job, fake_ai):
    outs = cartoon.run(job, {"idea": IDEA, "duration": 8, "quality": "good", "music": True})
    video = Path(next(o["path"] for o in outs if o["kind"] == "video"))
    assert_video(video, 7.4, 8.5, size=(720, 1280), audio=True)
    label = next(o["label"] for o in outs if o["kind"] == "video")
    assert "AI cost $" in label
    assert len(fake_ai) == 1
    assert IDEA in fake_ai[0]["prompt"] and "no text" in fake_ai[0]["prompt"]
    assert "No music" not in fake_ai[0]["prompt"]
    assert (job.dir / "prompt.txt").exists()


def test_cartoon_ai_video_two_clips_for_30_seconds(job, fake_ai):
    outs = cartoon.run(job, {"idea": IDEA, "duration": 30, "quality": "good", "music": False})
    video = Path(next(o["path"] for o in outs if o["kind"] == "video"))
    assert_video(video, 29.4, 30.5, size=(720, 1280), audio=True)
    assert len(fake_ai) == 2
    assert "continues the same scene" in fake_ai[1]["prompt"]
    assert "No music" in fake_ai[0]["prompt"]


def test_cartoon_paid_quality_needs_openrouter_key(job, monkeypatch):
    from app import config
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "")
    with pytest.raises(ValueError, match="OpenRouter"):
        cartoon.run(job, {"idea": IDEA, "duration": 8, "quality": "draft", "music": True})


def test_cartoon_estimate_text():
    assert "$" in cartoon.estimate({"quality": "good", "duration": 10})
    assert "$" in cartoon.estimate({"quality": "best", "duration": 30})
    assert "Free" in cartoon.estimate({"quality": "free", "duration": 10})
