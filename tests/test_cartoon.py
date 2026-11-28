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
