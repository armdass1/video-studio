import os
from pathlib import Path

import pytest

from app import config
from app.core import ffmpeg, llm
from app.features import found_footage as ff
from conftest import assert_video

IDEA = "a delivery driver keeps coming back to the same house at 3 a.m."


def test_local_script_shape():
    s = ff.make_script(IDEA, "auto", 30)
    n = len(s["sentences"])
    assert 4 <= n <= 12
    assert 4 <= len(s["shots"]) <= 8
    idx = [sh["through_sentence"] for sh in s["shots"]]
    assert all(0 <= i < n for i in idx)
    assert idx == sorted(set(idx)) and idx[-1] == n - 1
    assert s["camera"] in ("doorbell", "cctv", "bodycam")


def test_auto_picks_doorbell_for_parcel():
    assert ff.make_script("a parcel keeps appearing on the porch", "auto", 20)["camera"] == "doorbell"
    assert ff.make_script(IDEA, "auto", 20)["camera"] == "doorbell"


@pytest.mark.parametrize("camera", ["doorbell", "cctv", "bodycam"])
def test_found_footage_video(job, camera):
    out = ff.run(job, {"idea": IDEA, "camera": camera, "length": 20, "voice": "narrator", "captions": True})
    video = Path(out[0]["path"])
    assert out[0]["kind"] == "video" and out[1]["kind"] == "image"
    assert_video(video, 17, 23, size=(720, 1280), audio=True)
    assert Path(out[1]["path"]).exists()
    # A mid-video frame at full size, so a person can look at what each camera draws.
    frame_dir = Path(os.environ.get("FOUND_FOOTAGE_FRAME_DIR", job.dir))
    frame_dir.mkdir(parents=True, exist_ok=True)
    png = frame_dir / f"found_{camera}.png"
    ffmpeg.run(["-ss", "9", "-i", str(video), "-frames:v", "1", str(png)])
    assert png.exists() and png.stat().st_size > 10_000


def test_claude_script_is_used_only_when_it_checks_out(monkeypatch):
    good = {"title": "Porch night", "camera": "doorbell", "camera_label": "FRONT DOOR",
            "timestamp": "2026-10-31 03:12:44",
            "sentences": ["It is quiet.", "A figure walks up the path.", "It stands still.", "Then it is gone."],
            "shots": [{"through_sentence": 0, "picture": "Porch.", "action": "nothing moves"},
                      {"through_sentence": 1, "picture": "Path.", "action": "walks up the path"},
                      {"through_sentence": 2, "picture": "Steps.", "action": "stands still"},
                      {"through_sentence": 3, "picture": "Porch.", "action": "vanishes"}]}
    monkeypatch.setattr(ff.llm, "available", lambda: True)
    monkeypatch.setattr(ff.llm, "ask_json", lambda *a, **k: good)
    assert ff.make_script(IDEA, "auto", 20)["title"] == "Porch night"
    bad = dict(good, sentences=good["sentences"][:2])  # too few sentences for the shots
    monkeypatch.setattr(ff.llm, "ask_json", lambda *a, **k: bad)
    assert ff.make_script(IDEA, "auto", 20)["title"] != "Porch night"


def test_captions_off_and_old_voice(job):
    out = ff.run(job, {"idea": "a neighbour keeps watering a dead garden", "camera": "cctv", "length": 20,
                       "voice": "old", "captions": False})
    assert_video(out[0]["path"], 17, 23, size=(720, 1280), audio=True)


def test_estimate_text():
    assert "Free" in ff.estimate({"quality": "free", "length": 30})
    assert "$" in ff.estimate({"quality": "draft", "length": 20})
    assert "$" in ff.estimate({"quality": "best", "length": 45})


def test_paid_quality_without_key_says_so(job, monkeypatch):
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "")
    with pytest.raises(ValueError, match="OpenRouter"):
        ff.run(job, {"idea": IDEA, "camera": "doorbell", "length": 20, "quality": "good"})


def test_shot_seconds_are_whole_and_fit_the_length():
    assert sum(ff._share_seconds([12, 3, 3, 8], 20, 4, 15)) == 20
    assert ff._share_seconds([1, 100], 20, 4, 15) == [5, 15]  # the light shot is lifted to its minimum
    secs = ff._share_seconds([7, 1, 1, 1, 9, 4], 45, 4, 15)
    assert sum(secs) == 45 and min(secs) >= 4 and max(secs) <= 15


@pytest.mark.parametrize("captions", [True, False])
def test_ai_found_footage(job, fake_ai, monkeypatch, captions):
    monkeypatch.setattr(llm, "available", lambda: False)  # the local story, so the sentences are known here
    out = ff.run(job, {"idea": IDEA, "camera": "doorbell", "length": 20, "quality": "draft", "voice": "narrator",
                       "captions": captions})
    video = Path(out[0]["path"])
    assert_video(video, 18.5, 21.5, size=(720, 1280), audio=True)
    assert Path(out[1]["path"]).exists()
    assert "AI cost $" in out[0]["label"]
    # one AI call per shot, the clips covering the whole length
    assert 2 <= len(fake_ai) <= 5
    assert sum(c["seconds"] for c in fake_ai) == 20
    sentences = ff.make_script(IDEA, "doorbell", 20)["sentences"]
    for call in fake_ai:
        assert "fisheye" in call["prompt"]
        assert any(s in call["prompt"] for s in sentences)
    assert (job.dir / "prompts.txt").exists()
