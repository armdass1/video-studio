from pathlib import Path

import pytest

from app.core import ffmpeg
from app.features import _cartoon_art as art
from app.features import nursery
from conftest import ROOT, assert_video

PREVIEWS = ROOT / "data-test" / "previews"


def test_local_lyrics_have_a_repeated_refrain():
    idea = "five little ducks splash in a puddle"
    lyrics = nursery.local_lyrics(idea, art.parse_idea(idea))
    hook = lyrics["refrain"][0]
    for n in (2, 3, 4, 6, 9):
        sung = nursery.song_lines(lyrics, n)
        assert len(sung) == n and sung.count(hook) >= 2 and sung[-1] == hook
    text = nursery.lyrics_text(lyrics)
    assert text.count(hook) >= 2
    assert "splash" in text.lower() and "ducks" in text.lower()


def test_lyrics_for_other_ideas_are_gentle_and_short():
    for idea in ("a sleepy owl and a bunny under the stars", "a toddler and a teddy bear in the snow",
                 "a frog hops in the garden"):
        lyrics = nursery.local_lyrics(idea, art.parse_idea(idea))
        for line in sum(lyrics["verses"], []) + lyrics["refrain"]:
            assert 3 <= len(line.split()) <= 8, line


def test_kids_safety_rejects_unsuitable_idea(job):
    with pytest.raises(ValueError):
        nursery.run(job, {"idea": "ducks with a gun", "duration": 10, "tempo": "medium", "lyrics_on_screen": True})


def test_nursery_video(job):
    outs = nursery.run(job, {"idea": "five little ducks splash in a puddle", "duration": 10, "tempo": "medium",
                             "lyrics_on_screen": True})
    video = Path(next(o["path"] for o in outs if o["kind"] == "video"))
    assert_video(video, 10 - 0.6, 10 + 0.1, size=(720, 1280), audio=True)
    assert Path(next(o["path"] for o in outs if o["kind"] == "image")).exists()
    lyr = Path(next(o["path"] for o in outs if o["kind"] == "file")).read_text()
    assert "splash" in lyr.lower()
    assert (job.dir / "lyrics.ass").exists() and "Dialogue:" in (job.dir / "lyrics.ass").read_text()
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    ffmpeg.run(["-ss", "5.2", "-i", video, "-frames:v", "1", PREVIEWS / "nursery_mid.png"])
    assert (PREVIEWS / "nursery_mid.png").exists()


def test_nursery_ai_video_with_lyrics_on_screen(job, fake_ai, monkeypatch):
    # keep the lyrics local and skip speech recognition so the test is fast and needs no network
    monkeypatch.setattr(nursery.llm, "available", lambda: False)
    monkeypatch.setattr(nursery.transcribe, "words", lambda *a, **k: [])
    idea = "five little ducks splash in a puddle"
    outs = nursery.run(job, {"idea": idea, "duration": 15, "quality": "draft", "lyrics_on_screen": True})
    video = Path(next(o["path"] for o in outs if o["kind"] == "video"))
    assert_video(video, 14.4, 15.5, size=(720, 1280), audio=True)
    assert "AI cost $" in next(o["label"] for o in outs if o["kind"] == "video")
    lyr = nursery.local_lyrics(idea, art.parse_idea(idea))
    lines = [l.lower() for l in sum(lyr["verses"], []) + lyr["refrain"]]
    prompt = fake_ai[-1]["prompt"].lower()
    assert any(line in prompt for line in lines), "the prompt should contain a lyric line"
    assert "no text" in prompt
    assert (job.dir / "lyrics.ass").exists() and "Dialogue:" in (job.dir / "lyrics.ass").read_text()
    assert (job.dir / "prompt.txt").exists()


def test_nursery_paid_quality_needs_openrouter_key(job, monkeypatch):
    from app import config
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "")
    with pytest.raises(ValueError, match="OpenRouter"):
        nursery.run(job, {"idea": "five little ducks", "duration": 10, "quality": "draft", "tempo": "medium",
                          "lyrics_on_screen": True})


def test_nursery_estimate_text():
    assert "$" in nursery.estimate({"quality": "draft", "duration": 15})
    assert "Free" in nursery.estimate({"quality": "free", "duration": 15})
