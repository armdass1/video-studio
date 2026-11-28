"""Long video -> Shorts. Builds a ~100 s spoken 'talk' video, then cuts it into vertical clips."""
import re
import time
from pathlib import Path

import numpy as np
import pytest

from app.core import audio, ffmpeg, tts
from app.features import shorts
from tests.conftest import assert_video

SCRIPT = [
    # topic 1: coffee
    "Welcome back to the channel.",
    "Today we are talking about three everyday habits.",
    "First up is coffee.",
    "Most people drink their coffee the moment they wake up.",
    "Here's the thing, that is actually the worst time to drink it.",
    "Your body is already making its own wake up signal in the first hour.",
    "So wait about ninety minutes, and the cup will work much better.",
    # topic 2: gardening
    "Now let's move on to the garden.",
    "Why do tomato plants split open after a storm?",
    "The truth is, it is not the rain on the leaves.",
    "It is the roots drinking too much water too fast.",
    "Water a little every morning, never a flood once a week.",
    "That one simple change saved my whole crop last summer!",
    # topic 3: money
    "Okay, the last topic is money.",
    "The biggest mistake nobody talks about is small subscriptions.",
    "Five dollars here and ten dollars there feels like nothing.",
    "But add them up for a year and the number is crazy.",
    "Sit down tonight and cancel every one you have not used this month.",
    "You won't believe how much you get back!",
    # wrap up
    "That is it for today.",
    "Thanks for watching, and I will see you in the next video.",
]
SR = audio.SR


def _timed_words(sentences):
    """Word timings spread across each spoken sentence (stands in for Whisper where its model isn't available)."""
    words = []
    for text, start, end in sentences:
        toks = text.split()
        weights = np.array([len(t) + 2 for t in toks], dtype=float)
        edges = start + np.concatenate([[0], np.cumsum(weights)]) / weights.sum() * (end - start)
        for t, a, b in zip(toks, edges[:-1], edges[1:]):
            words.append({"word": t, "start": float(a), "end": float(b - 0.02)})
    return words


@pytest.fixture(scope="module")
def talk(tmp_path_factory):
    d = tmp_path_factory.mktemp("talk")
    track = audio.silence(0.6)
    sentences, t = [], 0.6
    for k, line in enumerate(SCRIPT):
        clip = audio.read_wav(tts.speak(line, d / f"s{k}.wav", speed=150))
        idx = np.nonzero(np.abs(clip) > 0.01)[0]       # trim espeak's own leading/trailing silence
        clip = clip[idx[0]: idx[-1] + 1] if len(idx) else clip
        if line.endswith("!"):
            clip = clip * 1.6                           # exclamations a bit louder, like a real talk
        sentences.append((line, t, t + len(clip) / SR))
        track = np.concatenate([track, clip, audio.silence(0.9 if k % 7 == 6 else 0.45)])
        t = len(track) / SR
    track = np.concatenate([track, audio.silence(max(0.5, 100 - len(track) / SR))])
    wav = audio.write_wav(d / "talk.wav", audio.normalize(track, 0.8))
    secs = len(track) / SR

    w, h, fps = 640, 360, 30
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    silent = d / "bg.mp4"
    with ffmpeg.FrameWriter(silent, w, h, fps) as fw:
        for i in range(int(secs * fps)):
            p = i / fps
            r = 120 + 80 * np.sin(xx / 70 + p)
            g = 90 + 60 * np.sin(yy / 50 - p * 0.7)
            b = 140 + 70 * np.sin((xx + yy) / 90 + p * 0.4)
            frame = np.stack([r, g, b], -1)
            cx = int((w - 80) * (0.5 + 0.45 * np.sin(p * 0.9)))     # a moving 'speaker' block
            frame[140:260, cx:cx + 80] = (240, 220, 200)
            fw.write(np.clip(frame, 0, 255).astype(np.uint8))
    video = ffmpeg.mux(silent, wav, d / "talk.mp4")
    return {"path": video, "words": _timed_words(sentences), "seconds": secs}


def _whisper_ready() -> bool:
    try:
        from faster_whisper import WhisperModel
        from app import config
        WhisperModel(config.WHISPER_MODEL, device="cpu", compute_type="int8", local_files_only=True)
        return True
    except Exception:
        return False


def _check_outputs(outs, target, min_clips):
    videos = [o for o in outs if o["kind"] == "video"]
    images = [o for o in outs if o["kind"] == "image"]
    assert len(videos) >= min_clips, outs
    assert len(images) == len(videos)
    scores = []
    for o in videos:
        assert_video(o["path"], min_seconds=target * 0.6 - 0.1, max_seconds=target * 1.4, size=(1080, 1920))
        m = re.match(r"#(\d+) · (\d+(?:\.\d)?)/10 · \S", o["label"])
        assert m, o["label"]
        scores.append(float(m.group(2)))
    assert scores == sorted(scores, reverse=True), scores
    for o in images:
        assert Path(o["path"]).exists() and Path(o["path"]).stat().st_size > 1000
    return videos


def test_shorts_from_upload(job, talk, monkeypatch):
    monkeypatch.setattr(shorts, "_transcribe", lambda *a, **k: [dict(w) for w in talk["words"]])
    t0 = time.time()
    outs = shorts.run(job, {"upload": str(talk["path"]), "url": "", "clips": 3, "clip_length": 15,
                            "caption_style": "yellow", "words_per_line": 2, "hook_title": True})
    elapsed = time.time() - t0
    videos = _check_outputs(outs, 15, 2)
    caps = sorted(job.dir.glob("*_captions.ass"))
    assert len(caps) == len(videos)
    for c in caps:
        assert c.read_text().count("Dialogue:") >= 5, c
    titles = sorted(job.dir.glob("*_title.ass"))
    assert len(titles) == len(videos)
    msgs = " ".join(m for _, m in job.updates)
    assert "best moments" in msgs and "clip 2 of" in msgs
    print(f"\n{len(videos)} clips rendered in {elapsed:.1f}s: " + " | ".join(v["label"] for v in videos))


def test_white_captions_and_no_title(job, talk, monkeypatch):
    monkeypatch.setattr(shorts, "_transcribe", lambda *a, **k: [dict(w) for w in talk["words"]])
    outs = shorts.run(job, {"upload": str(talk["path"]), "clips": 1, "clip_length": 15,
                            "caption_style": "white", "words_per_line": 1, "hook_title": False})
    _check_outputs(outs, 15, 1)
    cap = next(job.dir.glob("*_captions.ass")).read_text()
    assert "&H00FFFFFF,&H00FFFFFF" in cap and cap.count("Dialogue:") >= 5
    assert not list(job.dir.glob("*_title.ass"))


def test_caption_style_none(job, talk, monkeypatch):
    monkeypatch.setattr(shorts, "_transcribe", lambda *a, **k: [dict(w) for w in talk["words"]])
    outs = shorts.run(job, {"upload": str(talk["path"]), "clips": 2, "clip_length": 15,
                            "caption_style": "none", "words_per_line": 2, "hook_title": True})
    _check_outputs(outs, 15, 2)
    assert not list(job.dir.glob("*_captions.ass"))


def test_no_speech_falls_back_to_loudness(job, talk, monkeypatch):
    monkeypatch.setattr(shorts, "_transcribe", lambda *a, **k: [])
    outs = shorts.run(job, {"upload": str(talk["path"]), "clips": 1, "clip_length": 15})
    _check_outputs(outs, 15, 1)
    assert not list(job.dir.glob("*_captions.ass"))


def test_no_source(job):
    with pytest.raises(ValueError, match="Paste a video link or upload a video file"):
        shorts.run(job, {"url": "", "upload": None, "clips": 3, "clip_length": 30})


def test_bad_link_is_friendly(job):
    t0 = time.time()
    with pytest.raises(ValueError):
        shorts.run(job, {"url": "not a link at all", "clips": 1, "clip_length": 15})
    assert time.time() - t0 < 5


def test_local_moments_pick_hooky_windows(talk):
    units = shorts._sentences(talk["words"], 15)
    rms = np.full(int(talk["seconds"] * 10), -20.0)
    moments = shorts._local_moments(units, rms, talk["seconds"], 3, 15)
    assert 2 <= len(moments) <= 3
    for a in moments:
        assert 9 - 0.01 <= a["end"] - a["start"] <= 21 + 0.01
        assert 0 <= a["score"] <= 10 and 1 <= len(a["title"].split()) <= 7
        for b in moments:
            assert a is b or a["end"] <= b["start"] or b["end"] <= a["start"]


@pytest.mark.skipif(not _whisper_ready(), reason="Whisper model not downloaded on this machine")
def test_real_whisper_transcription(job, talk):
    outs = shorts.run(job, {"upload": str(talk["path"]), "clips": 2, "clip_length": 15})
    _check_outputs(outs, 15, 2)
    assert next(job.dir.glob("*_captions.ass")).read_text().count("Dialogue:") >= 5
