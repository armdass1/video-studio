import numpy as np
from PIL import Image, ImageDraw

from app.core import audio, captions, ffmpeg, tts
from conftest import assert_video


def test_core_pipeline(tmp_path):
    w, h, fps = 540, 960, 30
    with ffmpeg.FrameWriter(tmp_path / "v.mp4", w, h, fps) as fw:
        for i in range(fps * 2):
            im = Image.new("RGB", (w, h), (40, 40, 90))
            ImageDraw.Draw(im).ellipse([100 + i * 3, 400, 250 + i * 3, 550], fill=(255, 200, 0))
            fw.write(im)
    speech = tts.speak("Hello there little duck", tmp_path / "s.wav")
    x = audio.read_wav(speech)
    assert len(x) > audio.SR * 0.5
    music = audio.normalize(sum(audio.fit(audio.tone(audio.freq(n), 0.5), 2.0) for n in ("C4", "E4", "G4")))
    audio.write_wav(tmp_path / "m.wav", audio.fit(music + audio.fit(x, 2.0), 2.0))
    ffmpeg.mux(tmp_path / "v.mp4", tmp_path / "m.wav", tmp_path / "av.mp4")
    ass = captions.word_captions([{"word": "hello", "start": 0, "end": 0.6}, {"word": "duck", "start": 0.6, "end": 1.5}],
                                 tmp_path / "c.ass", w, h)
    out = ffmpeg.burn_subtitles(tmp_path / "av.mp4", ass, tmp_path / "final.mp4")
    assert_video(out, 1.9, 2.1, size=(w, h))


def test_normalize_and_transcribe(tmp_path):
    from app.core import transcribe
    src = tmp_path / "odd.mp4"
    ffmpeg.run(["-f", "lavfi", "-i", "testsrc2=s=600x900:r=30:d=2", "-c:v", "libx264", "-pix_fmt", "yuv420p", src])
    out = ffmpeg.normalize(src, tmp_path / "n.mp4")
    assert_video(out, 1.9, 2.1, size=(720, 1280))  # silent input gains a silent audio track
    speech = tts.speak("The quick brown fox jumps over the lazy dog", tmp_path / "s.wav")
    found = [w["word"].strip(".,").lower() for w in transcribe.words(speech)]
    assert "fox" in found and "dog" in found
