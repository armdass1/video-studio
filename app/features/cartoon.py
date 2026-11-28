"""Kids cartoon maker: a short, bright, toddler-safe 3D-style cartoon from a one-line idea.

Free local mode draws original toy-like characters in an animated setting (see _cartoon_art), tells the moment in
3-5 camera cuts, and adds an original bouncy tune plus cartoon sound effects timed to the action. The paid quality
levels make real AI video through OpenRouter from our own prompts (one clip per 15 s, joined and trimmed); the AI
makes the picture and the sound."""
from __future__ import annotations

from ..core import ai, audio, ffmpeg, safety
from . import _cartoon_art as art
from . import _kids_music as km

NAME = "Kids cartoon"
DESCRIPTION = "Type a little idea and get a bright, gentle 3D-style cartoon for toddlers, with playful music."
DURATIONS = [5, 8, 10, 15, 20, 30]
PARAMS = [
    {"name": "idea", "type": "textarea", "label": "What happens in the cartoon?", "required": True,
     "default": "A curious toddler and a big friendly blue hippo dance in the jungle",
     "help": "Name some animals (duck, hippo, bear, bunny, cat, dog, elephant, frog, pig, owl) or a toddler, "
             "a place (meadow, jungle, beach, farm, park, under the sea, night sky, snow, garden, waterfall, "
             "bedroom) and what they do (dance, jump, clap, wave, giggle, spin, sing, sleep)."},
    {"name": "duration", "type": "select", "label": "Length", "default": 10,
     "options": [{"value": d, "label": f"{d} seconds"} for d in DURATIONS]},
    ai.quality_param("kids"),
    {"name": "music", "type": "checkbox", "label": "Add playful music", "default": True},
]


def estimate(params: dict) -> str:
    try:
        seconds = int(float(params.get("duration") or 10))
    except (TypeError, ValueError):
        seconds = 10
    return ai.estimate_text(ai.plan("kids", params.get("quality") or "free", seconds))


def _ai_prompt(idea: str, scene: art.Scene, music: bool) -> str:
    who = ", ".join(f"{c.count} {art.PLURAL[c.kind] if c.count > 1 else c.kind}"
                    + (f" ({c.tint})" if c.tint else "") for c in scene.characters)
    sound = ("Sound: playful cartoon music with a bouncy beat, bouncy cartoon sound effects, giggles and wordless "
             "happy reactions. No spoken dialogue." if music else
             "Sound: only gentle cartoon sound effects and giggles. No music, no spoken dialogue.")
    return (f"Vertical 9:16 bright 3D animated cartoon for toddlers in a big-studio family-film look, soft warm "
            f"sunny light, saturated colours: {idea}. Characters: {who}, original designs only, chunky rounded "
            f"toy-like shapes with big friendly eyes and happy faces, in a sunny {scene.setting} setting. Told in 3 "
            f"to 5 quick cuts (wide, medium, close-up) of the same moment, the same characters in every cut, lively "
            f"motion at real-life speed. {sound} Gentle and toddler-safe: nothing scary, no fast flashing. "
            f"Absolutely no text, no subtitles, no logos, no watermarks.")


def _ai_cartoon(job, p, idea: str, scene: art.Scene, seconds: int, music: bool, out, thumb) -> list:
    n = len(p.clips)
    base = _ai_prompt(idea, scene, music)
    prompts = [base] + [
        base + f" This is part {i + 1} of {n} and it continues the same scene straight on: the exact same "
               f"characters, look and colours as before, and the story moves on a little."
        for i in range(1, n)]
    (job.dir / "prompt.txt").write_text(
        "\n\n".join(f"--- clip {i + 1} ({p.clips[i]} s)\n{t}" for i, t in enumerate(prompts)), encoding="utf-8")
    parts, cost = [], 0.0
    for i, (secs, prompt) in enumerate(zip(p.clips, prompts)):
        lo, hi = 0.1 + 0.7 * i / n, 0.1 + 0.7 * (i + 1) / n
        raw, c = ai.generate(p, prompt, job.dir / f"ai_{i}.mp4", job, clip_seconds=secs, aspect="9:16",
                             progress_span=(lo, hi))
        cost += c
        parts.append(ffmpeg.normalize(raw, job.dir / f"ai_{i}_720.mp4", 720, 1280, 24))
    job.progress(0.82, "Putting the shots together...")
    joined = ffmpeg.concat(parts, job.dir / "ai_joined.mp4") if len(parts) > 1 else parts[0]
    ffmpeg.run(["-i", joined, "-t", f"{seconds}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", out])
    ffmpeg.thumbnail(out, thumb, at=min(seconds * 0.55, seconds - 0.5))
    short = " ".join(idea.split()[:6])
    label = f"Kids cartoon: {short} · {p.label} · AI cost ${cost:.2f}"
    job.progress(1.0, "Your cartoon is ready!")
    return [{"path": str(out), "kind": "video", "label": label},
            {"path": str(thumb), "kind": "image", "label": "Thumbnail"}]


def _soundtrack(seconds: float, music: bool, beats_seed: int, setting: str, events: list, music_track=None):
    track = music_track if music_track is not None else (
        km.ambience(seconds, setting, beats_seed) if not music else km.cartoon_music(seconds, beats_seed)[0])
    track = audio.fit(track * (0.75 if music else 1.0), seconds + 1)
    track = km.add_sfx(track, events, 0.9)
    return audio.fade(audio.normalize(audio.fit(track, seconds), 0.9), 0.02, min(0.8, seconds * 0.1))


def run(job, params: dict) -> list:
    idea = safety.clean_idea(params.get("idea"))
    safety.check_kids(idea)
    try:
        seconds = int(float(params.get("duration") or 10))
    except (TypeError, ValueError):
        raise ValueError("Please pick a length for the cartoon.")
    if seconds not in DURATIONS:
        raise ValueError(f"Please pick one of these lengths: {', '.join(map(str, DURATIONS))} seconds.")
    music = params.get("music", True)
    music = bool(music) and str(music).lower() not in ("false", "0", "off")
    p = ai.plan("kids", str(params.get("quality") or "free").lower(), seconds)
    ai.require(p)
    scene = art.parse_idea(idea)
    seed = art._seed(idea)
    out = job.dir / "cartoon.mp4"
    thumb = job.dir / "cartoon.jpg"

    if p is not None:
        job.progress(0.05, "Asking the AI animator to draw your cartoon...")
        return _ai_cartoon(job, p, idea, scene, seconds, music, out, thumb)

    job.progress(0.05, "Writing a bouncy little tune...")
    track, beats = km.cartoon_music(seconds, seed)
    job.progress(0.1, "Building the characters and the scene...")
    silent = job.dir / "cartoon_silent.mp4"

    def prog(f):
        job.progress(0.1 + 0.75 * min(1.0, f), "Animating the cartoon...")

    res = art.render_scene(idea, seconds, silent, beats=beats, progress=prog, scene=scene, seed=seed)
    job.progress(0.88, "Adding sound effects...")
    mix = _soundtrack(seconds, music, seed, scene.setting, res["events"], track if music else None)
    wav = audio.write_wav(job.dir / "cartoon_audio.wav", mix)
    job.progress(0.93, "Putting picture and sound together...")
    ffmpeg.mux(silent, wav, out)
    ffmpeg.thumbnail(out, thumb, at=min(seconds * 0.55, seconds - 0.5))
    silent.unlink(missing_ok=True)
    job.progress(1.0, "Your cartoon is ready!")
    return [{"path": str(out), "kind": "video", "label": "Kids cartoon"},
            {"path": str(thumb), "kind": "image", "label": "Thumbnail"}]
