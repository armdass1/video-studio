"""Kids cartoon maker: a short, bright, toddler-safe 3D-style cartoon from a one-line idea.

Free local mode draws original toy-like characters in an animated setting (see _cartoon_art), tells the moment in
3-5 camera cuts, and adds an original bouncy tune plus cartoon sound effects timed to the action. With a FAL key
it first tries an AI text-to-video clip from our own prompt, then adds our music."""
from __future__ import annotations

from ..core import aivideo, audio, ffmpeg, safety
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
    {"name": "music", "type": "checkbox", "label": "Add playful music", "default": True},
]


def _ai_prompt(idea: str, scene: art.Scene) -> str:
    who = ", ".join(f"{c.count} {art.PLURAL[c.kind] if c.count > 1 else c.kind}"
                    + (f" ({c.tint})" if c.tint else "") for c in scene.characters)
    return (f"Vertical 9:16 gentle 3D cartoon for toddlers: {idea}. Characters: {who}, original designs, "
            f"rounded chunky toy-like shapes with big friendly eyes and happy faces, soft pastel lighting, bright "
            f"saturated primary colours, a sunny {scene.setting} setting. Told in 3 to 5 short shots (wide, medium, "
            f"close-up) of the same moment, the same characters in every shot, bouncy playful movement. Calm and "
            f"safe for toddlers: nothing scary, no fast flashing, no text, no logos, no watermarks.")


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
    scene = art.parse_idea(idea)
    seed = art._seed(idea)
    out = job.dir / "cartoon.mp4"
    thumb = job.dir / "cartoon.jpg"

    if aivideo.available():
        job.progress(0.05, "Asking the AI animator to draw your cartoon...")
        clip = aivideo.generate(_ai_prompt(idea, scene), job.dir / "ai_clip.mp4", seconds, "9:16")
        if clip and clip.exists():
            job.progress(0.8, "Adding playful music...")
            d = ffmpeg.duration(clip)
            wav = audio.write_wav(job.dir / "ai_music.wav", _soundtrack(d, True, seed, scene.setting, []))
            ffmpeg.mux(clip, wav, out)
            ffmpeg.thumbnail(out, thumb, at=min(1.5, d / 2))
            job.progress(1.0, "Your cartoon is ready!")
            return [{"path": str(out), "kind": "video", "label": "Kids cartoon (AI)"},
                    {"path": str(thumb), "kind": "image", "label": "Thumbnail"}]
        job.progress(0.1, "The AI animator was busy - drawing it ourselves instead...")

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
