"""Found footage: a narrated 20-45 second story filmed like a doorbell camera, a security camera or a bodycam.

Local mode always works: a template writer makes the story, espeak-ng (or ElevenLabs if set) narrates it, and a
procedural camera renderer films it. Optional upgrades: Claude writes the script (OpenRouter), and paid quality
levels make one AI video clip per shot through OpenRouter, with the narration spoken inside the clip.
"""
import hashlib
import math
import random
import re
import subprocess
from collections import Counter

import numpy as np

from ..core import ai, audio, captions, ffmpeg, llm, safety, transcribe, tts
from ._found_footage_scenes import CAMERAS, FPS, H, W, FootageRenderer, cues_for

NAME = "Found footage"
DESCRIPTION = "A short, eerie story filmed like a doorbell camera, a security camera or a bodycam."
LENGTHS = (20, 30, 45)
VOICE_SPEED = {"narrator": 150, "woman": 155, "man": 150, "old": 130}  # espeak words per minute
LEAD, GAP, TAIL = 0.5, 0.4, 0.8  # seconds: silence before the first line, between lines, after the last
AI_MIN_SHOT = 4  # seconds: the shortest AI clip we ask for

PARAMS = [
    {"name": "idea", "type": "textarea", "label": "Story idea", "required": True,
     "default": "a delivery driver keeps coming back to the same house at 3 a.m.",
     "help": "Who is it, where is it, and what keeps happening?"},
    {"name": "camera", "type": "select", "label": "Camera", "default": "auto", "options": [
        {"value": "auto", "label": "Pick for me"}, {"value": "doorbell", "label": "Doorbell cam"},
        {"value": "cctv", "label": "Security cam"}, {"value": "bodycam", "label": "Bodycam"}]},
    {"name": "length", "type": "select", "label": "Length", "default": 30, "options": [
        {"value": 20, "label": "20 seconds"}, {"value": 30, "label": "30 seconds"},
        {"value": 45, "label": "45 seconds"}]},
    ai.quality_param("footage"),
    {"name": "voice", "type": "select", "label": "Narrator voice", "default": "narrator", "options": [
        {"value": "narrator", "label": "Narrator"}, {"value": "woman", "label": "Woman"},
        {"value": "man", "label": "Man"}, {"value": "old", "label": "Old man"}]},
    {"name": "captions", "type": "checkbox", "label": "On-screen captions", "default": True},
]

# ---------------------------------------------------------------- local story writer

_CAM_WORDS = {
    "doorbell": ("door", "porch", "parcel", "package", "deliver", "doorbell", "gate", "step", "knock", "letter",
                 "front", "mail"),
    "cctv": ("store", "shop", "office", "park", "corridor", "hallway", "hall", "lobby", "lift", "elevator",
             "stair", "warehouse", "garage", "room", "school", "bank", "building"),
    "bodycam": ("walk", "forest", "wood", "search", "patrol", "trail", "road", "field", "hike", "chase", "cabin",
                "officer", "police", "hunt", "creek", "path", "tree"),
}
_PLACE = {"doorbell": "the front door", "cctv": "the corridor", "bodycam": "the trail"}
_LABELS = {"doorbell": ["FRONT DOOR", "PORCH CAM", "DOORBELL 1"], "cctv": ["CAM 03", "HALL CAM 2", "CAM 07"],
           "bodycam": ["BODYCAM 02", "OFFICER CAM", "BWC 1138"]}
_VERB = re.compile(r"\b(keeps?|kept|is|are|was|were|has|have|had|always|never|sees?|saw|watch(?:es)?|walks?|"
                   r"comes?|came|goes|went|won'?t|can'?t|wakes?|hears?|finds?|found|knows?|waits?|returns?|"
                   r"lives?|stays?|stands?|appears?|shows?|starts?|begins?|arrives?)\b", re.I)

_LINES = {  # narration templates for each story beat; {subj} "the delivery driver", {act} what they do
    "setup": ["It is a quiet night at {place}.",
              "Nothing happens at {place} after dark.",
              "The camera has watched {place} for months."],
    "odd": ["Then {subj} {act}.",
            "The first odd thing: {subj} {act}."],
    "repeat": ["It happened again the next night.",
               "Same time, same spot. It happened again.",
               "Two nights later, it happened once more."],
    "closer": ["Look closer. Nothing looks right.",
               "{Subj} never looks at the camera.",
               "The stillness is the worst part."],
    "twist": ["Then the door was already open.",
              "Then the timestamp jumped forward.",
              "Someone was standing right behind the lens."],
    "end": ["We still do not know why {subj} came back.",
            "The camera is still recording.",
            "Nobody has answered the door since."],
}
_VISUALS = {  # (what the camera sees, what happens). Words like walks, stands, door, light, vanish drive the drawing.
    "doorbell": {
        "setup": [("Empty porch under a yellow light. Steps, a path, a dark street beyond the gate.",
                   "nothing moves, the porch light hums")],
        "odd": [("A figure on the path, far off near the gate.", "walks slowly up the path toward the steps")],
        "repeat": [("The same spot, another night. A figure stops at the gate.",
                    "walks up the path and stands still at the bottom of the steps")],
        "closer": [("Closer view of the steps. The figure is still there, facing the door.",
                    "stands motionless at the bottom of the steps")],
        "twist": [("The front door stands open a crack, and the hallway behind it is black.",
                   "the door opens slowly, the figure stands on the steps, then vanishes")],
        "end": [("The porch again. Empty, with the light flickering.",
                 "the porch is empty, the light flickers and nothing is there")],
    },
    "cctv": {
        "setup": [("An empty corridor from high in the corner, grey and grainy.",
                   "nothing moves, the ceiling light hums")],
        "odd": [("A figure comes in through the far door.", "walks in through the far door toward the lens")],
        "repeat": [("Same corridor, another night. The timestamp jumps.",
                    "walks up the corridor and stands at the far end")],
        "closer": [("Tighter view of the far end. The figure faces the lens.",
                    "stands perfectly still, facing the lens")],
        "twist": [("The far door, closed a moment ago, is open.",
                   "the far door swings open, the figure stands there, then vanishes")],
        "end": [("The corridor, empty again. The ceiling light flickers out.",
                 "the corridor is empty, the light flickers")],
    },
    "bodycam": {
        "setup": [("A dark trail, torch beam on the mud, trees on both sides.",
                   "the beam of light wobbles over an empty path")],
        "odd": [("A figure ahead in the torch beam, too far to be sure.", "walks slowly up the path ahead")],
        "repeat": [("The same figure on the same trail, another night.",
                    "walks toward the camera and stands in the beam")],
        "closer": [("The figure stands in the middle of the path, not moving.",
                    "stands still in the beam and does not look away")],
        "twist": [("A cabin at the end of the trail. Its door is opening.",
                   "the cabin door opens, the figure stands in the doorway, then vanishes")],
        "end": [("Back on the trail. Only mud and trees in the beam.", "the path is empty, the beam of light sways")],
    },
}


def _seed(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def _pick_camera(idea: str, rng: random.Random) -> str:
    tokens = re.findall(r"[a-z]+", idea.lower())
    scores = {c: sum(any(t.startswith(w) for w in words) for t in tokens) for c, words in _CAM_WORDS.items()}
    best = max(scores.values())
    if best == 0:
        return rng.choice(CAMERAS)
    return rng.choice([c for c in CAMERAS if scores[c] == best])


def _split_idea(idea: str) -> tuple[str, str]:
    """'a delivery driver keeps coming back...' -> ('the delivery driver', 'keeps coming back ...')."""
    m = _VERB.search(idea)
    if m and m.start() > 0:
        subj, action = idea[:m.start()], idea[m.start():]
    else:
        subj, action = idea, ""
    core = re.sub(r"^(a|an|the|one|this|that)\s+", "", subj.strip(" ,"), flags=re.I)
    subj_phrase = f"the {core}" if core else "someone"
    action = " ".join(action.split()[:12]).rstrip(" ,")
    return subj_phrase, action


def _pick(rng: random.Random, pool: list, used: set):
    choices = [x for x in pool if x not in used] or pool
    x = rng.choice(choices)
    used.add(x)
    return x


def _beats(n: int) -> list[str]:
    seq = ["setup", "odd", "repeat", "closer", "twist", "end"]
    while len(seq) < n:
        seq.insert(len(seq) - 2, "repeat" if len(seq) % 2 else "closer")
    return seq[:n] if n >= 6 else [b for b in seq if b != "repeat"][:n]


def _title(idea: str) -> str:
    short = idea if len(idea) <= 48 else idea[:45].rsplit(" ", 1)[0] + "..."
    return "Found footage: " + short[:1].upper() + short[1:]


def make_script(idea: str, camera: str = "auto", length: int = 30) -> dict:
    """Story for the video: title, camera, camera label, timestamp, narration sentences and shots.
    Uses Claude when a key is set (and the reply checks out), otherwise the local template writer."""
    if llm.available():
        data = _llm_script(idea, camera, length)
        if data:
            return data
    rng = random.Random(_seed(f"{idea}|{camera}|{length}"))
    cam = camera if camera in CAMERAS else _pick_camera(idea, rng)
    subj, action = _split_idea(idea)
    subj_cap = subj[:1].upper() + subj[1:]
    n = max(5, min(11, round(length / 4)))
    beats = _beats(n)
    used: set = set()
    sentences = []
    for beat in beats:
        text = _pick(rng, _LINES[beat], used)
        line = text.format(place=_PLACE[cam], subj=subj, Subj=subj_cap, act=action or "showed up")
        sentences.append(line.replace("..", "."))
    # Shots: one per slice of the sentences; each shot ends at the last sentence it covers.
    count = max(4, min(8, n // 2 + 1))
    throughs = sorted({round((k + 1) * n / count) - 1 for k in range(count)})
    shots = []
    for t in throughs:
        picture, act = _pick(rng, _VISUALS[cam][beats[t]], set())
        shots.append({"through_sentence": t, "picture": picture, "action": act})
    return {
        "title": _title(idea),
        "camera": cam,
        "camera_label": rng.choice(_LABELS[cam]),
        "timestamp": f"2026-10-{rng.randint(1, 28):02d} {rng.randint(2, 4):02d}:"
                     f"{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}",
        "sentences": sentences,
        "shots": shots,
    }


_TS = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")


def _llm_script(idea: str, camera: str, length: int) -> dict | None:
    """Ask Claude for the script. Returns None unless every field passes the checks below."""
    camera_rule = (f'It must be "{camera}".' if camera in CAMERAS
                   else 'Pick the camera that suits the idea best.')
    prompt = f"""Write a {length}-second found-footage story about: "{idea}".
{camera_rule}
Return a JSON object with these keys:
"title": up to 60 characters.
"camera": "doorbell", "cctv" or "bodycam".
"camera_label": up to 20 capital letters, for example "FRONT DOOR" or "CAM 03".
"timestamp": "YYYY-MM-DD HH:MM:SS" between 02:00:00 and 04:59:59.
"sentences": 5 to 10 short narration sentences, in order, each under 16 words. Calm at first, eerie later, ending
  on an unsettling line. Never gory.
"shots": 4 to 8 objects, in order. Each has "through_sentence" (0-based index of the last sentence this shot covers;
  indexes strictly increasing, the last one equal to the last sentence), "picture" (what the camera sees, under 25
  words) and "action" (what happens, under 25 words, using plain words such as walks, stands, door, light or vanishes)."""
    system = ("You write short, eerie found-footage stories for vertical videos. Keep them original, "
              "never gory, and never about real people or brands.")
    data = llm.ask_json(prompt, system, max_tokens=2500)
    if not isinstance(data, dict):
        return None
    try:
        cam = camera if camera in CAMERAS else str(data["camera"])
        sentences = [str(s).strip() for s in data["sentences"]]
        shots = data["shots"]
        title = str(data["title"]).strip()[:80]
        label = str(data["camera_label"]).strip()[:24]
        stamp = str(data["timestamp"]).strip()
        n = len(sentences)
        throughs = [s["through_sentence"] for s in shots]
    except (KeyError, TypeError, ValueError):
        return None
    ok = (cam in CAMERAS and 4 <= n <= 12 and all(0 < len(s) <= 220 for s in sentences)
          and 4 <= len(shots) <= 8 and bool(title) and bool(label) and bool(_TS.fullmatch(stamp))
          and all(type(t) is int and 0 <= t < n for t in throughs)
          and all(b > a for a, b in zip(throughs, throughs[1:])) and throughs[-1] == n - 1)
    if not ok or not all(isinstance(s.get("picture"), str) and isinstance(s.get("action"), str) for s in shots):
        return None
    return {"title": title, "camera": cam, "camera_label": label, "timestamp": stamp, "sentences": sentences,
            "shots": [{"through_sentence": s["through_sentence"], "picture": s["picture"][:300],
                       "action": s["action"][:300]} for s in shots]}


# ---------------------------------------------------------------- narration and timing

def _speak_all(sentences: list[str], voice: str, folder, speed: int) -> list[np.ndarray]:
    clips = []
    for i, text in enumerate(sentences):
        wav = tts.speak(text, folder / f"line_{i:02d}.wav", voice=voice, speed=speed)
        clips.append(audio.read_wav(wav))
    return clips


def _span(clips: list[np.ndarray], keep: list[int]) -> float:
    return LEAD + sum(len(clips[i]) for i in keep) / audio.SR + GAP * (len(keep) - 1)


def _narration(sentences: list[str], voice: str, folder, length: int) -> dict:
    """Speak every line and place them on a timeline that fits the length. Too long: speak faster, then drop
    lines from the middle (the first and last lines always stay)."""
    budget = length - LEAD - TAIL
    speed = VOICE_SPEED[voice]
    clips = _speak_all(sentences, voice, folder, speed)
    keep = list(range(len(sentences)))
    if _span(clips, keep) > budget:
        clips = _speak_all(sentences, voice, folder, speed + 25)
    while _span(clips, keep) > budget and len(keep) > 4:
        keep.pop(len(keep) // 2)
    starts, ends, t = [], [], LEAD
    for i in keep:
        d = len(clips[i]) / audio.SR
        starts.append(t)
        ends.append(t + d)
        t += d + GAP
    track = np.zeros(int((length + 1) * audio.SR), np.float32)
    for start, i in zip(starts, keep):
        track = audio.place(track, clips[i], start)
    words = []  # caption timings: each line's time is shared out across its words by word length
    for k, i in enumerate(keep):
        words += _timed_words(sentences[i], starts[k], ends[k])
    return {"track": audio.normalize(track, 0.8), "keep": keep, "ends": ends, "words": words}


def _timed_words(sentence: str, start: float, end: float) -> list[dict]:
    """Share one line's time from start to end across its words, longer words getting more time."""
    toks = sentence.split()
    weights = [len(re.sub(r"\W", "", w)) + 1 for w in toks]
    total, cur, dur = sum(weights), start, end - start
    out = []
    for w, wt in zip(toks, weights):
        nxt = cur + dur * wt / total
        out.append({"word": w, "start": cur, "end": nxt})
        cur = nxt
    return out


def _shots(script: dict, narr: dict, length: int) -> list[dict]:
    """Turn the script's shots into time spans, ending each shot after the speech it covers."""
    keep, ends = narr["keep"], narr["ends"]
    out, prev = [], 0.0
    for sh in script["shots"]:
        cands = [k for k, orig in enumerate(keep) if orig <= sh["through_sentence"]]
        k = cands[-1] if cands else 0
        end = min(float(length), ends[k] + GAP / 2)
        if end - prev < 0.5:  # too short to see: the shot before it runs on
            continue
        out.append({"start": prev, "end": end, "picture": sh["picture"], "action": sh["action"],
                    "cues": cues_for(sh["action"])})
        prev = end
    if not out:
        first = script["shots"][0]
        out.append({"start": 0.0, "end": float(length), "picture": first["picture"], "action": first["action"],
                    "cues": cues_for(first["action"])})
    out[-1]["end"] = float(length)
    return out


def _thump() -> np.ndarray:
    t = np.arange(int(0.9 * audio.SR)) / audio.SR
    phase = 2 * np.pi * np.cumsum(55 * np.exp(-t * 3) + 30) / audio.SR
    return (np.sin(phase) * np.exp(-t * 6) * 0.7).astype(np.float32)


def _static_burst(seed: int) -> np.ndarray:
    n = int(0.35 * audio.SR)
    env = np.exp(-np.arange(n) / audio.SR * 9)
    return (audio.noise(0.35, "white", seed=seed) * env * 0.18).astype(np.float32)


def _mix(narr: dict, shots: list[dict], length: int, seed: int) -> np.ndarray:
    """Narration over low room tone, with a thump at the twist and static bursts at cuts."""
    room = audio.lowpass(audio.noise(length, "brown", seed=seed), 240) * 0.08
    track = audio.fit(room.astype(np.float32), length)
    track = audio.fit(track + audio.fit(narr["track"], length), length)
    twist = shots[min(len(shots) - 1, int(len(shots) * 0.6))]
    track = audio.place(track, _thump(), twist["start"])
    for k, sh in enumerate(shots[1:], start=1):
        if k in (1, len(shots) - 1):
            track = audio.place(track, _static_burst(seed + k), sh["start"])
    return audio.fade(np.clip(track, -1, 1), 0.2, 0.8)


# ---------------------------------------------------------------- pictures

# ---------------------------------------------------------------- paid AI footage

_AI_LOOK = {  # how each camera should look in the AI clip (our own wording)
    "doorbell": "a fixed, wide fisheye view from a doorbell camera by a front door, flat washed-out colours, "
                "soft blurred corners",
    "cctv": "a fixed security camera high in a corner looking down, grainy picture, a low frame rate with a slight "
            "stutter, grey infrared colours at night",
    "bodycam": "a chest-mounted bodycam, handheld with a natural shake, lit only by a torch in the dark",
}
_AI_VOICE = {"narrator": "a calm man", "woman": "a calm woman", "man": "a low male voice",
             "old": "an elderly man"}


def _cover(sentences: list[str], shots: list[dict]) -> list[dict]:
    """Give each shot the narration lines it covers: the ones after the previous shot, up to its through_sentence."""
    prev = -1
    for sh in shots:
        sh["lines"] = sentences[prev + 1:sh["through_sentence"] + 1]
        sh["words"] = sum(len(s.split()) for s in sh["lines"])
        prev = sh["through_sentence"]
    return shots


def _ai_shots(script: dict, length: int, cap: int) -> list[dict]:
    """The shots that get an AI clip. Too many for the length (each needs AI_MIN_SHOT seconds): the lightest
    shot is dropped, its lines going to the shot after it. The last shot always stays."""
    shots = [dict(sh) for sh in script["shots"]]
    most = max(1, length // AI_MIN_SHOT)
    _cover(script["sentences"], shots)
    while len(shots) > most:
        del shots[min(range(len(shots) - 1), key=lambda i: shots[i]["words"])]
        _cover(script["sentences"], shots)
    return shots


def _share_seconds(weights: list[int], total: int, lo: int, hi: int) -> list[int]:
    """Whole seconds per shot, in proportion to each weight, each between lo and hi, adding up to exactly total.
    Finds the scale factor by bisection, then gives out the whole seconds by largest remainder."""
    w = [max(x, 1) for x in weights]

    def shares(scale: float) -> list[float]:
        return [min(hi, max(lo, scale * x)) for x in w]

    a, b = 0.0, hi / min(w)  # at b every shot is at hi, so the total fits
    for _ in range(100):
        mid = (a + b) / 2
        if sum(shares(mid)) < total:
            a = mid
        else:
            b = mid
    x = shares(b)
    base = [math.floor(v) for v in x]
    spare = total - sum(base)
    for i in sorted(range(len(x)), key=lambda i: x[i] - base[i], reverse=True)[:spare]:
        base[i] += 1
    return base


def _ai_prompt(camera: str, shot: dict, voice: str) -> str:
    lines = " ".join(f'"{s}"' for s in shot["lines"])
    return (f"Found footage shot on {_AI_LOOK[camera]}. One continuous take at real-life speed. "
            f"The camera sees: {shot['picture']} What happens: {shot['action']}. "
            f"Narration by {_AI_VOICE[voice]}: a calm voice-over that says exactly these lines, in order, and "
            f"nothing else: {lines} "
            "Under the faint, real sound of the place. No music. Eerie and still, never gory. "
            "No on-screen text, timestamps, captions, logos or watermarks.")


def _norm_word(w: str) -> str:
    return re.sub(r"[^a-z0-9']", "", w.lower())


def _heard_enough(heard: list[dict], sentences: list[str]) -> bool:
    """True when speech timing found at least 40% of the script's words."""
    want = Counter(x for s in sentences for x in map(_norm_word, s.split()) if x)
    got = Counter(x for x in map(_norm_word, (w["word"] for w in heard)) if x)
    total = sum(want.values())
    return total > 0 and sum((want & got).values()) >= 0.4 * total


def _spread_words(shots: list[dict]) -> list[dict]:
    """Caption timings without speech timing: each shot's lines share out its span evenly."""
    words, t = [], 0.0
    for sh in shots:
        step = sh["secs"] / len(sh["lines"])
        for k, line in enumerate(sh["lines"]):
            words += _timed_words(line, t + k * step, t + (k + 1) * step)
        t += sh["secs"]
    return words


def _ai_frames(clip, n: int):
    """Decode a video into 720x1280 frames at FPS, looping it if it is shorter than n frames."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-stream_loop", "-1", "-i", str(clip), "-frames:v", str(n),
           "-vf", f"fps={FPS},scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},format=rgb24",
           "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size, made, last = W * H * 3, 0, None
    try:
        while made < n:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            last = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
            made += 1
            yield last
    finally:
        proc.kill()
        proc.wait()


# ---------------------------------------------------------------- the job

def estimate(params: dict) -> str:
    """Price of a whole video at the chosen quality, shown under the form."""
    return ai.estimate_text(ai.plan("footage", str(params.get("quality", "free")), int(params.get("length", 30))))


def _ai_film(job, script: dict, p, length: int, voice: str, show_captions: bool, seed: int) -> list[dict]:
    """Paid quality: one AI clip per shot, each with its narration spoken inside it. The clips are joined, framed
    with our camera label, REC dot and timestamp, and captioned like the free path."""
    camera = script["camera"]
    cap = max(ai.MODELS[p.model]["durations"])
    shots = _ai_shots(script, length, cap)
    for sh, secs in zip(shots, _share_seconds([sh["words"] for sh in shots], length, AI_MIN_SHOT, cap)):
        sh["secs"] = secs
    count = len(shots)
    clips, prompts, cost = [], [], 0.0
    for i, sh in enumerate(shots):
        prompt = _ai_prompt(camera, sh, voice)
        prompts.append(f"Shot {i + 1}, {sh['secs']} s\n{prompt}")
        lo, hi = 0.10 + 0.70 * i / count, 0.10 + 0.70 * (i + 1) / count
        job.progress(lo, f"Filming shot {i + 1} of {count} with {p.name}")
        raw, shot_cost = ai.generate(p, prompt, job.dir / f"ai_{i:02d}.mp4", job, clip_seconds=sh["secs"],
                                     aspect="9:16", progress_span=(lo, hi))
        cost += shot_cost
        clips.append(ffmpeg.normalize(raw, job.dir / f"norm_{i:02d}.mp4", W, H, FPS))
    (job.dir / "prompts.txt").write_text("\n\n".join(prompts), encoding="utf-8")

    job.progress(0.82, "Joining the shots")
    joined = ffmpeg.concat(clips, job.dir / "joined.mp4")
    heard = transcribe.words(joined) if show_captions else []

    job.progress(0.86, "Adding our camera label")
    total = round(length * FPS)  # the frame count trims the joined footage to exactly the length
    picture = job.dir / "picture.mp4"
    renderer = FootageRenderer(camera, script["camera_label"], script["timestamp"], seed)
    with ffmpeg.FrameWriter(picture, W, H, FPS) as writer:
        for f, arr in enumerate(_ai_frames(joined, total)):
            writer.write(renderer.overlay(arr, f))

    job.progress(0.92, "Putting sound and picture together")
    out = job.dir / "found_footage.mp4"
    if show_captions:
        av = ffmpeg.mux(picture, joined, job.dir / "av.mp4")
        words = heard if _heard_enough(heard, script["sentences"]) else _spread_words(shots)
        ass = captions.word_captions(words, job.dir / "captions.ass", W, H, words_per_line=3,
                                     color="&H00FFFFFF", highlight="&H0000FFFF", font="DejaVu Sans",
                                     font_size=52, y_ratio=0.86)
        ffmpeg.burn_subtitles(av, ass, out)
    else:
        ffmpeg.mux(picture, joined, out)

    job.progress(0.96, "Making the thumbnail")
    thumb = ffmpeg.thumbnail(out, job.dir / "thumbnail.jpg", at=length * 0.45)
    for pattern in ("ai_*.mp4", "norm_*.mp4", "joined.mp4", "picture.mp4", "av.mp4", "captions.ass"):
        for junk in job.dir.glob(pattern):
            junk.unlink(missing_ok=True)
    return [
        {"path": str(out), "kind": "video", "label": f"{script['title']} · {p.label} · AI cost ${cost:.2f}"},
        {"path": str(thumb), "kind": "image", "label": "Thumbnail"},
    ]


def run(job, params: dict) -> list[dict]:
    idea = safety.clean_idea(params.get("idea", ""))
    length = int(params.get("length", 30))
    if length not in LENGTHS:
        raise ValueError("Please choose a length of 20, 30 or 45 seconds.")
    camera = str(params.get("camera", "auto"))
    if camera != "auto" and camera not in CAMERAS:
        raise ValueError("Please pick a camera from the list.")
    voice = str(params.get("voice", "narrator"))
    if voice not in VOICE_SPEED:
        raise ValueError("Please pick a narrator voice from the list.")
    # Free unless the user picked a paid level; a paid level without a key stops here with a plain message.
    p = ai.plan("footage", str(params.get("quality", "free")), length)
    ai.require(p)
    show_captions = bool(params.get("captions", True))
    seed = _seed(idea)

    job.progress(0.03, "Writing the story")
    script = make_script(idea, camera, length)
    if p is not None:
        return _ai_film(job, script, p, length, voice, show_captions, seed)

    job.progress(0.08, "Recording the narration")
    narr = _narration(script["sentences"], voice, job.dir, length)
    shots = _shots(script, narr, length)
    job.progress(0.14, "Mixing the sound")
    track = _mix(narr, shots, length, seed)
    wav = audio.write_wav(job.dir / "mix.wav", track)

    cam = script["camera"]
    renderer = FootageRenderer(cam, script["camera_label"], script["timestamp"], seed)
    total = round(length * FPS)
    picture = job.dir / "picture.mp4"
    job.progress(0.18, "Filming the first shot")
    with ffmpeg.FrameWriter(picture, W, H, FPS) as writer:
        f = 0
        for i, shot in enumerate(shots):
            f_end = total if i == len(shots) - 1 else round(shot["end"] * FPS)
            n = max(0, f_end - f)
            for k in range(n):
                writer.write(renderer.frame(f + k, i, shot["cues"], shot["start"], shot["end"] - shot["start"]))
            f = f_end
            job.progress(0.18 + 0.66 * (i + 1) / len(shots), f"Filmed shot {i + 1} of {len(shots)}")

    job.progress(0.86, "Putting sound and picture together")
    out = job.dir / "found_footage.mp4"
    if show_captions:
        av = ffmpeg.mux(picture, wav, job.dir / "av.mp4")
        job.progress(0.92, "Adding captions")
        ass = captions.word_captions(narr["words"], job.dir / "captions.ass", W, H, words_per_line=3,
                                     color="&H00FFFFFF", highlight="&H0000FFFF", font="DejaVu Sans",
                                     font_size=52, y_ratio=0.86)
        ffmpeg.burn_subtitles(av, ass, out)
    else:
        ffmpeg.mux(picture, wav, out)

    job.progress(0.96, "Making the thumbnail")
    thumb = ffmpeg.thumbnail(out, job.dir / "thumbnail.jpg", at=length * 0.45)
    for junk in ("picture.mp4", "av.mp4", "mix.wav", "captions.ass"):
        (job.dir / junk).unlink(missing_ok=True)
    for line in job.dir.glob("line_*.wav"):
        line.unlink(missing_ok=True)
    return [
        {"path": str(out), "kind": "video", "label": script["title"]},
        {"path": str(thumb), "kind": "image", "label": "Thumbnail"},
    ]
