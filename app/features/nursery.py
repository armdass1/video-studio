"""Nursery rhyme video maker: an original gentle rhyme with a repeated refrain, sung to an original tune.

Lyrics come from Claude when a key is set (asked for ORIGINAL words), otherwise from a small local rhyme builder.
The tune is a major-pentatonic melody (one note per word) over ukulele strums, xylophone, bass and hand claps;
each word is sung with the offline voice at its melody pitch. The cartoon characters dance on the beat and the
words appear one by one on screen. The paid quality levels instead have an AI video maker sing and dance the rhyme
(one clip per 15 s, joined and trimmed); the words on screen are then matched to what it actually sang."""
from __future__ import annotations

import random
import re

import numpy as np

from ..core import ai, audio, captions, ffmpeg, llm, safety, transcribe, tts
from . import _cartoon_art as art
from . import _kids_music as km

NAME = "Nursery rhyme"
DESCRIPTION = "Turn an idea into an original sing-along nursery rhyme video with dancing cartoon friends."
DURATIONS = [10, 15, 20, 30]
TEMPO = {"slow": 88, "medium": 104, "fast": 120}
PARAMS = [
    {"name": "idea", "type": "textarea", "label": "What is the rhyme about?", "required": True,
     "default": "Five little ducks splash in a puddle",
     "help": "Animals (duck, hippo, bear, bunny, cat, dog, elephant, frog, pig, owl) or a toddler, a place and "
             "what they do - for example 'a sleepy owl and a bunny under the stars'."},
    {"name": "duration", "type": "select", "label": "Length", "default": 15,
     "options": [{"value": d, "label": f"{d} seconds"} for d in DURATIONS]},
    ai.quality_param("kids"),
    {"name": "tempo", "type": "select", "label": "Speed", "default": "medium",
     "help": "Only the Free mode uses this speed. The AI quality levels sing at their own pace.",
     "options": [{"value": "slow", "label": "Slow and gentle"}, {"value": "medium", "label": "Medium"},
                 {"value": "fast", "label": "Fast and bouncy"}]},
    {"name": "lyrics_on_screen", "type": "checkbox", "label": "Show the words on screen", "default": True},
]


def estimate(params: dict) -> str:
    try:
        seconds = int(float(params.get("duration") or 15))
    except (TypeError, ValueError):
        seconds = 15
    return ai.estimate_text(ai.plan("kids", params.get("quality") or "free", seconds))

# ----------------------------------------------------------------------------------------------------- lyrics
RHYMES = [["day", "play", "way", "hooray", "say", "stay", "away"], ["sun", "fun", "run", "one", "done"],
          ["sky", "high", "fly", "by", "bye"], ["tree", "me", "see", "three", "free", "sea", "happily"],
          ["song", "along", "long", "strong"], ["ground", "round", "sound", "around", "town", "down"],
          ["bright", "light", "night", "moonlight", "tight"], ["splash", "dash", "flash"],
          ["hop", "top", "stop", "pop"], ["you", "too", "blue", "new", "two", "moo"],
          ["bed", "red", "head", "sleepyhead"], ["feet", "sweet", "beat", "treat"],
          ["snow", "go", "so", "glow", "slow", "toe"], ["ball", "wall", "all", "tall", "small"],
          ["eyes", "skies", "surprise"]]
VERBS = ["splash", "dance", "jump", "hop", "clap", "sing", "swim", "play", "wave", "spin", "twirl", "run", "skip",
         "waddle", "wiggle", "giggle", "laugh", "sleep", "paddle", "fly", "roll", "stomp", "march", "bounce",
         "sway", "nap", "swing", "slide", "dig", "paint", "climb", "tumble", "wobble", "shake", "flap", "quack",
         "dream", "smile", "cuddle", "hug", "read", "bake", "build", "skate", "sled", "float", "dive", "kick"]
EXTRA_VERBS = ["clap", "dance", "hop", "wiggle", "spin", "jump", "sway", "twirl"]
PLACE = {"meadow": ("in the", "meadow"), "jungle": ("in the", "jungle"), "beach": ("on the", "sand"),
         "farm": ("on the", "farm"), "park": ("in the", "park"), "ocean": ("in the", "sea"),
         "night": ("under the", "stars"), "snow": ("in the", "snow"), "garden": ("in the", "garden"),
         "waterfall": ("by the", "waterfall"), "bedroom": ("in the", "playroom")}
_STOP = {"the", "a", "an", "my", "our", "big", "little", "small", "tiny", "happy", "sunny", "muddy", "deep", "blue",
         "green", "red", "yellow", "pink", "bright", "lovely", "great", "huge", "wet", "cosy", "cozy", "warm", "soft",
         "very", "some", "their", "his", "her", "giant", "pretty", "shiny", "sparkly", "magic", "friendly"}
_NUM_WORDS = {2: "Two", 3: "Three", 4: "Four", 5: "Five"}


def _base(w: str) -> str | None:
    for cand in (w, w[:-1], w[:-2], w[:-3], w[:-3] + "e", w[:-4], w[:-2] + "e"):
        if cand in VERBS:
            return cand
    return None


def _rhyme_group(word: str) -> list | None:
    word = word.lower().strip(".,!?")
    return next((g for g in RHYMES if word in g), None)


def _subject(scene: art.Scene) -> tuple[str, str]:
    """(long subject, short subject), always plural so the verb never needs an -s."""
    cs = scene.characters
    if len(cs) == 1 and cs[0].count > 1:
        c = cs[0]
        plural = art.PLURAL[c.kind]
        return f"{_NUM_WORDS.get(c.count, 'Five')} little {plural}", f"Little {plural}"
    if len(cs) == 1:
        nm = cs[0].name if cs[0].kind != "child" else "Baby"
        return f"Little {nm} and me", f"{nm} and me"
    a, b = cs[0], cs[1]
    na = art.PLURAL[a.kind].capitalize() if a.count > 1 else (a.name if a.kind != "child" else "Baby")
    nb = art.PLURAL[b.kind] if b.count > 1 else (b.name if b.kind != "child" else "Baby")
    return f"{na} and {nb}", f"{na} and {nb}"


def local_lyrics(idea: str, scene: art.Scene) -> dict:
    """Original rhyme from the idea's characters, action and place, with a repeated refrain."""
    words = re.findall(r"[a-z]+", idea.lower())
    rng = random.Random(art._seed(idea))
    verbs = []
    for w in words:
        b = _base(w)
        if b and b not in verbs:
            verbs.append(b)
    verb = verbs[0] if verbs else rng.choice(["dance", "clap", "hop", "play"])
    verb2 = next((v for v in verbs[1:] if v != verb), None) or rng.choice([v for v in EXTRA_VERBS if v != verb])
    prep, place = PLACE.get(scene.setting, ("in the", "meadow"))
    for i, w in enumerate(words[:-1]):
        if w in ("in", "on", "at", "by", "under", "near", "into", "inside"):
            j = i + 1
            while j < len(words) and words[j] in _STOP:
                j += 1
            if j < len(words) and len(words[j]) > 2 and words[j] not in art._WORD_KIND and _base(words[j]) is None:
                prep, place = (w + " the" if w != "into" else "into the"), words[j]
                break
    subj, short = _subject(scene)
    V = verb.capitalize()
    sleepy = verb in ("sleep", "nap", "dream", "cuddle") or "sleep" in scene.actions
    if sleepy:
        hook = "Hush now, hush now, close your eyes,"
        answer = f"{short} dream beneath the skies."
    else:
        hook = f"{V}, {verb}, {verb} all day!"
        answer = f"{short} {verb2} and shout hooray!"
    by_setting = {
        "night": ("Little stars are shining bright,", f"{short} {verb} in the soft moonlight."),
        "snow": ("Soft white snow falls nice and slow,", f"{short} {verb} and off we go!"),
        "ocean": ("Bubbles float up from the sea,", f"{short} {verb} so happily!"),
        "bedroom": ("Toys and blocks along the wall,", f"{short} {verb} and have a ball!"),
        "beach": ("Waves go swish upon the sand,", f"{short} {verb} hand in hand!"),
    }
    # a couplet that rhymes on its last words: line 2 rhymes with the place when the dictionary knows it
    g = _rhyme_group(place)
    if g:
        end = rng.choice([w for w in g if w != place])
        v1 = [f"{subj} {verb} {prep} {place},", f"{V} and {verb} and {verb2}, {end}!"]
    else:
        v1 = [f"{V} {prep} {place} in the sun,", f"{short} {verb}, it's so much fun!"]
    v2 = list(by_setting.get(scene.setting, (f"{V}, {verb}, one, two, three,", f"Come and {verb} along with me!")))
    v3 = ["Round and round and up and down,", f"{short} {verb2} all over town!"]
    if sleepy:
        v1 = ["The day is done, the sun has gone,", f"{short} yawn with pyjamas on."]
        v3 = ["Gently, gently, rock and sway,", f"{short} rest till another day."]
    title = f"{V} {prep.split()[0].capitalize()} The {place.capitalize()}" if not sleepy else "Sleepy Time Song"
    def fit(line):  # keep every line singable in one bar (8 words at most)
        if len(line.split()) > 8:
            line = line.replace(subj, short, 1)
        return " ".join(line.split()[:8])
    verses = [[fit(v[0]), fit(v[1])] for v in (v1, v2, v3)]
    return {"title": title, "verses": verses, "refrain": [fit(hook), fit(answer)], "source": "local"}


def _clean_line(line) -> str | None:
    if not isinstance(line, str):
        return None
    line = " ".join(re.sub(r"[^A-Za-z' ,.!?-]", " ", line).split())
    words = line.split()
    if not 2 <= len(words) <= 9:
        return None
    return " ".join(words[:8])


def ai_lyrics(idea: str) -> dict | None:
    data = llm.ask_json(
        f"Write a short ORIGINAL nursery rhyme for toddlers about: {idea}\n"
        "Rules: entirely new words - never reuse or adapt the lyrics of any existing song or rhyme; gentle, happy "
        "and simple; short common words; every line 4 to 7 words; two-line verses that rhyme; a catchy two-line "
        "refrain whose first line repeats the main action word (it will be sung several times).\n"
        'JSON shape: {"title": str, "verses": [[line, line], [line, line], [line, line]], "refrain": [line, line]}',
        system="You write gentle, original songs for toddlers.")
    if not isinstance(data, dict):
        return None
    try:
        verses = [[_clean_line(l) for l in v][:2] for v in data.get("verses", [])][:4]
        verses = [v for v in verses if len(v) == 2 and all(v)]
        refrain = [_clean_line(l) for l in data.get("refrain", [])][:2]
        if len(verses) < 2 or len(refrain) < 2 or not all(refrain):
            return None
        safety.check_kids(" ".join(sum(verses, []) + refrain))
    except (ValueError, TypeError, AttributeError):
        return None
    return {"title": str(data.get("title") or "Our Song")[:60], "verses": verses, "refrain": refrain,
            "source": "ai"}


def song_lines(lyrics: dict, n: int) -> list:
    """Order lines to fill n one-bar slots: verse, refrain, verse, refrain... always ending on the refrain hook,
    so the refrain hook is sung at least twice."""
    hook, answer = lyrics["refrain"]
    n = max(2, n)
    if n == 2:
        return [hook, hook]
    if n == 3:
        return [hook, lyrics["verses"][0][0], hook]
    seq, vi = [], 0
    while len(seq) < n:
        seq += list(lyrics["verses"][vi % len(lyrics["verses"])])
        vi += 1
        seq += [hook, answer]
    seq = seq[:n]
    if seq[-1] != hook:
        if seq[-2:] == [hook, answer][:len(seq[-2:])] or seq[-1] == answer:
            seq[-1] = hook
        else:
            seq[-2:] = [hook, hook] if n >= 4 else seq[-2:]
    if seq.count(hook) < 2:
        seq[-2] = hook
    return seq


def lyrics_text(lyrics: dict) -> str:
    hook, answer = lyrics["refrain"]
    parts = [lyrics["title"], ""]
    for v in lyrics["verses"]:
        parts += v + ["", hook, answer, ""]
    return "\n".join(parts).strip() + "\n"


# ------------------------------------------------------------------------------------------------------- music
RHYTHM = {1: [8], 2: [4, 4], 3: [2, 2, 4], 4: [2, 2, 2, 2], 5: [1, 1, 2, 2, 2], 6: [1, 1, 2, 1, 1, 2],
          7: [1, 1, 1, 1, 2, 1, 1], 8: [1] * 8}


def _words(line: str) -> list:
    return [w for w in (re.sub(r"[^A-Za-z'-]", "", t) for t in line.split()) if w]


def compose(lines: list, bpm: float, seconds: float, seed: int, intro_beats: int):
    """Melody + backing. Returns (backing track, notes [{word, midi, start, dur}], beat times, key)."""
    rng = random.Random(seed)
    beat = 60.0 / bpm
    key = rng.choice([0, 2, 5])          # C, D or F major: comfortable for the kid voice
    loop = rng.choice(km.LOOPS)
    t_song = intro_beats * beat
    melodies: dict = {}
    notes = []
    for li, line in enumerate(lines):
        ws = _words(line)[:8]
        rhythm = RHYTHM[len(ws)]
        bar_t = t_song + li * 4 * beat
        root, iv = km.CHORDS[loop[li % len(loop)]]
        pcs = {(key + root + i) % 12 for i in iv}
        if line not in melodies:
            prev = 64 + key if li % 2 == 0 else 67 + key
            mel = []
            for wi in range(len(ws)):
                prev = km.pick_melody_note(prev, pcs, rng, 60 + key, 74 + key, key)
                mel.append(prev)
            if li % 2 == 1 or len(lines) - 1 == li:
                mel[-1] = 60 + key + (12 if mel[-1] > 67 + key else 0)  # resolve home at the end of a couplet
            melodies[line] = mel
        t = bar_t
        for w, m, r in zip(ws, melodies[line], rhythm):
            notes.append({"word": w, "midi": m, "start": t, "dur": r * beat / 2})
            t += r * beat / 2
    n_beats = int(seconds / beat) + 3
    beats = [i * beat for i in range(n_beats)]
    track = np.zeros(int((seconds + 2) * audio.SR), np.float32)
    cl, kk, sh = km.clap(0.42), km.kick(0.35), km.shaker(0.08)
    bar = -1  # bars are anchored to the first sung line; bar -1 is the count-in (partly before t=0)
    while t_song + bar * 4 * beat < seconds:
        t0 = t_song + bar * 4 * beat
        in_song = 0 <= bar < len(lines)
        root, iv = km.CHORDS[loop[bar % len(loop)]] if in_song else km.CHORDS["I"]
        chord = km.ukulele_voicing(key + root, iv)
        for slot, up in ((0, False), (2, False), (3, True), (5, True), (6, False), (7, True)):
            ts = t0 + slot * beat / 2
            if 0 <= ts < seconds and (in_song or bar >= len(lines) or ts >= t0 + 2 * beat):
                track = audio.place(track, km.strum(chord, beat * (0.9 if slot in (0, 6) else 0.45),
                                                    0.085 if not up else 0.06, up), ts)
        for b in range(4):
            tb = t0 + b * beat
            if tb >= seconds:
                break
            if tb < 0:
                continue
            if b in (1, 3):
                track = audio.place(track, cl, tb)
            else:
                track = audio.place(track, kk, tb)
            track = audio.place(track, sh, tb + beat / 2)
            if b in (0, 2):
                bm = 36 + (key + root) % 12 + (7 if b == 2 else 0)
                track = audio.place(track, audio.tone(km.midi_hz(bm), beat * 1.6, "bass", 0.32), tb)
        bar += 1
    for n in notes:  # xylophone doubles the sung melody an octave up
        track = audio.place(track, audio.tone(km.midi_hz(n["midi"] + 12), min(0.9, n["dur"] * 1.6), "bell", 0.16),
                            n["start"])
    return audio.normalize(audio.fit(track, seconds), 0.8), notes, beats, key


def _trim_lead(x: np.ndarray, thr=0.02) -> np.ndarray:
    idx = np.nonzero(np.abs(x) > thr)[0]
    return x[max(0, idx[0] - 60):] if len(idx) else x


def sing(notes: list, seconds: float, workdir, progress=None) -> np.ndarray:
    """Sing each word at its melody pitch (offline voice), lined up with the note starts."""
    vox = np.zeros(int((seconds + 2) * audio.SR), np.float32)
    workdir.mkdir(exist_ok=True)
    cache: dict = {}
    for i, n in enumerate(notes):
        if n["start"] >= seconds - 0.1:
            break
        key = (n["word"].lower(), n["midi"])
        if key not in cache:
            wav = workdir / f"w{len(cache)}.wav"
            tts.sing_note(n["word"], km.midi_hz(n["midi"]), max(0.5, n["dur"] * 1.4), wav)
            cache[key] = _trim_lead(audio.read_wav(wav))
        x = cache[key].copy()
        limit = int(max(n["dur"] * 1.25, 0.22) * audio.SR)
        if len(x) > limit:
            x = audio.fade(x[:limit], 0.0, 0.06)
        vox = audio.place(vox, x, max(0.0, n["start"] - 0.015))
        if progress and i % 6 == 0:
            progress(i / max(1, len(notes)))
    vox = audio.fit(vox, seconds)
    echo = np.zeros_like(vox)
    d = int(0.16 * audio.SR)
    echo[d:] = vox[:-d] * 0.22
    return audio.normalize(vox + echo, 0.85)


# ------------------------------------------------------------------------------------------------------ AI video
def _ai_lines(lyrics: dict, secs: int, clip_no: int) -> list:
    """The lines one AI clip sings: about 2 words a second, always including the refrain hook. Each clip starts
    from a different verse so a longer video does not repeat itself."""
    k = clip_no % len(lyrics["verses"])
    shifted = dict(lyrics, verses=lyrics["verses"][k:] + lyrics["verses"][:k])
    budget, used, chosen = 2 * secs, 0, []
    for line in song_lines(shifted, max(2, secs // 3)):
        n = len(_words(line))
        if used + n > budget:
            break
        chosen.append(line)
        used += n
    hook = lyrics["refrain"][0]
    if not chosen:
        chosen = [hook]
    if hook not in chosen:
        chosen[-1] = hook
    return chosen


def _ai_prompt(idea: str, lines: list, part: int, parts: int) -> str:
    sung = "\n".join(lines)
    cont = ("" if part == 0 else
            f" This is part {part + 1} of {parts} and it continues the same scene straight on: the exact same "
            "characters, look and colours as before.")
    return (f"Vertical 9:16 bright, sunny 3D animated cartoon for toddlers, soft and cheerful: {idea}. Original "
            "chunky toy-like characters with big friendly eyes dance on the beat, with lively movement at real-life "
            "speed. A short, cheerful, ORIGINAL nursery rhyme, sung clearly by a sweet child-like voice, to a simple "
            "bouncy melody over ukulele, xylophone and hand claps. Sing these exact lyrics, line by line, and no "
            f"other words:\n{sung}\n{cont} Gentle and toddler-safe; original characters only; no text, subtitles, "
            "logos or watermarks.")


def _ai_run(job, p, idea: str, scene: art.Scene, lyrics: dict, seconds: int, show: bool) -> list:
    n = len(p.clips)
    chunks = [_ai_lines(lyrics, c, i) for i, c in enumerate(p.clips)]
    prompts = [_ai_prompt(idea, chunk, i, n) for i, chunk in enumerate(chunks)]
    (job.dir / "prompt.txt").write_text(
        "\n\n".join(f"--- clip {i + 1} ({p.clips[i]} s)\n{t}" for i, t in enumerate(prompts)), encoding="utf-8")
    parts, cost = [], 0.0
    for i, (secs, prompt) in enumerate(zip(p.clips, prompts)):
        lo, hi = 0.1 + 0.7 * i / n, 0.1 + 0.7 * (i + 1) / n
        raw, c = ai.generate(p, prompt, job.dir / f"ai_{i}.mp4", job, clip_seconds=secs, aspect="9:16",
                             progress_span=(lo, hi))
        cost += c
        parts.append(ffmpeg.normalize(raw, job.dir / f"ai_{i}_720.mp4", 720, 1280, 24))
    job.progress(0.82, "Putting the dance together...")
    joined = ffmpeg.concat(parts, job.dir / "ai_joined.mp4") if n > 1 else parts[0]
    song = job.dir / "rhyme_ai.mp4"
    ffmpeg.run(["-i", joined, "-t", f"{seconds}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", song])
    out = job.dir / "nursery_rhyme.mp4"
    if show:
        job.progress(0.88, "Matching the words to the singing...")
        lyric_words = [w for chunk in chunks for line in chunk for w in _words(line)]
        heard = [w for w in transcribe.words(song) if w["start"] < seconds]
        if heard and len(heard) >= 0.4 * len(lyric_words):
            words = heard
        else:  # the singing was hard to hear: spread the lyric words evenly over the clip
            slot = (seconds - 1.0) / max(1, len(lyric_words))
            words = [{"word": w, "start": 0.5 + i * slot, "end": 0.5 + i * slot + slot * 0.9}
                     for i, w in enumerate(lyric_words)]
        ass = captions.word_captions(words, job.dir / "lyrics.ass", 720, 1280, words_per_line=3,
                                     color="&H00FFFFFF", highlight="&H0000E1FF", y_ratio=0.2)
        job.progress(0.93, "Adding the words on screen...")
        ffmpeg.burn_subtitles(song, ass, out)
    else:
        song.replace(out)
    thumb = ffmpeg.thumbnail(out, job.dir / "nursery_rhyme.jpg", at=min(seconds * 0.5, seconds - 0.5))
    short = " ".join(idea.split()[:6])
    job.progress(1.0, "Your sing-along is ready!")
    return [{"path": str(out), "kind": "video",
             "label": f"{NAME}: {short} · {p.label} · AI cost ${cost:.2f}"},
            {"path": str(thumb), "kind": "image", "label": "Thumbnail"},
            {"path": str(job.dir / "lyrics.txt"), "kind": "file", "label": "Lyrics"}]


# ---------------------------------------------------------------------------------------------------------- run
def run(job, params: dict) -> list:
    idea = safety.clean_idea(params.get("idea"))
    safety.check_kids(idea)
    try:
        seconds = int(float(params.get("duration") or 15))
    except (TypeError, ValueError):
        raise ValueError("Please pick a length for the song.")
    if seconds not in DURATIONS:
        raise ValueError(f"Please pick one of these lengths: {', '.join(map(str, DURATIONS))} seconds.")
    tempo = str(params.get("tempo") or "medium").lower()
    if tempo not in TEMPO:
        raise ValueError("Please pick a speed: slow, medium or fast.")
    show = params.get("lyrics_on_screen", True)
    show = bool(show) and str(show).lower() not in ("false", "0", "off")
    p = ai.plan("kids", str(params.get("quality") or "free").lower(), seconds)
    ai.require(p)
    scene = art.parse_idea(idea)
    seed = art._seed(idea)

    job.progress(0.03, "Writing an original little rhyme...")
    lyrics = ai_lyrics(idea) if llm.available() else None
    lyrics = lyrics or local_lyrics(idea, scene)
    if p is not None:
        (job.dir / "lyrics.txt").write_text(lyrics_text(lyrics), encoding="utf-8")
        job.progress(0.06, "Asking the AI singers to make your rhyme...")
        return _ai_run(job, p, idea, scene, lyrics, seconds, show)
    bpm = TEMPO[tempo]
    beat = 60.0 / bpm
    intro_beats = 4 if seconds >= 15 else 2
    n_lines = max(2, int((seconds - intro_beats * beat - 0.9) / (4 * beat)))
    lines = song_lines(lyrics, n_lines)
    (job.dir / "lyrics.txt").write_text(lyrics_text(lyrics), encoding="utf-8")

    job.progress(0.08, "Composing the tune...")
    backing, notes, beats, _ = compose(lines, bpm, seconds, seed, intro_beats)
    job.progress(0.12, "Singing the words...")
    vox = sing(notes, seconds, job.dir / "vox", lambda f: job.progress(0.12 + 0.13 * f, "Singing the words..."))
    mix = audio.normalize(backing * 0.62 + vox * 0.75, 0.92)
    mix = audio.fade(mix, 0.02, min(1.5, seconds * 0.1))
    wav = audio.write_wav(job.dir / "song.wav", mix)

    job.progress(0.27, "Getting the dancers ready...")
    silent = job.dir / "rhyme_silent.mp4"
    sing_times = [(n["start"], n["start"] + n["dur"] * 0.85) for n in notes]
    first = scene.actions[0] if scene.actions else "dance"
    acts = [first] + [a for a in ("dance", "clap", "sing") if a != first]
    art.render_scene(idea, seconds, silent, beats=beats, actions=acts, sing_times=sing_times, scene=scene, seed=seed,
                     progress=lambda f: job.progress(0.27 + 0.58 * min(1.0, f), "Animating the dance..."))
    job.progress(0.87, "Adding the song...")
    muxed = job.dir / "rhyme_audio.mp4"
    ffmpeg.mux(silent, wav, muxed)
    out = job.dir / "nursery_rhyme.mp4"
    if show:
        job.progress(0.92, "Adding the words on screen...")
        words = [{"word": n["word"], "start": n["start"], "end": n["start"] + n["dur"]} for n in notes
                 if n["start"] < seconds]
        ass = captions.word_captions(words, job.dir / "lyrics.ass", art.W, art.H, words_per_line=3,
                                     color="&H00FFFFFF", highlight="&H0000E1FF", y_ratio=0.2)
        ffmpeg.burn_subtitles(muxed, ass, out)
        muxed.unlink(missing_ok=True)
    else:
        muxed.replace(out)
    silent.unlink(missing_ok=True)
    thumb = ffmpeg.thumbnail(out, job.dir / "nursery_rhyme.jpg", at=min(seconds * 0.5, seconds - 0.5))
    job.progress(1.0, "Your sing-along is ready!")
    return [{"path": str(out), "kind": "video", "label": f"Nursery rhyme: {lyrics['title']}"},
            {"path": str(thumb), "kind": "image", "label": "Thumbnail"},
            {"path": str(job.dir / "lyrics.txt"), "kind": "file", "label": "Lyrics"}]
