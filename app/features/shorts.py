"""Long video -> vertical Shorts: find the best moments, reframe to 9:16 and burn word-by-word captions."""
import re
import threading
import wave
from pathlib import Path

import numpy as np

from .. import config
from ..core import captions, ffmpeg, llm

NAME = "Long video → Shorts"
DESCRIPTION = "Paste a link or upload a long video and get the best moments back as vertical Shorts with captions."

PARAMS = [
    {"name": "url", "type": "url", "label": "Video link", "required": False, "default": "",
     "help": "A YouTube (or other) link. Only clip videos you own or have permission to use."},
    {"name": "upload", "type": "file", "label": "…or upload a video", "required": False, "default": None},
    {"name": "clips", "type": "number", "label": "How many Shorts", "default": 5, "min": 1, "max": 10},
    {"name": "clip_length", "type": "select", "label": "Length of each Short (seconds)", "default": 30,
     "options": [15, 30, 45, 60], "help": "A target: each clip may be a little shorter or longer so it ends on a full sentence."},
    {"name": "caption_style", "type": "select", "label": "Captions", "default": "yellow",
     "options": [{"value": "yellow", "label": "Yellow word-by-word"}, {"value": "white", "label": "White word-by-word"},
                 {"value": "none", "label": "No captions"}]},
    {"name": "words_per_line", "type": "select", "label": "Words on screen at once", "default": 2, "options": [1, 2, 3]},
    {"name": "hook_title", "type": "checkbox", "label": "Big hook title for the first 3 seconds", "default": True},
]

W, H, FPS = 1080, 1920, 30
SPREAD = 0.4          # clips may be up to 40% shorter/longer than the target, to end on a sentence
PAD_BEFORE, PAD_AFTER = 0.15, 0.35
STYLES = ["crop", "blur", "zoom"]   # rotated so no two neighbouring clips look the same

HOOK_WORDS = [
    "secret", "secrets", "never", "always", "why", "how", "mistake", "mistakes", "truth", "nobody", "everyone",
    "best", "worst", "crazy", "insane", "shocking", "surprising", "wrong", "stop", "biggest", "hidden", "real",
    "actually", "literally", "free", "money", "fail", "failed", "problem", "imagine", "warning", "important",
    "honestly", "simple", "easy", "first", "only", "ever", "number one", "most people", "no one",
    "you won't believe", "here's the thing", "here is the thing", "the truth is", "the problem is", "let me tell you",
    "what if", "did you know", "the reason", "changed my life", "game changer", "the trick", "the key",
]
WEAK_STARTS = ("and", "but", "so", "or", "because", "which", "then", "also", "um", "uh")

_MODEL = None
_LOADER = None
_MODEL_LOCK = threading.Lock()
MODEL_DOWNLOAD_WAIT = 240  # seconds to wait for a first-time model download before falling back


# ---------------------------------------------------------------- entry point
def run(job, params: dict) -> list[dict]:
    url = str(params.get("url") or "").strip()
    upload = params.get("upload")
    if not url and not upload:
        raise ValueError("Paste a video link or upload a video file.")
    n_clips = int(max(1, min(10, float(params.get("clips") or 5))))
    target = float(params.get("clip_length") or 30)
    style = str(params.get("caption_style") or "yellow")
    wpl = int(params.get("words_per_line") or 2)
    want_title = _truthy(params.get("hook_title", True))

    job.dir.mkdir(parents=True, exist_ok=True)
    if upload:
        src = Path(str(upload))
        if not src.is_file():
            raise ValueError("The uploaded file could not be found - please upload it again.")
        job.progress(0.02, "Reading your video…")
    else:
        src = _download(job, url)
    info = _inspect(src)
    total = info["duration"]

    job.progress(0.16, "Pulling out the sound…")
    wav = job.dir / "speech16k.wav"
    ffmpeg.run(["-i", src, "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", wav])
    samples = _read_wav16(wav)

    job.progress(0.2, "Listening and writing down every word (this takes a while)…")
    words = _transcribe(job, wav, total, 0.2, 0.5)

    job.progress(0.52, "Finding the best moments…")
    rms = _rms_frames(samples)
    if words:
        units = _sentences(words, target)
        moments = _llm_moments(units, total, n_clips, target) or []
        if len(moments) < n_clips:
            local = _local_moments(units, rms, total, n_clips, target)
            moments = _merge(moments, local, n_clips)
    else:
        moments = _loudness_moments(rms, total, n_clips, target)
    if not moments:
        raise ValueError("That video is too short to cut Shorts from - try a longer one.")
    moments.sort(key=lambda m: -m["score"])

    outputs = []
    span = 0.98 - 0.58
    for k, m in enumerate(moments):
        job.progress(0.58 + span * k / len(moments), f"Making clip {k + 1} of {len(moments)}…")
        clip_words = [] if style == "none" else [
            {"word": w["word"].strip(".,;:\"") or w["word"], "start": w["start"] - m["start"],
             "end": w["end"] - m["start"]}
            for w in words if w["start"] >= m["start"] - 0.05 and w["end"] <= m["end"] + 0.05]
        out = job.dir / f"short_{k + 1:02d}.mp4"
        _render(job.dir, src, info, m, STYLES[k % len(STYLES)], out, clip_words, style, wpl,
                m["title"] if want_title else "", k + 1)
        thumb = ffmpeg.thumbnail(out, job.dir / f"short_{k + 1:02d}.jpg", at=min(1.0, (m["end"] - m["start"]) / 3))
        label = f"#{k + 1} · {m['score']:.1f}/10 · {m['title']}"
        outputs.append({"path": str(out), "kind": "video", "label": label})
        outputs.append({"path": str(thumb), "kind": "image", "label": f"Thumbnail for #{k + 1}"})
    job.progress(1.0, f"Done - {len(moments)} Shorts ready, best first.")
    return outputs


def _truthy(v) -> bool:
    return bool(v) and str(v).lower() not in ("false", "0", "off", "no")


# ---------------------------------------------------------------- source
def _download(job, url: str) -> Path:
    if not re.match(r"^https?://\S+$", url):
        raise ValueError("That link doesn't look right - it should start with http:// or https://")
    try:
        import yt_dlp
    except ImportError:
        raise ValueError("Downloading from links isn't set up on this computer - please upload the video file instead.")

    def hook(d):
        if d.get("status") == "downloading":
            done, size = d.get("downloaded_bytes") or 0, d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            frac = min(1.0, done / size) if size else 0.0
            job.progress(0.01 + 0.13 * frac, f"Downloading the video… {int(frac * 100)}%")
        elif d.get("status") == "finished":
            job.progress(0.14, "Download finished, joining sound and picture…")

    opts = {
        "format": "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/bv*[height<=1080]+ba/b[height<=1080]/b",
        "merge_output_format": "mp4", "outtmpl": str(job.dir / "source.%(ext)s"), "noplaylist": True,
        "quiet": True, "no_warnings": True, "noprogress": True, "progress_hooks": [hook],
        "socket_timeout": 20, "retries": 2, "overwrites": True,
    }
    job.progress(0.01, "Downloading the video…")
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
            if info and info.get("_type") == "playlist":
                raise ValueError("That link is a playlist - please paste a link to a single video.")
    except ValueError:
        raise
    except Exception as exc:  # yt_dlp.utils.DownloadError and friends
        msg = str(exc).lower()
        if "private" in msg or "sign in" in msg or "login" in msg:
            raise ValueError("That video is private or needs a login - please upload the file instead.")
        if "unsupported url" in msg:
            raise ValueError("That website isn't supported - please upload the video file instead.")
        raise ValueError("Couldn't download that video. Check the link, or upload the video file instead.")
    found = sorted(job.dir.glob("source.*"), key=lambda p: p.stat().st_size, reverse=True)
    found = [p for p in found if p.suffix in (".mp4", ".mkv", ".webm", ".mov") and ".part" not in p.name]
    if not found:
        raise ValueError("Couldn't download that video. Check the link, or upload the video file instead.")
    return found[0]


def _inspect(src: Path) -> dict:
    try:
        meta = ffmpeg.probe(src)
    except Exception:
        raise ValueError("That file doesn't look like a video we can read. Try an MP4, MOV or MKV file.")
    streams = meta.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"
                  and not s.get("disposition", {}).get("attached_pic")), None)
    if not any(s.get("codec_type") == "audio" for s in streams):
        raise ValueError("That video has no sound, so there is nothing to find moments or captions in.")
    try:
        dur = float(meta["format"]["duration"])
    except (KeyError, ValueError, TypeError):
        raise ValueError("Couldn't tell how long that video is - try another file.")
    if dur < 5:
        raise ValueError("That video is too short to cut Shorts from - try a longer one.")
    return {"duration": dur, "has_video": video is not None,
            "size": (int(video["width"]), int(video["height"])) if video else (0, 0)}


# ---------------------------------------------------------------- audio + transcript
def _read_wav16(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return data.astype(np.float32) / 32768.0


def _rms_frames(x: np.ndarray, sr: int = 16000, hop: float = 0.1) -> np.ndarray:
    """Loudness in dB per 0.1 s."""
    n = int(sr * hop)
    if len(x) < n:
        return np.full(1, -60.0)
    frames = x[: len(x) // n * n].reshape(-1, n)
    return 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-5)


def _model():
    """Load faster-whisper once per process. A first-time download runs in a background thread with a time limit,
    so a blocked or very slow network never hangs a job (it falls back to loudness-only moments instead)."""
    global _MODEL, _LOADER
    with _MODEL_LOCK:
        if _MODEL is not None:
            return _MODEL
        from faster_whisper import WhisperModel
        kw = {"device": "cpu", "compute_type": "int8"}
        try:
            _MODEL = WhisperModel(config.WHISPER_MODEL, local_files_only=True, **kw)
            return _MODEL
        except Exception:
            pass  # not downloaded yet
        if _LOADER is None or not _LOADER.is_alive():
            def load():
                global _MODEL
                try:
                    _MODEL = WhisperModel(config.WHISPER_MODEL, **kw)
                except Exception:
                    pass
            _LOADER = threading.Thread(target=load, daemon=True, name="whisper-download")
            _LOADER.start()
        loader = _LOADER
    loader.join(MODEL_DOWNLOAD_WAIT)
    if _MODEL is None:
        raise RuntimeError("speech model not available")
    return _MODEL


def _transcribe(job, wav: Path, total: float, lo: float, hi: float) -> list[dict]:
    try:
        model = _model()
    except Exception:
        job.progress(hi, "The speech-recognition model couldn't be loaded - picking moments by loudness, "
                         "without captions.")
        return []
    # Pass decoded 16 kHz samples, not the file path: faster-whisper's own file decoder breaks with PyAV >= 19.
    segments, _info = model.transcribe(_read_wav16(wav), word_timestamps=True, vad_filter=True)
    words = []
    for seg in segments:
        for w in seg.words or []:
            text = w.word.strip()
            if text and w.end > w.start - 1e-3:
                words.append({"word": text, "start": float(w.start), "end": float(max(w.end, w.start + 0.05))})
        job.progress(lo + (hi - lo) * min(1.0, seg.end / max(total, 1)), "Listening and writing down every word…")
    words.sort(key=lambda w: w["start"])
    return words


def _sentences(words: list[dict], target: float) -> list[dict]:
    """Group words into sentences (end on . ? ! or a long pause); split very long ones at commas/pauses."""
    raw, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        if nxt is None or re.search(r"[.?!]['\"]?$", w["word"]) or nxt["start"] - w["end"] > 0.9:
            raw.append(cur)
            cur = []
    limit = max(4.0, target * (1 - SPREAD) * 0.6)
    units = []
    for group in raw:
        for part in _split_long(group, limit):
            units.append({"start": part[0]["start"], "end": part[-1]["end"],
                          "text": " ".join(w["word"] for w in part), "words": part})
    return units


def _split_long(group: list[dict], limit: float) -> list[list[dict]]:
    if group[-1]["end"] - group[0]["start"] <= limit or len(group) < 4:
        return [group]
    best, best_val = None, -1.0
    for i in range(1, len(group) - 1):
        gap = group[i + 1]["start"] - group[i]["end"]
        val = gap + (0.5 if group[i]["word"].endswith((",", ";", ":")) else 0)
        balance = min(i + 1, len(group) - i - 1) / len(group)
        val += balance
        if val > best_val:
            best, best_val = i, val
    return _split_long(group[:best + 1], limit) + _split_long(group[best + 1:], limit)


# ---------------------------------------------------------------- moment finding
def _hook_hits(text: str) -> int:
    t = " " + re.sub(r"[^a-z' ]", " ", text.lower().replace("’", "'")) + " "
    return sum(t.count(f" {h} ") for h in HOOK_WORDS)


def _first_sentence_strength(text: str) -> float:
    words = text.split()
    s = 0.0
    if 3 <= len(words) <= 14:
        s += 0.35
    if text.rstrip().endswith(("?", "!")):
        s += 0.3
    s += min(0.45, 0.25 * _hook_hits(text))
    if words and words[0].lower().strip(",.") in ("you", "here's", "this", "what", "why", "how", "nobody", "never",
                                                 "imagine", "stop", "the"):
        s += 0.15
    if words and words[0].lower().strip(",.") in WEAK_STARTS:
        s -= 0.35
    return float(np.clip(s, 0, 1))


def _score_window(units: list[dict], i: int, j: int, rms: np.ndarray, avg_wps: float, g_mean: float,
                  g_p90: float) -> float:
    seg = units[i:j + 1]
    start, end = seg[0]["start"], seg[-1]["end"]
    dur = max(0.5, end - start)
    n_words = sum(len(u["words"]) for u in seg)
    rate = float(np.clip((n_words / dur / max(avg_wps, 0.1) - 0.75) / 0.5, 0, 1))
    win = rms[int(start * 10): max(int(start * 10) + 1, int(end * 10))]
    loud = float(np.clip((win.mean() - g_mean + 2) / 6, 0, 1)) if len(win) else 0
    peaks = float(np.clip((win > g_p90).mean() * 4, 0, 1)) if len(win) else 0
    text = " ".join(u["text"] for u in seg)
    qe = float(np.clip(0.45 * (text.count("?") + text.count("!")), 0, 1))
    hooks = float(np.clip(_hook_hits(text) / 4, 0, 1))
    first = _first_sentence_strength(seg[0]["text"])
    ends_clean = 0.5 if re.search(r"[.?!]['\"]?$", seg[-1]["text"]) else 0.0
    raw = 1.6 * rate + 1.2 * loud + 0.8 * peaks + 1.4 * qe + 2.2 * hooks + 2.3 * first + ends_clean  # max 10
    return round(float(np.clip(1.5 + 0.85 * raw, 0, 10)), 1)


def _bounds(total: float, start: float, end: float) -> tuple[float, float]:
    return max(0.0, start - PAD_BEFORE), min(total, end + PAD_AFTER)


def _local_moments(units: list[dict], rms: np.ndarray, total: float, n: int, target: float) -> list[dict]:
    lo, hi = target * (1 - SPREAD), target * (1 + SPREAD)
    if total <= hi:  # the whole video is about one clip long
        s, e = _bounds(total, units[0]["start"], units[-1]["end"])
        return [{"start": s, "end": e, "score": 5.0, "title": _hook_title(units)}]
    n_words = sum(len(u["words"]) for u in units)
    speech = sum(u["end"] - u["start"] for u in units)
    avg_wps = n_words / max(speech, 1)
    g_mean, g_p90 = float(rms.mean()), float(np.percentile(rms, 90))
    cands = []
    for i in range(len(units)):
        for j in range(i, len(units)):
            s, e = _bounds(total, units[i]["start"], units[j]["end"])
            if e - s > hi:
                break
            if e - s >= lo:
                score = _score_window(units, i, j, rms, avg_wps, g_mean, g_p90)
                closeness = 1 - abs((e - s) - target) / target   # small nudge toward the target length
                cands.append((score + 0.3 * closeness, score, s, e, i, j))
    if not cands:  # e.g. one endless sentence: cut at word boundaries instead
        return _word_windows(units, total, n, target)
    cands.sort(key=lambda c: -c[0])
    chosen = []
    for _, score, s, e, i, j in cands:
        if all(e <= c["start"] or s >= c["end"] for c in chosen):
            chosen.append({"start": s, "end": e, "score": score, "title": _hook_title(units[i:j + 1])})
            if len(chosen) >= n:
                break
    return chosen


def _word_windows(units: list[dict], total: float, n: int, target: float) -> list[dict]:
    words = [w for u in units for w in u["words"]]
    out, i = [], 0
    while i < len(words) and len(out) < n:
        j = i
        while j + 1 < len(words) and words[j + 1]["end"] - words[i]["start"] <= target:
            j += 1
        s, e = _bounds(total, words[i]["start"], words[j]["end"])
        if e - s >= target * (1 - SPREAD):
            seg = [{"text": " ".join(w["word"] for w in words[i:j + 1]), "words": words[i:j + 1]}]
            out.append({"start": s, "end": e, "score": 5.0, "title": _hook_title(seg)})
        i = j + 1
    return out


def _loudness_moments(rms: np.ndarray, total: float, n: int, target: float) -> list[dict]:
    """No words recognised: pick the liveliest windows by loudness."""
    length = min(target, total)
    g_mean, g_p90 = float(rms.mean()), float(np.percentile(rms, 90))
    cands, t = [], 0.0
    step = max(1.0, length / 4)
    while t + length <= total + 1e-6:
        win = rms[int(t * 10): int((t + length) * 10)]
        raw = 6 * np.clip((win.mean() - g_mean + 2) / 6, 0, 1) + 4 * np.clip((win > g_p90).mean() * 4, 0, 1)
        cands.append((round(float(1.5 + 0.85 * raw), 1), t, t + length))
        t += step
    cands.sort(key=lambda c: -c[0])
    chosen = []
    for score, s, e in cands:
        if all(e <= c["start"] or s >= c["end"] for c in chosen):
            chosen.append({"start": s, "end": e, "score": score, "title": "WAIT FOR IT"})
            if len(chosen) >= n:
                break
    for k, c in enumerate(sorted(chosen, key=lambda c: c["start"])):
        c["title"] = ["WAIT FOR IT", "WATCH THIS", "THIS PART", "DON'T MISS THIS", "HERE IT COMES"][k % 5]
    return chosen


def _merge(first: list[dict], extra: list[dict], n: int) -> list[dict]:
    out = list(first)
    for m in extra:
        if len(out) >= n:
            break
        if all(m["end"] <= o["start"] or m["start"] >= o["end"] for o in out):
            out.append(m)
    return out


def _hook_title(units: list[dict]) -> str:
    """The punchiest short sentence/phrase from the first lines of the clip, at most 7 words."""
    cands = []
    for rank, u in enumerate(units[:3]):
        for sentence in re.split(r"(?<=[.?!])\s+", u["text"]):
            words = sentence.split()
            pieces = [sentence] if len(words) <= 7 else re.split(r"(?<=[,;:])\s+", sentence)
            for phrase in pieces:
                words = phrase.split()
                if len(words) < 2 or (phrase is not sentence and _ends_weak(words)):
                    continue
                cut = len(words) > 7
                words = _trim_weak(words[:7])
                if len(words) < 2:
                    continue
                score = 2.0 * _hook_hits(phrase) + (1.2 if phrase.rstrip().endswith(("?", "!")) else 0)
                score += 1.0 if 3 <= len(words) <= 7 and not cut else (0.2 if not cut else -0.6)
                score -= 0.6 * rank + (0.8 if words[0].lower().strip(",.") in WEAK_STARTS else 0)
                cands.append((score, " ".join(words) + ("…" if cut else "")))
    if not cands:
        text = " ".join(u["text"] for u in units).split()
        return _tidy(" ".join(text[:5])) or "WATCH THIS"
    return _tidy(max(cands, key=lambda c: c[0])[1]) or "WATCH THIS"


_FUNCTION_WORDS = {"a", "an", "the", "to", "of", "is", "are", "was", "and", "or", "but", "so", "in", "on", "at",
                   "for", "with", "that", "it", "my", "your", "their", "this", "be", "by", "from", "as", "if"}


def _ends_weak(words: list[str]) -> bool:
    return re.sub(r"[^a-z']", "", words[-1].lower()) in _FUNCTION_WORDS


def _trim_weak(words: list[str]) -> list[str]:
    words = list(words)
    while len(words) > 1 and _ends_weak(words):
        words.pop()
    return words


def _tidy(title: str) -> str:
    title = re.sub(r"[\s,;:.\-]+(…?)$", r"\1", title.strip())
    title = re.sub(r"^(and|but|so|or|um|uh)\s+", "", title, flags=re.I)
    return title[:1].upper() + title[1:]


def _llm_moments(units: list[dict], total: float, n: int, target: float) -> list[dict] | None:
    if not llm.available():
        return None
    lines = "\n".join(f"[{u['start']:.1f}-{u['end']:.1f}] {u['text']}" for u in units)
    if len(lines) > 60000:
        lines = lines[:60000]
    prompt = (f"Here is a timestamped transcript (seconds) of a {total:.0f}-second video.\n\n{lines}\n\n"
              f"Pick the {n} best moments to post as vertical short-form clips. Each should be about {target:.0f} "
              f"seconds (between {target * (1 - SPREAD):.0f} and {target * (1 + SPREAD):.0f}), start at the start of a "
              f"line and end at the end of a line, make sense on its own, open with a strong hook, and must not overlap "
              f"another moment. For each give a punchy hook title of at most 7 words and a 0-10 virality score. "
              f'Return {{"moments": [{{"start": number, "end": number, "title": string, "score": number}}]}}, best first.')
    data = llm.ask_json(prompt, system="You are an expert short-form video editor.")
    items = data.get("moments") if isinstance(data, dict) else data if isinstance(data, list) else None
    if not isinstance(items, list):
        return None
    starts = [u["start"] for u in units]
    ends = [u["end"] for u in units]
    out = []
    for it in items[:n]:
        try:
            s, e = float(it["start"]), float(it["end"])
            score = float(it.get("score", 7))
            title = " ".join(str(it.get("title", "")).split()[:7])
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
        if not (0 <= s < e <= total + 1):
            continue
        s = min(starts, key=lambda x: abs(x - s))   # snap to sentence boundaries
        e = min(ends, key=lambda x: abs(x - e))
        s, e = _bounds(total, s, e)
        if not (target * (1 - SPREAD) - 1 <= e - s <= target * (1 + SPREAD) + 1):
            continue
        if any(not (e <= o["start"] or s >= o["end"]) for o in out):
            continue
        inside = [u for u in units if u["start"] >= s - 0.01 and u["end"] <= e + 0.01]
        out.append({"start": s, "end": e, "score": round(float(np.clip(score, 0, 10)), 1),
                    "title": _tidy(title) or _hook_title(inside or units)})
    return out or None


# ---------------------------------------------------------------- rendering
def _esc_path(p: Path) -> str:
    return str(Path(p).resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def _title_lines(title: str, max_chars: int = 16) -> list[str]:
    lines, cur = [], ""
    for w in title.upper().split():
        if cur and len(cur) + 1 + len(w) > max_chars:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return lines[:3]


def _render(folder: Path, src: Path, info: dict, m: dict, framing: str, out: Path, words: list[dict],
            cap_style: str, wpl: int, title: str, idx: int) -> Path:
    dur = m["end"] - m["start"]
    subs = []
    if words and cap_style != "none":
        kw = {} if cap_style == "yellow" else {"color": "&H00FFFFFF", "highlight": "&H0000FFFF"}
        subs.append(captions.word_captions(words, folder / f"short_{idx:02d}_captions.ass", W, H,
                                           words_per_line=wpl, **kw))
    if title:
        lines = _title_lines(title)
        size, top = 96, 250 if framing != "blur" else 230
        items = [{"text": ln, "start": 0.0, "end": min(3.0, dur), "x": W // 2, "y": top + k * int(size * 1.15),
                  "size": size, "align": 8, "color": "&H00FFFFFF" if cap_style != "white" else "&H0000FFFF"}
                 for k, ln in enumerate(lines)]
        subs.append(captions.text_overlay(items, folder / f"short_{idx:02d}_title.ass", W, H))

    if not info["has_video"]:
        framing = "audio"
    if framing == "crop":
        chain = (f"[0:v]fps={FPS},crop='min(iw,ih*9/16)':'min(ih,iw*16/9)',scale={W}:{H}:flags=bicubic,"
                 f"setsar=1[v0]")
    elif framing == "blur":
        chain = (f"[0:v]fps={FPS},split[a][b];"
                 f"[a]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,boxblur=12:2,"
                 f"eq=brightness=-0.10:saturation=1.2,scale={W}:{H}[bg];"
                 f"[b]scale={W}:{H}:force_original_aspect_ratio=decrease:force_divisible_by=2[fg];"
                 f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1[v0]")
    elif framing == "zoom":
        frames = max(1, int(dur * FPS))
        chain = (f"[0:v]fps={FPS},crop='min(iw,ih*9/16)':'min(ih,iw*16/9)',scale={W}:{H}:flags=bicubic,"
                 f"zoompan=z='1+0.16*on/{frames}':x='(iw-iw/zoom)/2':y='(ih-ih/zoom)/2':d=1:s={W}x{H}:fps={FPS},"
                 f"setsar=1[v0]")
    else:  # audio-only upload: a waveform on a dark background
        chain = (f"color=c=0x141428:s={W}x{H}:r={FPS}:d={dur:.3f}[bg];"
                 f"[0:a]asplit[ain][aw];[aw]showwaves=s={W}x500:mode=cline:rate={FPS}:colors=0xFFD400,"
                 f"format=rgba[wv];[bg][wv]overlay=0:{(H - 500) // 2}:shortest=1,setsar=1[v0]")
    last = "v0"
    for k, s in enumerate(subs):
        chain += f";[{last}]ass='{_esc_path(s)}'[v{k + 1}]"
        last = f"v{k + 1}"
    fade_out = max(0.0, dur - 0.25)
    a_in = "[ain]" if framing == "audio" else "[0:a]"
    chain += f";{a_in}afade=t=in:d=0.05,afade=t=out:st={fade_out:.3f}:d=0.25[aout]"
    ffmpeg.run(["-ss", f"{m['start']:.3f}", "-t", f"{dur:.3f}", "-i", src, "-filter_complex", chain,
                "-map", f"[{last}]", "-map", "[aout]", "-t", f"{dur:.3f}", "-r", FPS,
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-movflags", "+faststart", out])
    return out
