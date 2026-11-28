# Architecture (read this before changing code)

Python 3.11+, FastAPI, FFmpeg. Run tests with `.venv/bin/python -m pytest -q tests/<file>`.

```
app/config.py        settings from env/.env (DATA_DIR, optional API keys, FONT_PATH, WHISPER_MODEL)
app/jobs.py          SQLite job queue on a thread pool; Job(dir, progress())
app/main.py          HTTP API: GET /api/features, POST /api/jobs, GET /api/jobs[/id], POST /api/upload, GET /media/...
app/core/ffmpeg.py   run(args), probe/duration/video_size/has_audio, FrameWriter (pipe PIL/numpy frames -> mp4),
                     mux(video, audio, out), concat(clips, out), thumbnail, burn_subtitles(video, ass, out),
                     normalize(src, out, w, h, fps, volume) -> exact size/fps H.264+AAC (use before concat)
app/core/audio.py    numpy audio @ SR=44100 mono float32: tone(freq, secs, kind=pluck|bell|pad|bass), freq("C4"),
                     noise(secs, white|pink|brown), lowpass, place(track, clip, at), fit, fade, normalize,
                     write_wav, read_wav(any file via ffmpeg)
app/core/tts.py      speak(text, out_wav, voice=narrator|kid|woman|man|old) (ElevenLabs if key else espeak-ng),
                     sing_note(word, hz, secs, out_wav)
app/core/llm.py      available(), ask(prompt, system), ask_json(prompt, system) -> None when no key/failure
                     (Claude via OpenRouter when OPENROUTER_API_KEY is set)
app/core/ai.py       AI video through OpenRouter: quality_param(kind), plan(kind, quality, seconds) -> Plan|None
                     (None = free), require(plan), estimate_text(plan), generate(plan, prompt, out, job,
                     clip_seconds, aspect, progress_span) -> (path, cost_usd); raises AIError (a ValueError).
                     kind: "kids" | "footage" | "ambient". Plan.clips = list of clip lengths to generate.
app/core/transcribe.py words(media_path) -> [{word,start,end}] speech/singing timings (faster-whisper)
app/core/captions.py word_captions(words=[{word,start,end}], out_ass, w, h, ...), text_overlay(items, out_ass, w, h)
app/core/safety.py   clean_idea(text), check_kids(text) -> raises ValueError with a friendly message
app/features/<id>.py one module per feature (contract in app/features/__init__.py docstring)
web/                 static page; builds each form automatically from the feature's PARAMS - no web changes needed
tests/conftest.py    `job` fixture (FakeJob in a temp dir), assert_video(path, min_seconds, max_seconds, size, audio),
                     `fake_ai` fixture: pretends an OpenRouter key is set and makes ai.generate return a local
                     test clip (no cost); returns the list of calls [{plan, prompt, seconds, aspect}]
```

## Rules for feature code
- Free local mode must always work with no API keys. AI video is chosen by the user with the "quality" field
  (free / draft / good / best). When a paid level is chosen, do not silently fall back to free: let AIError
  reach the user. Text AI (llm) stays optional with a local fallback.
- Bad input -> `raise ValueError("plain-English message")`; it is shown to the user.
- Put every file in `job.dir`. Call `job.progress(fraction, message)` at each stage, with a friendly message.
- Output vertical 9:16 MP4 (H.264 + AAC) with sound. Return a thumbnail image too (`ffmpeg.thumbnail`).
- Write our own prompts, styles and art. Never copy another product's text, characters or branding, and never
  use copyrighted songs or characters.
- Keep local renders fast: 720x1280 at 24-30 fps unless stated; numpy for per-pixel work, Pillow for shapes.
  Rendering 10 s of video should take well under a minute.
- Do not edit app/core/*, app/main.py, app/jobs.py, app/config.py, web/* or tests/conftest.py. If you need a
  change there, describe it in your final report instead. Private helpers go in app/features/_<name>.py.
- Every shell command: wrap in `timeout <secs>` and close input with `</dev/null`.
