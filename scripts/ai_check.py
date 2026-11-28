"""Check the OpenRouter key works, spending as little as possible (about $0.13 + a fraction of a cent).

    .venv/bin/python scripts/ai_check.py            # or, with Docker:  docker compose run --rm studio python scripts/ai_check.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import config  # noqa: E402
from app.core import ai, ffmpeg, llm  # noqa: E402

if not config.OPENROUTER_API_KEY:
    sys.exit("No OPENROUTER_API_KEY found in .env - add it first (see README, 'AI quality').")

print("1/2 Text (Claude via OpenRouter)...", flush=True)
reply = llm.ask("Reply with exactly the words: video studio ready", max_tokens=20)
print("   ", repr(reply) if reply else "FAILED - check the key, credits and OPENROUTER_TEXT_MODEL")

print("2/2 Video (Seedance 2.0 Mini, 480p, 4 s - about $0.13)...", flush=True)
plan = ai.Plan("bytedance/seedance-2.0-mini", "480p", [4], ai.clip_cost("bytedance/seedance-2.0-mini", "480p", 4))
out = config.DATA_DIR / "ai_check.mp4"
t0 = time.time()
try:
    path, cost = ai.generate(plan, "A yellow rubber duck bobbing in a bath full of bubbles, soft light, gentle "
                                   "splashing sounds. Vertical video, no text.", out)
except ai.AIError as e:
    sys.exit(f"    FAILED: {e}")
w, h = ffmpeg.video_size(path)
print(f"    OK in {time.time() - t0:.0f}s: {path} ({w}x{h}, {ffmpeg.duration(path):.1f}s, "
      f"audio={'yes' if ffmpeg.has_audio(path) else 'no'}, cost ${cost:.3f})")
