"""Settings, read from environment variables or a .env file. Nothing is hardcoded."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, val = line.split("=", 1)
            os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


_load_dotenv()

DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data")).resolve()
JOBS_DIR = DATA_DIR / "jobs"
UPLOADS_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "studio.db"
for _d in (DATA_DIR, JOBS_DIR, UPLOADS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Optional AI providers. Each feature falls back to free local mode when a key is missing.
# OpenRouter (recommended): one key for AI video (Seedance, Veo, Wan) and for script writing (Claude).
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_TEXT_MODEL = os.environ.get("OPENROUTER_TEXT_MODEL", "anthropic/claude-sonnet-5.5")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")
FAL_KEY = os.environ.get("FAL_KEY", "")
FAL_VIDEO_MODEL = os.environ.get("FAL_VIDEO_MODEL", "fal-ai/kling-video/v2.1/standard/text-to-video")
ELEVENLABS_API_KEY = os.environ.get("ELEVENLABS_API_KEY", "")
ELEVENLABS_VOICE_ID = os.environ.get("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")

WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "base")
WORKERS = int(os.environ.get("WORKERS", "2"))
FONT_PATH = os.environ.get("FONT_PATH", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")


def ai_status() -> dict:
    return {"llm": bool(OPENROUTER_API_KEY or ANTHROPIC_API_KEY), "video": bool(OPENROUTER_API_KEY or FAL_KEY),
            "voice": bool(ELEVENLABS_API_KEY)}
