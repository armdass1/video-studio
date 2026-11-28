"""Optional text AI (Claude), through OpenRouter if OPENROUTER_API_KEY is set, else the Anthropic API.
Every caller must handle None (no key, or the call failed) with a local fallback."""
import json
import re

import httpx

from .. import config


def available() -> bool:
    return bool(config.OPENROUTER_API_KEY or config.ANTHROPIC_API_KEY)


def ask(prompt: str, system: str = "", max_tokens: int = 2000) -> str | None:
    if not available():
        return None
    if config.OPENROUTER_API_KEY:
        return _openrouter(prompt, system, max_tokens)
    try:
        r = httpx.post("https://api.anthropic.com/v1/messages",
                       headers={"x-api-key": config.ANTHROPIC_API_KEY, "anthropic-version": "2023-06-01"},
                       json={"model": config.ANTHROPIC_MODEL, "max_tokens": max_tokens, "system": system,
                             "messages": [{"role": "user", "content": prompt}]}, timeout=120)
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json().get("content", []))
    except Exception:
        return None


def _openrouter(prompt: str, system: str, max_tokens: int) -> str | None:
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    try:
        r = httpx.post("https://openrouter.ai/api/v1/chat/completions",
                       headers={"Authorization": f"Bearer {config.OPENROUTER_API_KEY}", "X-Title": "Video Studio"},
                       json={"model": config.OPENROUTER_TEXT_MODEL, "max_tokens": max_tokens, "messages": messages},
                       timeout=120)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"] or None
    except Exception:
        return None


def ask_json(prompt: str, system: str = "", max_tokens: int = 2000):
    """Ask for JSON; returns parsed data or None."""
    text = ask(prompt + "\n\nReply with JSON only, no prose.", system, max_tokens)
    if not text:
        return None
    m = re.search(r"(\{.*\}|\[.*\])", text, re.S)
    try:
        return json.loads(m.group(1)) if m else None
    except json.JSONDecodeError:
        return None
