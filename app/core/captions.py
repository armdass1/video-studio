"""Build .ass subtitle files: word-by-word 'karaoke' captions (big, centred, highlighted word)."""
from pathlib import Path


def _ts(t: float) -> str:
    t = max(0.0, t)
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def _esc(text: str) -> str:
    return text.replace("\\", "").replace("{", "(").replace("}", ")").replace("\n", " ")


def word_captions(words: list[dict], out: Path, width: int = 1080, height: int = 1920, words_per_line: int = 3,
                  color: str = "&H0000FFFF", highlight: str = "&H00FFFFFF", font: str = "DejaVu Sans",
                  font_size: int = 0, y_ratio: float = 0.70) -> Path:
    """words: [{"word": str, "start": sec, "end": sec}] relative to the video start.
    Shows `words_per_line` words at a time; the word being spoken is drawn in `highlight` colour, others in `color`.
    Colours are ASS &HAABBGGRR (default yellow text, white current word)."""
    size = font_size or int(height * 0.055)
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{font},{size},{color},{color},&H00000000,&H80000000,1,0,0,0,100,100,0,0,1,{max(3, size // 12)},2,2,60,60,{int(height * (1 - y_ratio))},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = []
    words = [w for w in words if str(w.get("word", "")).strip()]
    for i in range(0, len(words), words_per_line):
        group = words[i:i + words_per_line]
        for j, w in enumerate(group):
            start = w["start"]
            end = group[j + 1]["start"] if j + 1 < len(group) else w["end"]
            if end <= start:
                end = start + 0.05
            parts = [("{\\c" + highlight + "&}" if k == j else "") + _esc(g["word"].strip().upper())
                     + ("{\\c" + color + "&}" if k == j else "") for k, g in enumerate(group)]
            lines.append(f"Dialogue: 0,{_ts(start)},{_ts(end)},Cap,,0,0,0,,{' '.join(parts)}")
    out.write_text(head + "\n".join(lines) + "\n", encoding="utf-8")
    return out


def text_overlay(items: list[dict], out: Path, width: int = 1080, height: int = 1920, font: str = "DejaVu Sans") -> Path:
    """items: [{"text", "start", "end", "x", "y", "size", "align"(1-9), "color"}] - static text such as titles,
    camera labels or timestamps. x/y are pixels; align uses ASS numpad codes (7 = top-left)."""
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: T,{font},40,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,1,0,0,0,100,100,0,0,1,3,1,7,10,10,10,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = []
    for it in items:
        tags = f"{{\\an{it.get('align', 7)}\\pos({int(it['x'])},{int(it['y'])})\\fs{int(it.get('size', 40))}"
        tags += f"\\c{it['color']}&" if it.get("color") else ""
        tags += "}"
        lines.append(f"Dialogue: 0,{_ts(it['start'])},{_ts(it['end'])},T,,0,0,0,,{tags}{_esc(it['text'])}")
    out.write_text(head + "\n".join(lines) + "\n", encoding="utf-8")
    return out
