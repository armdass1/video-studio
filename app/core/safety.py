"""Keep kids' content gentle: reject ideas with clearly unsuitable words before making anything."""
import re

_BLOCK = {"blood", "gore", "kill", "killing", "murder", "gun", "guns", "knife", "weapon", "dead", "death", "die",
          "horror", "scary", "zombie", "demon", "drugs", "drug", "beer", "alcohol", "cigarette", "smoking", "sexy",
          "naked", "nude", "violence", "violent", "fight", "fighting", "war", "bomb", "suicide", "torture"}


def check_kids(text: str) -> None:
    """Raise ValueError (shown to the user) if the idea is not suitable for toddlers."""
    words = set(re.findall(r"[a-z]+", text.lower()))
    bad = sorted(words & _BLOCK)
    if bad:
        raise ValueError(f"This idea isn't suitable for a kids' video (found: {', '.join(bad)}). "
                         "Please describe something gentle and friendly.")


def clean_idea(text: str, max_len: int = 500) -> str:
    text = re.sub(r"[\x00-\x1f\x7f]+", " ", str(text or ""))
    text = " ".join(text.split())
    if len(text) < 3:
        raise ValueError("Please describe your idea in a few words first.")
    return text[:max_len]
