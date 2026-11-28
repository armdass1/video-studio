"""Feature registry.

Each feature is a module in this package exposing:
    NAME: str            - shown on its tab
    DESCRIPTION: str     - one sentence under the title
    PARAMS: list[dict]   - form fields: {"name", "type", "label", "default", "required", "options", "min", "max", "help"}
                           types: "text" | "textarea" | "url" | "number" | "select" | "checkbox" | "file"
                           ("file" holds an upload id returned by POST /api/upload)
    run(job, params) -> list[dict]
        job.dir: Path for all files; job.progress(fraction 0..1, message) reports progress.
        returns outputs: [{"path": absolute path (str or Path) inside job.dir, "kind": "video"|"image"|"file",
                           "label": str}] - raise ValueError with a friendly message for bad input.
    estimate(params) -> str   (optional) one-line price estimate shown under the form, e.g. via core.ai.estimate_text
"""
import importlib

ORDER = ["shorts", "nursery", "cartoon", "found_footage", "ambient"]


def load() -> dict:
    found = {}
    for key in ORDER:
        try:
            found[key] = importlib.import_module(f"{__name__}.{key}")
        except ModuleNotFoundError as exc:
            if exc.name != f"{__name__}.{key}":
                raise
    return found
