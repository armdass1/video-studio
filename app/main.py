"""Web server: serves the page, accepts jobs and uploads, and serves finished files."""
import re
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config, features, jobs

FEATURES = features.load()
UPLOAD_EXT = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi", ".mp3", ".wav", ".m4a"}
MAX_UPLOAD = 4 * 1024 ** 3


@asynccontextmanager
async def lifespan(_app):
    jobs.init_db()
    yield


app = FastAPI(title="Video Studio", lifespan=lifespan)


@app.get("/api/features")
def list_features():
    return {"ai": config.ai_status(),
            "features": [{"id": k, "name": m.NAME, "description": m.DESCRIPTION, "params": m.PARAMS}
                         for k, m in FEATURES.items()]}


class JobIn(BaseModel):
    feature: str
    params: dict = {}


def _validate(spec: list[dict], raw: dict) -> dict:
    clean = {}
    for p in spec:
        name, kind = p["name"], p["type"]
        val = raw.get(name, p.get("default"))
        if val in (None, "") and kind != "checkbox":
            if p.get("required"):
                raise HTTPException(422, f"Please fill in “{p['label']}”.")
            clean[name] = p.get("default")
            continue
        if kind == "number":
            try:
                val = float(val)
            except (TypeError, ValueError):
                raise HTTPException(422, f"“{p['label']}” must be a number.")
            lo, hi = p.get("min"), p.get("max")
            if (lo is not None and val < lo) or (hi is not None and val > hi):
                raise HTTPException(422, f"“{p['label']}” must be between {lo} and {hi}.")
            val = int(val) if float(val).is_integer() else val
        elif kind == "checkbox":
            val = bool(val) and str(val).lower() not in ("false", "0", "off")
        elif kind == "select":
            opts = [o["value"] if isinstance(o, dict) else o for o in p["options"]]
            match = [o for o in opts if str(o) == str(val)]
            if not match:
                raise HTTPException(422, f"“{p['label']}” has an unknown choice.")
            val = match[0]
        elif kind == "file":
            if not re.fullmatch(r"[0-9a-f]{32}\.[a-z0-9]{2,4}", str(val)) or not (config.UPLOADS_DIR / val).exists():
                raise HTTPException(422, f"“{p['label']}”: please upload the file again.")
            val = str(config.UPLOADS_DIR / val)
        else:
            val = str(val).strip()[: p.get("max_length", 2000)]
            if kind == "url" and not re.match(r"^https?://", val):
                raise HTTPException(422, f"“{p['label']}” must be a web link starting with http.")
        clean[name] = val
    return clean


@app.post("/api/jobs")
def create_job(body: JobIn):
    mod = FEATURES.get(body.feature)
    if not mod:
        raise HTTPException(404, "Unknown feature")
    params = _validate(mod.PARAMS, body.params)
    job_id = jobs.submit(body.feature, params, mod.run)
    return jobs.get(job_id)


@app.post("/api/estimate")
def estimate(body: JobIn):
    """Price estimate shown before making a video. Features may define estimate(params) -> str."""
    mod = FEATURES.get(body.feature)
    if not mod or not hasattr(mod, "estimate"):
        return {"text": ""}
    try:
        params = _validate([p for p in mod.PARAMS if p["type"] != "file"],
                           {**body.params, **{p["name"]: None for p in mod.PARAMS if p["type"] == "file"}})
        return {"text": mod.estimate(params)}
    except (HTTPException, ValueError):
        return {"text": ""}


@app.get("/api/jobs")
def all_jobs():
    return jobs.list_jobs()


@app.get("/api/jobs/{job_id}")
def one_job(job_id: str):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return job


@app.post("/api/upload")
def upload(file: UploadFile):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in UPLOAD_EXT:
        raise HTTPException(415, "Please upload a video or audio file (mp4, mov, mkv, webm, mp3, wav…).")
    name = f"{uuid.uuid4().hex}{ext}"
    dest = config.UPLOADS_DIR / name
    size = 0
    with dest.open("wb") as fh:
        while chunk := file.file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD:
                fh.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(413, "That file is too large (limit 4 GB).")
            fh.write(chunk)
    return {"upload_id": name, "size": size}


@app.get("/media/{path:path}")
def media(path: str):
    target = (config.DATA_DIR / path).resolve()
    if not target.is_file() or config.DATA_DIR not in target.parents or target == config.DB_PATH:
        raise HTTPException(404, "Not found")
    return FileResponse(target)


app.mount("/", StaticFiles(directory=config.ROOT / "web", html=True), name="web")
