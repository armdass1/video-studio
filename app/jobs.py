"""A tiny job queue: jobs are stored in SQLite and run on a thread pool."""
import json
import sqlite3
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import config

_lock = threading.Lock()
_pool = ThreadPoolExecutor(max_workers=config.WORKERS)


def _db() -> sqlite3.Connection:
    con = sqlite3.connect(config.DB_PATH, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con


def init_db() -> None:
    with _lock, _db() as con:
        con.execute(
            """create table if not exists jobs (
                id text primary key, feature text not null, params text not null,
                status text not null, progress real not null default 0, message text,
                outputs text not null default '[]', error text,
                created real not null, updated real not null)"""
        )
        # Jobs that were running when the server stopped can never finish: mark them failed.
        con.execute("update jobs set status='failed', error='Server restarted while this job was running' "
                    "where status in ('queued','running')")


def _row(r: sqlite3.Row) -> dict:
    d = dict(r)
    d["params"] = json.loads(d["params"])
    d["outputs"] = json.loads(d["outputs"])
    return d


def update(job_id: str, **fields) -> None:
    if "outputs" in fields:
        fields["outputs"] = json.dumps(fields["outputs"])
    fields["updated"] = time.time()
    cols = ", ".join(f"{k}=?" for k in fields)
    with _lock, _db() as con:
        con.execute(f"update jobs set {cols} where id=?", (*fields.values(), job_id))


def get(job_id: str) -> dict | None:
    with _db() as con:
        r = con.execute("select * from jobs where id=?", (job_id,)).fetchone()
    return _row(r) if r else None


def list_jobs(limit: int = 50) -> list[dict]:
    with _db() as con:
        rows = con.execute("select * from jobs order by created desc limit ?", (limit,)).fetchall()
    return [_row(r) for r in rows]


def job_dir(job_id: str) -> Path:
    d = config.JOBS_DIR / job_id
    d.mkdir(parents=True, exist_ok=True)
    return d


class Job:
    """Handed to a feature's run(): where to write files, and how to report progress."""

    def __init__(self, job_id: str):
        self.id = job_id
        self.dir = job_dir(job_id)
        # Files worth keeping even if the job fails later, e.g. AI clips that were already paid for.
        self.partial: list[dict] = []

    def keep(self, path, label: str, kind: str = "video") -> None:
        self.partial.append({"path": str(path), "kind": kind, "label": label})

    def progress(self, fraction: float, message: str = "") -> None:
        update(self.id, progress=max(0.0, min(1.0, fraction)), message=message)


def submit(feature: str, params: dict, runner) -> str:
    job_id = uuid.uuid4().hex[:12]
    now = time.time()
    with _lock, _db() as con:
        con.execute("insert into jobs (id, feature, params, status, created, updated) values (?,?,?,?,?,?)",
                    (job_id, feature, json.dumps(params), "queued", now, now))
    _pool.submit(_run, job_id, params, runner)
    return job_id


def _run(job_id: str, params: dict, runner) -> None:
    job = Job(job_id)
    update(job_id, status="running", message="Starting")
    try:
        outputs = runner(job, params)
        rel = [{**o, "path": str(Path(o["path"]).relative_to(config.DATA_DIR))} for o in outputs]
        update(job_id, status="done", progress=1.0, message="Finished", outputs=rel)
    except Exception as exc:  # report any failure to the user instead of crashing the worker
        (job.dir / "error.log").write_text(traceback.format_exc())
        # ValueError messages are written for people; anything else is a bug: show a short reason and the log path.
        if isinstance(exc, ValueError):
            error = str(exc)
        else:
            reason = " ".join(str(exc).split())[-300:]
            error = (f"Something went wrong while making this video ({type(exc).__name__}: {reason}). "
                     f"Full details: data/jobs/{job_id}/error.log")
        kept = [p for p in job.partial if Path(p["path"]).exists()]
        if kept:
            error += " Any AI clips already paid for are kept below."
        rel = [{**o, "path": str(Path(o["path"]).relative_to(config.DATA_DIR))} for o in kept]
        update(job_id, status="failed", error=error, message="Failed", outputs=rel)
