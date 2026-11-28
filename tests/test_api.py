import time

from fastapi.testclient import TestClient

from app import config
from app.main import app


def client():
    return TestClient(app)


def test_features_listed():
    with client() as c:
        data = c.get("/api/features").json()
    ids = [f["id"] for f in data["features"]]
    assert ids == ["shorts", "nursery", "cartoon", "found_footage", "ambient"]
    assert set(data["ai"]) == {"llm", "video", "voice"}
    for f in data["features"]:
        assert f["name"] and f["description"] and f["params"]


def test_validation_errors():
    with client() as c:
        assert c.post("/api/jobs", json={"feature": "nope", "params": {}}).status_code == 404
        r = c.post("/api/jobs", json={"feature": "cartoon", "params": {"idea": "", "duration": 5}})
        assert r.status_code == 422 and "fill in" in r.json()["detail"]
        r = c.post("/api/jobs", json={"feature": "cartoon", "params": {"idea": "a duck", "duration": 7}})
        assert r.status_code == 422 and "unknown choice" in r.json()["detail"]
        r = c.post("/api/jobs", json={"feature": "shorts", "params": {"url": "ftp://x", "clips": 3}})
        assert r.status_code == 422
        r = c.post("/api/jobs", json={"feature": "shorts", "params": {"upload": "../../etc/passwd"}})
        assert r.status_code == 422


def test_upload_rules_and_media_safety():
    with client() as c:
        assert c.post("/api/upload", files={"file": ("x.exe", b"MZ")}).status_code == 415
        r = c.post("/api/upload", files={"file": ("clip.mp4", b"\x00" * 100)})
        assert r.status_code == 200 and r.json()["upload_id"].endswith(".mp4")
        assert c.get("/media/studio.db").status_code == 404
        assert c.get("/media/../app/config.py").status_code == 404
        assert c.get("/media/%2e%2e/app/config.py").status_code == 404


def test_job_runs_end_to_end():
    with client() as c:
        r = c.post("/api/jobs", json={"feature": "ambient", "params": {"scene": "rain-window", "length": 30}})
        assert r.status_code == 200, r.text
        job_id = r.json()["id"]
        for _ in range(300):
            job = c.get(f"/api/jobs/{job_id}").json()
            if job["status"] in ("done", "failed"):
                break
            time.sleep(1)
        assert job["status"] == "done", job.get("error")
        video = next(o for o in job["outputs"] if o["kind"] == "video")
        r = c.get("/media/" + video["path"])
        assert r.status_code == 200 and len(r.content) > 10_000
        assert (config.DATA_DIR / video["path"]).exists()
