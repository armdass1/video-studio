import json

import httpx
import pytest

from app import config
from app.core import ai


def test_plans_and_estimates():
    assert ai.plan("kids", "free", 10) is None
    p = ai.plan("kids", "good", 8)
    assert p.model == "bytedance/seedance-2.0-fast" and p.clips == [8]
    assert 0.8 < p.est_usd < 1.2  # 720x1280x24x8/1024 tokens x $0.0000056
    v = ai.plan("ambient", "good", 8)
    assert v.model == "google/veo-3.1-lite" and v.clips == [8] and abs(v.est_usd - 0.40) < 0.01
    long = ai.plan("kids", "good", 30)  # longer than Seedance 2.0 Fast allows in one clip
    assert len(long.clips) == 2 and sum(long.clips) >= 30
    assert ai.plan("kids", "best", 30).clips == [30]  # Seedance 2.5 does 30 s in one go
    assert "$" in ai.estimate_text(p) and "Seedance" in ai.estimate_text(p)
    assert ai.split("google/veo-3.1-lite", 10) == [6, 6]


def test_require_key(monkeypatch):
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "")
    with pytest.raises(ai.AIError, match="OpenRouter key"):
        ai.require(ai.plan("kids", "draft", 5))
    ai.require(None)  # free needs no key


def _mock(monkeypatch, handler):
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(ai.time, "sleep", lambda s: None)
    real = httpx.Client

    def client(*a, **kw):
        kw["transport"] = httpx.MockTransport(handler)
        return real(*a, **kw)
    monkeypatch.setattr(ai.httpx, "Client", client)


def test_generate_happy_path(monkeypatch, tmp_path):
    seen = {"polls": 0}

    def handler(req: httpx.Request):
        assert req.headers["authorization"] == "Bearer k"
        if req.method == "POST" and req.url.path == "/api/v1/videos":
            body = json.loads(req.content)
            assert body["model"] == "bytedance/seedance-2.0-fast" and body["aspect_ratio"] == "9:16"
            assert body["duration"] == 8 and body["resolution"] == "720p" and body["generate_audio"] is True
            return httpx.Response(200, json={"id": "j1", "polling_url": "https://openrouter.ai/api/v1/videos/j1",
                                             "status": "pending"})
        if req.url.path == "/api/v1/videos/j1":
            seen["polls"] += 1
            if seen["polls"] < 3:
                return httpx.Response(200, json={"id": "j1", "status": "in_progress"})
            return httpx.Response(200, json={"id": "j1", "status": "completed", "usage": {"cost": 0.93},
                                             "unsigned_urls": ["https://openrouter.ai/x.mp4"]})
        if req.url.path == "/api/v1/videos/j1/content":
            return httpx.Response(200, content=b"\x00" * 5000)
        return httpx.Response(404)

    _mock(monkeypatch, handler)
    progress = []

    class J:
        def progress(self, f, m=""):
            progress.append((f, m))

    path, cost = ai.generate(ai.plan("kids", "good", 8), "a duck", tmp_path / "o.mp4", job=J())
    assert path.stat().st_size == 5000 and cost == 0.93 and seen["polls"] == 3 and progress


@pytest.mark.parametrize("code,needle", [(402, "out of credits"), (401, "refused the API key"), (400, "error 400")])
def test_generate_http_errors(monkeypatch, tmp_path, code, needle):
    _mock(monkeypatch, lambda req: httpx.Response(code, json={"error": {"message": "nope"}}))
    with pytest.raises(ai.AIError, match=needle):
        ai.generate(ai.plan("kids", "draft", 5), "x", tmp_path / "o.mp4")


def test_generate_failed_job(monkeypatch, tmp_path):
    def handler(req):
        if req.method == "POST":
            return httpx.Response(200, json={"id": "j2", "status": "pending"})
        return httpx.Response(200, json={"id": "j2", "status": "failed", "error": {"message": "content policy"}})
    _mock(monkeypatch, handler)
    with pytest.raises(ai.AIError, match="content policy"):
        ai.generate(ai.plan("footage", "draft", 6), "x", tmp_path / "o.mp4")


def test_estimate_endpoint():
    from fastapi.testclient import TestClient
    from app.main import app
    with TestClient(app) as c:
        r = c.post("/api/estimate", json={"feature": "nope", "params": {}})
        assert r.json() == {"text": ""}
