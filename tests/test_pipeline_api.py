import json

from fastapi.testclient import TestClient

from wargaku_bot.api import create_app
from wargaku_bot.embedders import FakeEmbedder
from wargaku_bot.llm import FakeLLM
from wargaku_bot.logging_f7 import QueryLogger
from wargaku_bot.pipeline import RAGPipeline


def make_pipeline(settings):
    return RAGPipeline(settings, FakeEmbedder(), FakeLLM(), QueryLogger(settings.log_dir / "queries.jsonl"))


def test_answer_has_source_link_and_f7_log(built):
    p = make_pipeline(built)
    for cfg in ("K1", "K2", "K3", "K4", "K5", "K6"):
        r = p.answer("Berapa kuota beasiswa SD 3 juz?", cfg, session_id="abc")
        assert not r.refused and r.config == cfg
        assert r.sources and r.sources[0]["url"] == "https://dispendik.example.go.id/genmas"
        assert len(r.contexts) == 5 or len(r.contexts) == len(p.store_for(__import__("wargaku_bot.configs", fromlist=["x"]).get_config(cfg)))
        assert r.latency_s >= 0
    lines = (built.log_dir / "queries.jsonl").read_text(encoding="utf-8").strip().splitlines()
    rec = json.loads(lines[-1])
    for key in ("question", "contexts", "answer", "config", "latency_s", "ts"):
        assert key in rec
    assert rec["session"] and rec["session"] != "abc"  # session di-hash


def test_pii_removed_before_llm_and_log(built):
    p = make_pipeline(built)
    r = p.answer("NIK saya 3578012345678901 bagaimana daftar antrean?", "K1")
    assert "3578012345678901" not in r.question and r.notice
    assert "3578012345678901" not in (built.log_dir / "queries.jsonl").read_text(encoding="utf-8")


def test_threshold_refusal_skips_llm(built):
    from dataclasses import replace

    s = replace(built, refusal_min_score={"dense": 0.99})
    r = RAGPipeline(s, FakeEmbedder(), FakeLLM()).answer("resep nasi goreng enak", "K1", log=False)
    assert r.refused and r.refused_by == "ambang" and r.sources == []


def test_api_auth_validation_and_ask(built):
    app = create_app(make_pipeline(built), built)
    c = TestClient(app)
    body = {"question": "Kode aktivasi SSW Alfa berapa digit?", "session_id": "s1"}
    assert c.post("/v1/ask", json=body).status_code == 401
    assert c.post("/v1/ask", json=body, headers={"X-Internal-Key": "salah"}).status_code == 401
    ok = c.post("/v1/ask", json=body, headers={"X-Internal-Key": "rahasia"})
    assert ok.status_code == 200
    data = ok.json()
    assert set(data) >= {"answer", "refused", "sources", "config", "latency_s", "request_id"}
    assert data["sources"][0]["url"].startswith("https://sswalfa")
    h = {"X-Internal-Key": "rahasia"}
    assert c.post("/v1/ask", json={"question": "x" * 600}, headers=h).status_code == 400
    assert c.post("/v1/ask", json={"question": "   "}, headers=h).status_code in (400, 422)
    assert c.post("/v1/ask", json={"question": "halo", "config": "K9"}, headers=h).status_code == 400
    assert c.get("/v1/health", headers=h).json()["status"] == "ok"
    assert c.get("/v1/health").status_code == 401


def test_api_index_missing_gives_503(settings):
    app = create_app(make_pipeline(settings), settings)  # indeks belum dibangun
    r = TestClient(app).post("/v1/ask", json={"question": "halo"}, headers={"X-Internal-Key": "rahasia"})
    assert r.status_code == 503
