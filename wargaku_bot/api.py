"""API HTTP internal untuk dipanggil oleh backend WargaKu (Laravel). Tidak untuk diakses langsung browser."""
from __future__ import annotations

import hmac
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from .configs import CONFIGS, get_config
from .llm import LLMError
from .settings import Settings

log = logging.getLogger("wargaku_bot")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    session_id: str | None = Field(default=None, max_length=200)
    config: str | None = Field(default=None, max_length=10)


class SourceOut(BaseModel):
    title: str
    url: str
    aplikasi: str


class AskResponse(BaseModel):
    request_id: str
    answer: str
    refused: bool
    sources: list[SourceOut]
    config: str
    latency_s: float
    notice: str | None = None


def create_app(pipeline=None, settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    holder = {"pipeline": pipeline}

    def get_pipeline():
        if holder["pipeline"] is None:
            from .pipeline import build_pipeline

            holder["pipeline"] = build_pipeline(settings)
        return holder["pipeline"]

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not settings.internal_api_key:
            log.warning("INTERNAL_API_KEY kosong: API tidak terproteksi. Isi sebelum dipakai di luar mesin lokal.")
        if holder["pipeline"] is None and settings.embedder != "fake":
            try:  # pemanasan: muat model embedding dan indeks konfigurasi bawaan
                get_pipeline().store_for(get_config(settings.default_config))
            except Exception as exc:  # layanan tetap hidup; kesalahan muncul saat permintaan
                log.error("Pemanasan gagal: %s", exc)
        yield

    app = FastAPI(title="WargaKu Chatbot Service", version="1.0.0", lifespan=lifespan,
                  docs_url=None, redoc_url=None, openapi_url=None)

    def check_key(provided: str | None) -> None:
        if settings.internal_api_key and not hmac.compare_digest(provided or "", settings.internal_api_key):
            raise HTTPException(status_code=401, detail="Tidak diizinkan")

    @app.get("/v1/health")
    def health(x_internal_key: str | None = Header(default=None)):
        check_key(x_internal_key)
        p = holder["pipeline"]
        return {"status": "ok", "default_config": settings.default_config, "embedder": settings.embedder,
                "llm_provider": settings.llm_provider, "llm_model": settings.llm_model,
                "configs": sorted(CONFIGS), "loaded_indexes": p.loaded_indexes() if p else {}}

    @app.post("/v1/ask", response_model=AskResponse)
    def ask(req: AskRequest, x_internal_key: str | None = Header(default=None)):
        check_key(x_internal_key)
        question = req.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="Pertanyaan kosong")
        if len(question) > settings.max_question_chars:
            raise HTTPException(status_code=400, detail=f"Pertanyaan maksimal {settings.max_question_chars} karakter")
        config_id = settings.default_config
        if req.config:
            if not settings.allow_config_override:
                raise HTTPException(status_code=400, detail="Pemilihan konfigurasi dinonaktifkan")
            try:
                get_config(req.config)
            except KeyError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            config_id = req.config
        try:
            res = get_pipeline().answer(question, config_id, req.session_id)
        except FileNotFoundError as exc:
            log.error("Indeks belum siap: %s", exc)
            raise HTTPException(status_code=503, detail="Indeks pengetahuan belum siap") from exc
        except LLMError as exc:
            log.error("LLM gagal: %s", exc)
            raise HTTPException(status_code=502, detail="Layanan penjawab sedang bermasalah") from exc
        return AskResponse(request_id=res.request_id, answer=res.answer, refused=res.refused,
                           sources=[SourceOut(**s) for s in res.sources], config=res.config,
                           latency_s=res.latency_s, notice=res.notice)

    return app


def app_factory() -> FastAPI:
    """Titik masuk uvicorn: uvicorn wargaku_bot.api:app_factory --factory"""
    return create_app()
