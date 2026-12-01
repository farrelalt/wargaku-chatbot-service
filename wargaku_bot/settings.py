"""Pengaturan layanan, dibaca dari environment variable / berkas .env."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


def load_dotenv(path: str | Path = ".env") -> None:
    """Muat berkas .env sederhana (KEY=VALUE) tanpa menimpa variabel yang sudah ada."""
    p = Path(path)
    if not p.exists():
        return
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _bool(value: str | None, default: bool) -> bool:
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "ya", "on"}


def _float_or_none(value: str | None) -> Optional[float]:
    if value is None or value.strip() == "":
        return None
    return float(value)


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    # embedding
    embedder: str  # "bge-m3" | "fake"
    embedding_model: str
    embedding_device: str
    embedding_fp16: bool
    embedding_max_length: int
    # LLM pembangkit jawaban
    llm_provider: str  # "openai" (kompatibel OpenAI) | "anthropic" | "fake"
    llm_model: str
    llm_api_key: str
    llm_base_url: str
    llm_temperature: float
    llm_max_tokens: int
    llm_timeout: float
    llm_token_param: str  # "max_tokens" | "max_completion_tokens"
    llm_send_temperature: bool
    # layanan
    internal_api_key: str
    default_config: str
    refusal_min_score: dict  # ambang kemiripan per metode: {"dense": x, "sparse": y, "multivec": z}
    allow_config_override: bool
    max_question_chars: int
    ocr_lang: str
    ocr_mode: str  # "scanned" | "hybrid"

    @property
    def corpus_dir(self) -> Path:
        return self.data_dir / "corpus"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def log_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def eval_dir(self) -> Path:
        return self.data_dir / "eval"

    @classmethod
    def from_env(cls, env_file: str | Path = ".env") -> "Settings":
        load_dotenv(env_file)
        e = os.environ.get
        return cls(
            data_dir=Path(e("BOT_DATA_DIR", "data")),
            embedder=e("EMBEDDER", "bge-m3"),
            embedding_model=e("EMBEDDING_MODEL", "BAAI/bge-m3"),
            embedding_device=e("EMBEDDING_DEVICE", "cpu"),
            embedding_fp16=_bool(e("EMBEDDING_FP16"), False),
            embedding_max_length=int(e("EMBEDDING_MAX_LENGTH", "1024")),
            llm_provider=e("LLM_PROVIDER", "openai"),
            llm_model=e("LLM_MODEL", ""),
            llm_api_key=e("LLM_API_KEY", ""),
            llm_base_url=e("LLM_BASE_URL", "https://api.openai.com/v1"),
            llm_temperature=float(e("LLM_TEMPERATURE", "0")),
            llm_max_tokens=int(e("LLM_MAX_TOKENS", "700")),
            llm_timeout=float(e("LLM_TIMEOUT", "60")),
            llm_token_param=e("LLM_TOKEN_PARAM", "max_tokens"),
            llm_send_temperature=_bool(e("LLM_SEND_TEMPERATURE"), True),
            internal_api_key=e("INTERNAL_API_KEY", ""),
            default_config=e("DEFAULT_CONFIG", "K1"),
            refusal_min_score={
                m: v for m, v in (
                    ("dense", _float_or_none(e("REFUSAL_MIN_SCORE_DENSE"))),
                    ("sparse", _float_or_none(e("REFUSAL_MIN_SCORE_SPARSE"))),
                    ("multivec", _float_or_none(e("REFUSAL_MIN_SCORE_MULTIVEC"))),
                ) if v is not None
            },
            allow_config_override=_bool(e("ALLOW_CONFIG_OVERRIDE"), False),
            max_question_chars=int(e("MAX_QUESTION_CHARS", "500")),
            ocr_lang=e("OCR_LANG", "ind+eng"),
            ocr_mode=e("OCR_MODE", "scanned"),
        )
