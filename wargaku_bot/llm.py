"""Klien LLM pembangkit jawaban. Model tidak dikunci di kode: pilih lewat .env.

- openai    : API kompatibel OpenAI (OpenAI, Gemini endpoint OpenAI-compatible, Groq, Ollama, vLLM, dll.)
- anthropic : API Anthropic Messages
- fake      : hanya untuk uji perangkat lunak
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass

import httpx


class LLMError(RuntimeError):
    """Kesalahan pemanggilan LLM (pesan aman, tidak memuat kunci API)."""


@dataclass
class LLMResult:
    text: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


RETRY_STATUS = {429, 500, 502, 503, 504}


def _post_with_retry(client: httpx.Client, url: str, headers: dict, payload: dict, attempts: int = 3) -> dict:
    last = ""
    for i in range(attempts):
        try:
            r = client.post(url, headers=headers, json=payload)
        except httpx.HTTPError as exc:
            last = f"{type(exc).__name__}"
        else:
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}: {r.text[:200]}"
            if r.status_code not in RETRY_STATUS:
                break
        time.sleep(1.5 * (i + 1))
    raise LLMError(f"Pemanggilan LLM gagal ({last})")


class OpenAICompatLLM:
    def __init__(self, model: str, api_key: str, base_url: str, temperature: float,
                 max_tokens: int, timeout: float, token_param: str = "max_tokens",
                 send_temperature: bool = True) -> None:
        if not model:
            raise LLMError("LLM_MODEL belum diisi pada .env")
        self.model, self.api_key = model, api_key
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.temperature, self.max_tokens = temperature, max_tokens
        self.token_param, self.send_temperature = token_param, send_temperature
        self.client = httpx.Client(timeout=timeout)

    def generate(self, system: str, user: str) -> LLMResult:
        payload = {"model": self.model,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                   self.token_param: self.max_tokens}
        if self.send_temperature:
            payload["temperature"] = self.temperature
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = _post_with_retry(self.client, self.url, headers, payload)
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("Format respons LLM tidak dikenali") from exc
        usage = data.get("usage") or {}
        return LLMResult(text, data.get("model", self.model), usage.get("prompt_tokens"), usage.get("completion_tokens"))


class AnthropicLLM:
    URL = "https://api.anthropic.com/v1/messages"

    def __init__(self, model: str, api_key: str, temperature: float, max_tokens: int,
                 timeout: float, send_temperature: bool = True) -> None:
        if not model:
            raise LLMError("LLM_MODEL belum diisi pada .env")
        if not api_key:
            raise LLMError("LLM_API_KEY belum diisi pada .env")
        self.model, self.api_key = model, api_key
        self.temperature, self.max_tokens, self.send_temperature = temperature, max_tokens, send_temperature
        self.client = httpx.Client(timeout=timeout)

    def generate(self, system: str, user: str) -> LLMResult:
        payload = {"model": self.model, "max_tokens": self.max_tokens, "system": system,
                   "messages": [{"role": "user", "content": user}]}
        if self.send_temperature:
            payload["temperature"] = self.temperature
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
        data = _post_with_retry(self.client, self.URL, headers, payload)
        try:
            text = "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
        except (KeyError, TypeError) as exc:
            raise LLMError("Format respons LLM tidak dikenali") from exc
        usage = data.get("usage") or {}
        return LLMResult(text, data.get("model", self.model), usage.get("input_tokens"), usage.get("output_tokens"))


class FakeLLM:
    """LLM palsu deterministik untuk uji: menjawab dengan baris pertama konteks [1]."""

    model = "fake-llm"

    def generate(self, system: str, user: str) -> LLMResult:
        m = re.search(r"\[1\][^\n]*\n(.+)", user)
        if "KONTEKS KOSONG" in user or not m:
            return LLMResult("STATUS: TOLAK\nJAWABAN: Maaf, informasinya tidak tersedia.\nSUMBER:", self.model)
        first = m.group(1).strip().split("\n")[0][:200]
        return LLMResult(f"STATUS: JAWAB\nJAWABAN: {first}\nSUMBER: 1", self.model)


def make_llm(settings):
    p = settings.llm_provider
    if p == "openai":
        return OpenAICompatLLM(settings.llm_model, settings.llm_api_key, settings.llm_base_url,
                               settings.llm_temperature, settings.llm_max_tokens, settings.llm_timeout,
                               settings.llm_token_param, settings.llm_send_temperature)
    if p == "anthropic":
        return AnthropicLLM(settings.llm_model, settings.llm_api_key, settings.llm_temperature,
                            settings.llm_max_tokens, settings.llm_timeout, settings.llm_send_temperature)
    if p == "fake":
        return FakeLLM()
    raise ValueError(f"LLM_PROVIDER tidak dikenal: {p}")
