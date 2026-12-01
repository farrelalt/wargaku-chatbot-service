"""Penghitung token untuk pemotongan dokumen (chunking)."""
from __future__ import annotations

import re
from typing import Protocol


class Tokenizer(Protocol):
    def encode(self, text: str) -> list: ...
    def decode(self, ids: list) -> str: ...
    def count(self, text: str) -> int: ...


class WhitespaceTokenizer:
    """Satu kata = satu token. Dipakai untuk uji tanpa mengunduh model."""

    _re = re.compile(r"\S+")

    def encode(self, text: str) -> list[str]:
        return self._re.findall(text)

    def decode(self, ids: list) -> str:
        return " ".join(ids)

    def count(self, text: str) -> int:
        return len(self._re.findall(text))


class HFTokenizer:
    """Tokenizer asli model embedding (XLM-RoBERTa untuk BAAI/bge-m3)."""

    def __init__(self, model_name: str) -> None:
        from transformers import AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(model_name)

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text, add_special_tokens=False, truncation=False)

    def decode(self, ids: list) -> str:
        return self._tok.decode(ids, skip_special_tokens=True)

    def count(self, text: str) -> int:
        return len(self.encode(text))
