"""Model embedding: M3-Embedding (BAAI/bge-m3) dengan keluaran dense, sparse, dan multi-vector.

`FakeEmbedder` hanya untuk uji otomatis dan uji asap tanpa mengunduh model; jangan dipakai
untuk penelitian.
"""
from __future__ import annotations

import hashlib
import re
import threading
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class Encoded:
    dense: np.ndarray  # (N, D) float32, ternormalisasi L2
    sparse: list  # list[dict[str, float]] bobot leksikal per teks
    colbert: list  # list[np.ndarray (L_i, D2) float32], ternormalisasi


class Embedder(Protocol):
    name: str

    def encode(self, texts: list[str], batch_size: int = 12) -> Encoded: ...


def _l2(x: np.ndarray, axis: int = -1) -> np.ndarray:
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(n, 1e-12)


class BGEM3Embedder:
    """Pembungkus FlagEmbedding.BGEM3FlagModel (dense + sparse + colbert dari satu model)."""

    def __init__(self, model_name: str = "BAAI/bge-m3", device: str = "cpu",
                 fp16: bool = False, max_length: int = 1024) -> None:
        try:
            from FlagEmbedding import BGEM3FlagModel
        except ImportError as exc:  # pesan yang jelas bagi pengguna
            raise RuntimeError(
                "FlagEmbedding belum terpasang. Jalankan: pip install -r requirements-ml.txt"
            ) from exc
        try:  # FlagEmbedding >= 1.3
            self.model = BGEM3FlagModel(model_name, use_fp16=fp16, devices=device)
        except TypeError:  # versi lebih lama
            self.model = BGEM3FlagModel(model_name, use_fp16=fp16, device=device)
        self.name = model_name
        self.max_length = max_length
        self._lock = threading.Lock()

    def encode(self, texts: list[str], batch_size: int = 12) -> Encoded:
        with self._lock:
            out = self.model.encode(
                texts, batch_size=batch_size, max_length=self.max_length,
                return_dense=True, return_sparse=True, return_colbert_vecs=True,
            )
        dense = _l2(np.asarray(out["dense_vecs"], dtype=np.float32))
        sparse = [{str(k): float(v) for k, v in d.items()} for d in out["lexical_weights"]]
        colbert = [_l2(np.asarray(v, dtype=np.float32)) for v in out["colbert_vecs"]]
        return Encoded(dense, sparse, colbert)


_WORD = re.compile(r"\w+", re.UNICODE)


class FakeEmbedder:
    """Embedding leksikal deterministik (hash kata). HANYA untuk uji perangkat lunak."""

    name = "fake-hash-embedder"

    def __init__(self, dim: int = 256, colbert_dim: int = 32) -> None:
        self.dim, self.cdim = dim, colbert_dim

    @staticmethod
    def _h(token: str, salt: str = "") -> int:
        return int(hashlib.md5((salt + token).encode()).hexdigest(), 16)

    def _words(self, text: str) -> list[str]:
        return [w.lower() for w in _WORD.findall(text)]

    def _token_vec(self, token: str) -> np.ndarray:
        seed = self._h(token, "c") % (2**32)
        v = np.random.default_rng(seed).normal(size=self.cdim).astype(np.float32)
        return v / np.linalg.norm(v)

    def encode(self, texts: list[str], batch_size: int = 12) -> Encoded:
        dense = np.zeros((len(texts), self.dim), dtype=np.float32)
        sparse, colbert = [], []
        for i, t in enumerate(texts):
            words = self._words(t)
            for w in words:
                idx = self._h(w) % self.dim
                sign = 1.0 if self._h(w, "s") % 2 == 0 else -1.0
                dense[i, idx] += sign
            counts: dict[str, float] = {}
            for w in words:
                counts[w] = counts.get(w, 0.0) + 1.0
            total = max(len(words), 1)
            sparse.append({w: c / total for w, c in counts.items()})
            colbert.append(np.stack([self._token_vec(w) for w in words]) if words
                           else np.zeros((1, self.cdim), dtype=np.float32))
        return Encoded(_l2(dense), sparse, colbert)


def make_embedder(settings) -> Embedder:
    if settings.embedder == "fake":
        return FakeEmbedder()
    if settings.embedder == "bge-m3":
        return BGEM3Embedder(settings.embedding_model, settings.embedding_device,
                             settings.embedding_fp16, settings.embedding_max_length)
    raise ValueError(f"EMBEDDER tidak dikenal: {settings.embedder}")


def make_tokenizer(settings):
    from .tokenization import HFTokenizer, WhitespaceTokenizer

    if settings.embedder == "fake":
        return WhitespaceTokenizer()
    return HFTokenizer(settings.embedding_model)
