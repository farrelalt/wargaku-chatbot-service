"""Basis vektor berbasis berkas (NumPy) dengan tiga metode pencarian M3-Embedding.

- dense    : kemiripan kosinus vektor padat.
- sparse   : jumlah hasil kali bobot leksikal pada token yang sama (lexical matching score).
- multivec : skor ColBERT, yaitu rata-rata (atas token kueri) dari kemiripan maksimum ke
             token dokumen (rumus yang sama dengan BGEM3FlagModel.colbert_score).

Satu indeks dibangun per ukuran chunk (K1-K3 berbagi indeks c256_o50, K4-K6 berbagi c512_o100).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .embedders import Encoded, Embedder

MODES = ("dense", "sparse", "multivec")


class IndexStore:
    def __init__(self, chunks: list[dict], dense: np.ndarray, sparse: list[dict],
                 colbert_tokens: np.ndarray, colbert_offsets: np.ndarray, meta: dict) -> None:
        self.chunks = chunks
        self.dense = dense
        self.sparse = sparse
        self.colbert_tokens = colbert_tokens
        self.colbert_offsets = colbert_offsets
        self.meta = meta
        self._inv: dict[str, tuple[np.ndarray, np.ndarray]] | None = None

    def __len__(self) -> int:
        return len(self.chunks)

    # ---------- pembangunan & penyimpanan ----------
    @classmethod
    def build(cls, chunks: list, embedder: Embedder, meta: dict, batch_size: int = 12) -> "IndexStore":
        if not chunks:
            raise ValueError("Tidak ada chunk untuk diindeks")
        enc = embedder.encode([c.text for c in chunks], batch_size=batch_size)
        lengths = [len(v) for v in enc.colbert]
        offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
        tokens = np.concatenate(enc.colbert, axis=0).astype(np.float16)
        meta = dict(meta, embedder=embedder.name, n_chunks=len(chunks),
                    created_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        return cls([c.to_dict() for c in chunks], enc.dense.astype(np.float32), enc.sparse,
                   tokens, offsets, meta)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "chunks.jsonl").open("w", encoding="utf-8") as fh:
            for c in self.chunks:
                fh.write(json.dumps(c, ensure_ascii=False) + "\n")
        np.save(directory / "dense.npy", self.dense)
        np.savez_compressed(directory / "colbert.npz", tokens=self.colbert_tokens, offsets=self.colbert_offsets)
        (directory / "sparse.json").write_text(json.dumps(self.sparse, ensure_ascii=False), encoding="utf-8")
        (directory / "meta.json").write_text(json.dumps(self.meta, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "IndexStore":
        if not (directory / "meta.json").exists():
            raise FileNotFoundError(f"Indeks belum dibangun: {directory} (jalankan: build-index)")
        chunks = [json.loads(ln) for ln in (directory / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if ln]
        dense = np.load(directory / "dense.npy")
        npz = np.load(directory / "colbert.npz")
        sparse = json.loads((directory / "sparse.json").read_text(encoding="utf-8"))
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        return cls(chunks, dense, sparse, npz["tokens"], npz["offsets"], meta)

    # ---------- pencarian ----------
    def _inverted(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        if self._inv is None:
            tmp: dict[str, tuple[list, list]] = {}
            for i, d in enumerate(self.sparse):
                for tok, w in d.items():
                    ids, ws = tmp.setdefault(tok, ([], []))
                    ids.append(i)
                    ws.append(w)
            self._inv = {t: (np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.float32))
                         for t, (a, b) in tmp.items()}
        return self._inv

    def scores(self, q: Encoded, mode: str) -> np.ndarray:
        n = len(self.chunks)
        if mode == "dense":
            return self.dense @ q.dense[0]
        if mode == "sparse":
            s = np.zeros(n, dtype=np.float32)
            inv = self._inverted()
            for tok, w in q.sparse[0].items():
                hit = inv.get(tok)
                if hit is not None:
                    s[hit[0]] += w * hit[1]
            return s
        if mode == "multivec":
            qv = q.colbert[0].astype(np.float32)  # (Lq, D)
            sim = qv @ self.colbert_tokens.astype(np.float32).T  # (Lq, T)
            lengths = np.diff(self.colbert_offsets)
            nonempty = lengths > 0
            starts = self.colbert_offsets[:-1][nonempty]
            best = np.maximum.reduceat(sim, starts, axis=1)  # (Lq, N')
            out = np.zeros(n, dtype=np.float32)
            out[nonempty] = best.mean(axis=0)
            return out
        raise ValueError(f"Metode pencarian tidak dikenal: {mode} (pilihan: {', '.join(MODES)})")

    def search(self, q: Encoded, mode: str, k: int = 5) -> list[tuple[int, float]]:
        s = self.scores(q, mode)
        k = min(k, len(s))
        top = np.argpartition(-s, k - 1)[:k]
        top = top[np.argsort(-s[top], kind="stable")]
        return [(int(i), float(s[i])) for i in top]
