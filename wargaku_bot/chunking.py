"""Pemotongan teks menjadi chunk berukuran tetap (dalam token) dengan overlap.

Pemotongan menghormati batas baris (paragraf/daftar/baris tabel) sehingga satu langkah
prosedur tidak terpotong di tengah kalimat bila memungkinkan. Baris yang lebih panjang
dari ukuran chunk dipotong per token dengan jendela geser.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

from .tokenization import Tokenizer


@dataclass
class Chunk:
    id: str
    doc_id: str
    text: str
    n_tokens: int
    siklus: str
    aplikasi: str
    jenis_dokumen: str
    judul: str
    url: str
    periode_berlaku: str

    def to_dict(self) -> dict:
        return asdict(self)


def _split_long_line(line: str, tok: Tokenizer, size: int, overlap: int) -> list[str]:
    ids = tok.encode(line)
    step = max(1, size - overlap)
    pieces: list[str] = []
    for start in range(0, len(ids), step):
        window = ids[start:start + size]
        piece = tok.decode(window).strip()
        if piece:
            pieces.append(piece)
        if start + size >= len(ids):
            break
    return pieces


def chunk_text(text: str, tok: Tokenizer, size: int, overlap: int) -> list[str]:
    if overlap >= size:
        raise ValueError("overlap harus lebih kecil dari ukuran chunk")
    units: list[tuple[str, int]] = []
    for line in (ln.strip() for ln in text.split("\n")):
        if not line:
            continue
        n = tok.count(line)
        if n > size:
            for piece in _split_long_line(line, tok, size, overlap):
                units.append((piece, tok.count(piece)))
        else:
            units.append((line, n))

    chunks: list[str] = []
    cur: list[tuple[str, int]] = []
    cur_n = 0
    for unit, n in units:
        if cur and cur_n + n > size:
            chunks.append("\n".join(u for u, _ in cur))
            carry: list[tuple[str, int]] = []
            c = 0
            for u, m in reversed(cur):  # ekor chunk sebelumnya sebagai overlap
                if c + m > overlap:
                    break
                carry.insert(0, (u, m))
                c += m
            cur, cur_n = (carry, c) if c + n <= size else ([], 0)
        cur.append((unit, n))
        cur_n += n
    if cur:
        last = "\n".join(u for u, _ in cur)
        if not chunks or last != chunks[-1]:
            chunks.append(last)
    return chunks


def chunk_document(doc, text: str, tok: Tokenizer, size: int, overlap: int) -> list[Chunk]:
    result: list[Chunk] = []
    for i, piece in enumerate(chunk_text(text, tok, size, overlap), start=1):
        result.append(Chunk(
            id=f"{doc.id}#{i}", doc_id=doc.id, text=piece, n_tokens=tok.count(piece),
            siklus=doc.siklus, aplikasi=doc.aplikasi, jenis_dokumen=doc.jenis_dokumen,
            judul=doc.judul, url=doc.url, periode_berlaku=doc.periode_berlaku,
        ))
    return result
