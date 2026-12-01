"""Pemuatan korpus dan pemeriksaan data (verifikasi data, subbab 3.3.1 langkah 4).

Metadata mengikuti Tabel III.4. Berkas `data/corpus/metadata.csv` memuat satu baris
per dokumen. Dokumen berstatus `lolos` dimasukkan ke indeks; `dikeluarkan` dan `tunda`
hanya dicatat.
"""
from __future__ import annotations

import csv
import hashlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

REQUIRED_COLUMNS = [
    "id", "siklus", "aplikasi", "jenis_dokumen", "judul", "url", "file",
    "tanggal_pengambilan", "periode_berlaku", "status", "kode_alasan", "catatan",
]
SIKLUS_VALID = {"melahirkan anak", "mendaftar sekolah", "memulai berusaha", "pendukung wargaku"}
STATUS_VALID = {"lolos", "dikeluarkan", "tunda"}
KODE_VALID = {"D1", "D2", "D3", "D4"}


@dataclass
class Document:
    id: str
    siklus: str
    aplikasi: str
    jenis_dokumen: str
    judul: str
    url: str
    file: str
    tanggal_pengambilan: str
    periode_berlaku: str
    status: str
    kode_alasan: str
    catatan: str = ""

    def resolve_raw(self, corpus_dir: Path) -> Path | None:
        """Cari berkas mentah: nilai kolom `file` (relatif ke corpus/) atau raw/<id>.*"""
        if self.file:
            p = corpus_dir / self.file
            if p.exists() and p.is_file():
                return p
        for cand in sorted((corpus_dir / "raw").glob(f"{self.id}.*")):
            if cand.is_file():
                return cand
        return None

    def clean_path(self, corpus_dir: Path) -> Path:
        return corpus_dir / "clean" / f"{self.id}.txt"


def read_metadata(corpus_dir: Path) -> list[Document]:
    path = corpus_dir / "metadata.csv"
    if not path.exists():
        raise FileNotFoundError(f"metadata.csv tidak ditemukan di {corpus_dir}")
    docs: list[Document] = []
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"Kolom metadata.csv kurang: {', '.join(missing)}")
        for row in reader:
            if not (row.get("id") or "").strip():
                continue
            docs.append(Document(**{c: (row.get(c) or "").strip() for c in REQUIRED_COLUMNS}))
    return docs


def included_documents(corpus_dir: Path) -> list[Document]:
    return [d for d in read_metadata(corpus_dir) if d.status == "lolos"]


@dataclass
class CorpusReport:
    total: int = 0
    per_status: dict = field(default_factory=dict)
    per_siklus_lolos: dict = field(default_factory=dict)
    per_kode: dict = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def check_corpus(corpus_dir: Path, require_clean: bool = False) -> CorpusReport:
    """Verifikasi data: metadata lengkap, berkas ada, tidak ganda, tidak kosong."""
    rep = CorpusReport()
    docs = read_metadata(corpus_dir)
    rep.total = len(docs)
    rep.per_status = dict(Counter(d.status for d in docs))
    rep.per_siklus_lolos = dict(Counter(d.siklus for d in docs if d.status == "lolos"))
    rep.per_kode = dict(Counter(d.kode_alasan for d in docs if d.status == "dikeluarkan"))

    for did, n in Counter(d.id for d in docs).items():
        if n > 1:
            rep.problems.append(f"[{did}] id ganda ({n} baris)")

    seen_url: dict[str, str] = {}
    seen_hash: dict[str, str] = {}
    for d in docs:
        if d.status not in STATUS_VALID:
            rep.problems.append(f"[{d.id}] status tidak valid: '{d.status}'")
            continue
        if d.siklus.lower() not in SIKLUS_VALID:
            rep.problems.append(f"[{d.id}] siklus tidak valid: '{d.siklus}'")
        if d.status == "dikeluarkan" and d.kode_alasan not in KODE_VALID:
            rep.problems.append(f"[{d.id}] dikeluarkan tetapi kode_alasan bukan D1-D4")
        if d.status != "lolos":
            continue
        for col in ("aplikasi", "jenis_dokumen", "judul", "url", "tanggal_pengambilan"):
            if not getattr(d, col):
                rep.problems.append(f"[{d.id}] kolom '{col}' kosong")
        if d.url and not d.url.startswith(("http://", "https://")):
            rep.problems.append(f"[{d.id}] url tidak valid: {d.url}")
        raw = d.resolve_raw(corpus_dir)
        if raw is None:
            rep.problems.append(f"[{d.id}] berkas mentah tidak ditemukan (taruh di raw/{d.id}.<ext>)")
            continue
        if d.url:
            key = d.url.rstrip("/").lower()
            if key in seen_url and seen_url[key] != d.id:
                rep.warnings.append(f"[{d.id}] URL sama dengan [{seen_url[key]}] (mungkin dokumen ganda)")
            seen_url.setdefault(key, d.id)
        cp = d.clean_path(corpus_dir)
        if cp.exists():
            text = cp.read_text(encoding="utf-8")
            if len(text.strip()) < 50:
                rep.problems.append(f"[{d.id}] teks bersih terlalu pendek/kosong ({len(text.strip())} karakter)")
            h = hashlib.sha1(" ".join(text.split()).encode()).hexdigest()
            if h in seen_hash and seen_hash[h] != d.id:
                rep.problems.append(f"[{d.id}] isi sama persis dengan [{seen_hash[h]}] (dokumen ganda)")
            seen_hash.setdefault(h, d.id)
        elif require_clean:
            rep.problems.append(f"[{d.id}] belum diproses (jalankan: prepare)")
    return rep
