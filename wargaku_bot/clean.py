"""Pembersihan teks: elemen non-layanan dibuang, spasi diseragamkan, data pribadi disamarkan."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

DEFAULT_DROP_PATTERNS = [
    r"lewati ke konten",
    r"skip to content",
    r"(copyright|hak cipta)\b.*",
    r"©.*",
    r".*all rights reserved.*",
    r"leaflet\b.*openstreetmap",
]
NIK_RE = re.compile(r"(?<!\d)\d{16}(?!\d)")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@([A-Za-z0-9.\-]+\.[A-Za-z]{2,})")
ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff\u00ad"), None)


def load_extra_rules(corpus_dir: Path) -> list[str]:
    """Aturan tambahan: satu regex per baris pada data/corpus/clean_rules.txt (baris yang cocok dibuang)."""
    p = corpus_dir / "clean_rules.txt"
    if not p.exists():
        return []
    return [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]


def _redact_email(m: re.Match) -> str:
    domain = m.group(1).lower()
    return m.group(0) if domain.endswith(".go.id") else "[email dihapus]"


def clean_text(text: str, extra_rules: list[str] | None = None) -> str:
    text = unicodedata.normalize("NFC", text).translate(ZERO_WIDTH)
    text = text.replace("\u00a0", " ").replace("\r\n", "\n").replace("\r", "\n")
    patterns = [re.compile(p, re.IGNORECASE) for p in DEFAULT_DROP_PATTERNS + (extra_rules or [])]
    out: list[str] = []
    prev = None
    for raw in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", raw).strip()
        if not line:
            if out and out[-1] != "":
                out.append("")
            continue
        if re.fullmatch(r"[\W_]+", line):  # baris berisi tanda baca/ikon saja
            continue
        if any(p.fullmatch(line) for p in patterns):
            continue
        if line == prev:  # baris berulang berurutan
            continue
        out.append(line)
        prev = line
    cleaned = "\n".join(out).strip()
    cleaned = NIK_RE.sub("[NIK dihapus]", cleaned)
    cleaned = EMAIL_RE.sub(_redact_email, cleaned)
    return re.sub(r"\n{3,}", "\n\n", cleaned)
