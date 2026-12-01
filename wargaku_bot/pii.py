"""Penyamaran data pribadi pada pertanyaan pengguna sebelum diproses dan dicatat.

Chatbot ini bersifat informatif dan tidak boleh memproses data pribadi (kebutuhan F6).
"""
from __future__ import annotations

import re

NIK_RE = re.compile(r"(?<!\d)\d{16}(?!\d)")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?<!\d)(?:\+62|62|0)8\d{8,11}(?!\d)")
LONG_DIGITS_RE = re.compile(r"(?<!\d)\d{12,}(?!\d)")


def redact_user_text(text: str) -> tuple[str, list[str]]:
    """Kembalikan (teks tersamar, daftar jenis data yang ditemukan)."""
    found: list[str] = []

    def sub(pattern: re.Pattern, label: str, tag: str, s: str) -> str:
        if pattern.search(s):
            found.append(label)
            return pattern.sub(tag, s)
        return s

    out = text
    out = sub(NIK_RE, "nik", "[NIK dihapus]", out)
    out = sub(EMAIL_RE, "email", "[email dihapus]", out)
    out = sub(PHONE_RE, "telepon", "[nomor dihapus]", out)
    out = sub(LONG_DIGITS_RE, "angka_panjang", "[angka dihapus]", out)
    return out, found
