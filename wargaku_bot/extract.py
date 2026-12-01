"""Ekstraksi teks dari berkas mentah: .txt/.md, .html/.htm, dan .pdf (dengan OCR cadangan)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

HTML_DROP_TAGS = ["script", "style", "noscript", "nav", "header", "footer", "aside", "form", "svg", "iframe", "button"]


@dataclass
class Extracted:
    text: str
    method: str
    pages: int = 0
    ocr_pages: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _html_to_text(html: str) -> str:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(HTML_DROP_TAGS):
        tag.decompose()
    # tabel: satu baris tabel menjadi satu baris teks "sel | sel | sel"
    for table in soup.find_all("table"):
        lines = []
        for tr in table.find_all("tr"):
            cells = [" ".join(c.get_text(" ", strip=True).split()) for c in tr.find_all(["th", "td"])]
            cells = [c for c in cells if c]
            if cells:
                lines.append(" | ".join(cells))
        table.replace_with(soup.new_string("\n" + "\n".join(lines) + "\n"))
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for li in soup.find_all("li"):
        li.insert(0, "- ")
    text = soup.get_text("\n")
    return re.sub(r"\n{3,}", "\n\n", text)


def _ocr_languages(requested: str) -> str:
    try:
        import pytesseract

        available = set(pytesseract.get_languages(config=""))
    except Exception:
        return requested
    wanted = [x for x in requested.split("+") if x in available]
    return "+".join(wanted) if wanted else "eng"


def _norm(text: str) -> str:
    return re.sub(r"[^0-9a-z]+", "", text.lower())


def _novel_lines(ocr_text: str, base_text: str) -> list[str]:
    """Baris hasil OCR yang belum ada pada lapisan teks (teks di dalam gambar/tangkapan layar)."""
    base = _norm(base_text)
    out = []
    for ln in ocr_text.splitlines():
        ln = ln.strip()
        if len(ln) >= 8 and _norm(ln) not in base:
            out.append(ln)
    return out


def _pdf_to_text(path: Path, ocr_lang: str, ocr_mode: str = "scanned", min_chars: int = 40) -> Extracted:
    """ocr_mode:
    - "scanned": OCR hanya untuk halaman tanpa lapisan teks (PDF hasil pindai).
    - "hybrid" : selain itu, OCR juga halaman yang memuat gambar dan menambahkan baris yang belum ada
                 pada lapisan teks (berguna untuk panduan bergambar yang angka pentingnya ada di tangkapan layar).
    """
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    n = len(reader.pages)
    texts: list[str] = []
    ocr_pages: list[int] = []
    warnings: list[str] = []
    lang = None
    for i, page in enumerate(reader.pages, start=1):
        try:
            t = (page.extract_text() or "").strip()
        except Exception as exc:  # halaman rusak
            t = ""
            warnings.append(f"halaman {i}: gagal membaca teks ({exc})")
        scanned = len(t) < min_chars
        has_images = False
        if ocr_mode == "hybrid" and not scanned:
            try:
                has_images = len(page.images) > 0
            except Exception:
                has_images = False
        if scanned or has_images:
            try:
                import pytesseract
                from pdf2image import convert_from_path

                if lang is None:
                    lang = _ocr_languages(ocr_lang)
                    if "ind" not in lang.split("+"):
                        warnings.append(f"model OCR bahasa Indonesia tidak terpasang, memakai '{lang}'")
                img = convert_from_path(str(path), dpi=200, first_page=i, last_page=i)[0]
                ocr_text = pytesseract.image_to_string(img, lang=lang).strip()
                ocr_pages.append(i)
                if scanned:
                    t = ocr_text
                else:
                    extra = _novel_lines(ocr_text, t)
                    if extra:
                        t = t + "\n" + "\n".join(extra)
            except Exception as exc:
                warnings.append(f"halaman {i}: OCR gagal ({exc})")
        texts.append(t)
    method = "pdf-teks" if not ocr_pages else ("pdf-ocr" if len(ocr_pages) == n and ocr_mode == "scanned" else "pdf-campuran")
    return Extracted("\n\n".join(texts), method, n, ocr_pages, warnings)


def extract_text(path: Path, ocr_lang: str = "ind+eng", ocr_mode: str = "scanned") -> Extracted:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return Extracted(path.read_text(encoding="utf-8", errors="replace"), "teks")
    if suffix in {".html", ".htm"}:
        raw = path.read_text(encoding="utf-8", errors="replace")
        return Extracted(_html_to_text(raw), "html")
    if suffix == ".pdf":
        return _pdf_to_text(path, ocr_lang, ocr_mode)
    raise ValueError(f"Format tidak didukung: {path.name} (gunakan .txt, .md, .html, atau .pdf)")
