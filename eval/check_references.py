"""Periksa apakah jawaban acuan benar-benar bisa dijawab dari korpus (jalankan SEBELUM run_eval).

Untuk tiap pertanyaan dalam cakupan: cari dokumen sumber lewat sumber_url pada metadata.csv, lalu hitung
berapa persen kata penting (angka dan kata >= 4 huruf) pada jawaban acuan yang muncul di teks bersih dokumen itu.
Skor rendah berarti jawaban acuan kemungkinan tidak ada di korpus (mis. hanya di gambar yang tidak terbaca OCR).

  python -m eval.check_references --questions eval/questions.csv
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from wargaku_bot.corpus import included_documents
from wargaku_bot.settings import Settings

from .common import link_matches, load_questions

STOP = {"yang", "dan", "atau", "untuk", "pada", "dengan", "dari", "dalam", "oleh", "adalah", "dapat", "akan",
        "bisa", "lalu", "serta", "juga", "tidak", "tersedia", "dokumen", "seharusnya", "ditolak", "sudah"}
TOKEN = re.compile(r"[0-9a-zA-Z][0-9a-zA-Z.,/\-]*[0-9a-zA-Z]|[0-9a-zA-Z]")


def key_tokens(text: str) -> list[str]:
    out = []
    for t in TOKEN.findall(text.lower()):
        t = t.strip(".,/-")
        if not t or t in STOP:
            continue
        if any(ch.isdigit() for ch in t) or len(t) >= 4:
            out.append(t)
    return out


def norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^0-9a-z]+", " ", text.lower())).strip()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default=".env")
    ap.add_argument("--questions", default="eval/questions.csv")
    ap.add_argument("--min", type=float, default=0.7, help="batas skor cakupan")
    args = ap.parse_args(argv)
    settings = Settings.from_env(args.env)
    docs = included_documents(settings.corpus_dir)
    texts = {}
    for d in docs:
        p = d.clean_path(settings.corpus_dir)
        if p.exists():
            texts[d.id] = norm_text(p.read_text(encoding="utf-8"))

    bad = 0
    print(f"{'ID':7}{'cakupan':>9}  catatan")
    for q in load_questions(Path(args.questions)):
        if not q["in_scope"]:
            continue
        refs = [u.strip() for u in (q.get("sumber_url") or "").split(";") if u.strip()]
        src = [d for d in docs if d.id in texts and link_matches(d.url, refs)]
        if not src:
            print(f"{q['id']:7}{'-':>9}  TIDAK ADA dokumen lolos dengan URL sumber ini di metadata/korpus bersih")
            bad += 1
            continue
        corpus = " ".join(texts[d.id] for d in src)
        toks = key_tokens(q["jawaban_acuan"])
        if not toks:
            continue
        miss = [t for t in toks if norm_text(t) not in corpus]
        cov = 1 - len(miss) / len(toks)
        flag = "" if cov >= args.min else "  <-- PERIKSA"
        if cov < args.min:
            bad += 1
        note = f"hilang: {', '.join(miss[:6])}" if miss else "ok"
        print(f"{q['id']:7}{cov:9.0%}  {note}{flag}")
    print(f"\n{bad} pertanyaan perlu diperiksa (batas {args.min:.0%}).")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
