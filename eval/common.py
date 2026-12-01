"""Fungsi bersama skrip evaluasi."""
from __future__ import annotations

import csv
import json
from pathlib import Path

METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


def load_questions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if (r.get("id") or "").strip()]
    for r in rows:
        r["jenis"] = r["jenis"].strip().lower()
        r["in_scope"] = r["jenis"] != "luar-cakupan"
    return rows


def run_key(rec: dict) -> str:
    return f"{rec['qid']}|{rec['config']}|{rec['rep']}"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def norm_url(u: str) -> str:
    u = (u or "").strip().lower()
    for p in ("https://", "http://"):
        if u.startswith(p):
            u = u[len(p):]
    u = u.split("#")[0].split("?")[0]
    if u.startswith("www."):
        u = u[4:]
    return u.rstrip("/")


def link_matches(link: str, acuan: list[str]) -> bool:
    a = norm_url(link)
    for ref in acuan:
        r = norm_url(ref)
        if a == r or a.startswith(r + "/") or r.startswith(a + "/"):
            return True
    return False
