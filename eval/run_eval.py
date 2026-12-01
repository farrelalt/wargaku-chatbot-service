"""Jalankan set pertanyaan uji pada konfigurasi K1-K6 (subbab 3.4.1).

  python -m eval.run_eval --questions eval/questions.csv --repeats 3
Dapat dilanjutkan jika terputus (eksekusi yang sudah selesai dilewati).
Total: 30 x 6 x 3 = 540 eksekusi dalam cakupan + 6 x 6 x 3 = 108 di luar cakupan.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from wargaku_bot.configs import CONFIGS
from wargaku_bot.llm import LLMError
from wargaku_bot.pipeline import build_pipeline
from wargaku_bot.settings import Settings

from .common import load_questions, read_jsonl, run_key


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default=".env")
    ap.add_argument("--questions", default="eval/questions.csv")
    ap.add_argument("--configs", default="all", help="mis. K1,K4 atau all")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=None, help="default: <data>/eval/runs.jsonl")
    ap.add_argument("--sleep", type=float, default=0.0, help="jeda antar panggilan (detik) bila kena batas laju")
    args = ap.parse_args(argv)

    settings = Settings.from_env(args.env)
    out = Path(args.out) if args.out else settings.eval_dir / "runs.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    questions = load_questions(Path(args.questions))
    cfgs = list(CONFIGS) if args.configs == "all" else [c.strip().upper() for c in args.configs.split(",")]
    done = {run_key(r) for r in read_jsonl(out)}
    pipeline = build_pipeline(settings)

    total = len(questions) * len(cfgs) * args.repeats
    n = errors = 0
    with out.open("a", encoding="utf-8") as fh:
        for cfg in cfgs:
            for rep in range(1, args.repeats + 1):
                for q in questions:
                    key = f"{q['id']}|{cfg}|{rep}"
                    n += 1
                    if key in done:
                        continue
                    try:
                        res = pipeline.answer(q["pertanyaan"], cfg, log=False)
                    except LLMError as exc:
                        errors += 1
                        print(f"[{n}/{total}] {key} GAGAL: {exc}", file=sys.stderr)
                        continue
                    rec = {
                        "qid": q["id"], "jenis": q["jenis"], "siklus": q["siklus"], "in_scope": q["in_scope"],
                        "config": cfg, "rep": rep, "question": q["pertanyaan"], "reference": q["jawaban_acuan"],
                        "reference_urls": [u.strip() for u in (q.get("sumber_url") or "").split(";") if u.strip()],
                        "answer": res.answer, "refused": res.refused, "refused_by": res.refused_by,
                        "links": [s["url"] for s in res.sources],
                        "contexts": [c["text"] for c in res.contexts],
                        "context_ids": [c["chunk_id"] for c in res.contexts],
                        "context_scores": [c["score"] for c in res.contexts],
                        "latency_s": res.latency_s, "timing": res.timing, "llm_model": res.llm_model,
                        "embedder": getattr(pipeline.embedder, "name", None), "format_ok": res.format_ok,
                        "usage": res.usage, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    }
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    print(f"[{n}/{total}] {key} refused={res.refused} {res.latency_s}s")
                    if args.sleep:
                        time.sleep(args.sleep)
    print(f"Selesai. Gagal: {errors}. Jalankan ulang perintah yang sama untuk mengulang yang gagal.")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
