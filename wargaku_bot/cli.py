"""Antarmuka baris perintah.

  python -m wargaku_bot.cli check-corpus
  python -m wargaku_bot.cli prepare
  python -m wargaku_bot.cli build-index [--only c256_o50]
  python -m wargaku_bot.cli stats
  python -m wargaku_bot.cli ask "pertanyaan" --config K1
  python -m wargaku_bot.cli serve
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter

from .chunking import chunk_document
from .clean import clean_text, load_extra_rules
from .configs import index_keys
from .corpus import check_corpus, included_documents
from .extract import extract_text
from .settings import Settings
from .store import IndexStore


def cmd_check_corpus(settings: Settings, args) -> int:
    rep = check_corpus(settings.corpus_dir, require_clean=args.require_clean)
    print(f"Total baris metadata : {rep.total}")
    print(f"Per status           : {rep.per_status}")
    print(f"Lolos per siklus     : {rep.per_siklus_lolos}")
    print(f"Dikeluarkan per kode : {rep.per_kode}")
    for w in rep.warnings:
        print("PERINGATAN:", w)
    for p in rep.problems:
        print("MASALAH   :", p)
    print("HASIL: " + ("SIAP" if rep.ok else f"{len(rep.problems)} masalah perlu diperbaiki"))
    return 0 if rep.ok else 1


def cmd_prepare(settings: Settings, args) -> int:
    corpus = settings.corpus_dir
    rules = load_extra_rules(corpus)
    docs = included_documents(corpus)
    only = {x.strip() for x in args.only.split(",")} if args.only else None
    if only:
        docs = [d for d in docs if d.id in only]
    ocr_mode = args.ocr_mode or settings.ocr_mode
    report = []
    (corpus / "clean").mkdir(parents=True, exist_ok=True)
    failed = 0
    for d in docs:
        raw = d.resolve_raw(corpus)
        if raw is None:
            print(f"[{d.id}] LEWATI: berkas mentah tidak ada")
            failed += 1
            continue
        try:
            ex = extract_text(raw, settings.ocr_lang, ocr_mode)
        except Exception as exc:
            print(f"[{d.id}] GAGAL ekstraksi: {exc}")
            failed += 1
            continue
        cleaned = clean_text(ex.text, rules)
        d.clean_path(corpus).write_text(cleaned, encoding="utf-8")
        report.append({"id": d.id, "file": raw.name, "metode": ex.method, "halaman": ex.pages,
                       "halaman_ocr": ex.ocr_pages, "karakter_mentah": len(ex.text),
                       "karakter_bersih": len(cleaned), "peringatan": ex.warnings})
        flag = f" (OCR {len(ex.ocr_pages)} hlm)" if ex.ocr_pages else ""
        print(f"[{d.id}] {ex.method}{flag}: {len(ex.text)} -> {len(cleaned)} karakter")
        for w in ex.warnings[:3]:
            print("    peringatan:", w)
    rpt = corpus / "prepare_report.json"
    if only and rpt.exists():  # gabungkan dengan laporan sebelumnya
        old = {r["id"]: r for r in json.loads(rpt.read_text(encoding="utf-8"))}
        old.update({r["id"]: r for r in report})
        report = list(old.values())
    rpt.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Selesai: {len(report)} dokumen diproses, {failed} gagal. Laporan: {corpus / 'prepare_report.json'}")
    return 1 if failed else 0


def cmd_build_index(settings: Settings, args) -> int:
    from .embedders import make_embedder, make_tokenizer

    rep = check_corpus(settings.corpus_dir, require_clean=True)
    if not rep.ok:
        print("Korpus belum siap:")
        for p in rep.problems:
            print("  -", p)
        return 1
    docs = included_documents(settings.corpus_dir)
    tok = make_tokenizer(settings)
    embedder = make_embedder(settings)
    for key, size, overlap in index_keys():
        if args.only and key != args.only:
            continue
        chunks = []
        for d in docs:
            text = d.clean_path(settings.corpus_dir).read_text(encoding="utf-8")
            chunks.extend(chunk_document(d, text, tok, size, overlap))
        print(f"[{key}] {len(chunks)} chunk dari {len(docs)} dokumen; membangun vektor ...")
        store = IndexStore.build(chunks, embedder, {"index_key": key, "chunk_tokens": size,
                                                    "overlap": overlap, "n_docs": len(docs)})
        store.save(settings.index_dir / key)
        print(f"[{key}] tersimpan di {settings.index_dir / key}")
    return 0


def cmd_stats(settings: Settings, args) -> int:
    any_index = False
    for key, size, overlap in index_keys():
        d = settings.index_dir / key
        if not (d / "meta.json").exists():
            print(f"[{key}] belum dibangun")
            continue
        any_index = True
        store = IndexStore.load(d)
        toks = [c["n_tokens"] for c in store.chunks]
        per_siklus = Counter(c["siklus"] for c in store.chunks)
        print(f"[{key}] ukuran {size}, overlap {overlap}, embedder {store.meta.get('embedder')}, dibuat {store.meta.get('created_at')}")
        print(f"    chunk: {len(toks)} | token min/rata-rata/maks: {min(toks)}/{statistics.mean(toks):.0f}/{max(toks)}")
        print(f"    chunk per siklus: {dict(per_siklus)}")
    return 0 if any_index else 1


def cmd_ask(settings: Settings, args) -> int:
    from .pipeline import build_pipeline

    res = build_pipeline(settings).answer(args.question, args.config, log=False)
    print(f"[{res.config}] ditolak={res.refused} ({res.refused_by}) waktu={res.latency_s}s model={res.llm_model}")
    print(res.answer)
    for s in res.sources:
        print("  sumber:", s["url"])
    if args.show_context:
        for c in res.contexts:
            print(f"\n--- konteks #{c['rank']} skor={c['score']} {c['chunk_id']}\n{c['text'][:400]}")
    return 0


def cmd_serve(settings: Settings, args) -> int:
    import uvicorn

    uvicorn.run("wargaku_bot.api:app_factory", factory=True, host=args.host, port=args.port, log_level="info")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="wargaku_bot")
    ap.add_argument("--env", default=".env")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check-corpus"); c.add_argument("--require-clean", action="store_true"); c.set_defaults(fn=cmd_check_corpus)
    pr = sub.add_parser("prepare")
    pr.add_argument("--only", help="id dokumen, pisah koma (mis. sswalfa-panduan)")
    pr.add_argument("--ocr-mode", choices=["scanned", "hybrid"], help="hybrid: OCR juga gambar di dalam PDF bergambar")
    pr.set_defaults(fn=cmd_prepare)
    b = sub.add_parser("build-index"); b.add_argument("--only", help="mis. c256_o50"); b.set_defaults(fn=cmd_build_index)
    sub.add_parser("stats").set_defaults(fn=cmd_stats)
    a = sub.add_parser("ask"); a.add_argument("question"); a.add_argument("--config"); a.add_argument("--show-context", action="store_true"); a.set_defaults(fn=cmd_ask)
    s = sub.add_parser("serve"); s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=8100); s.set_defaults(fn=cmd_serve)
    args = ap.parse_args(argv)
    return args.fn(Settings.from_env(args.env), args)


if __name__ == "__main__":
    sys.exit(main())
