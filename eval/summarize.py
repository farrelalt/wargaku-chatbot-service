"""Rekap hasil verifikasi untuk Bab V: tabel per konfigurasi, per siklus, dan pemilihan konfigurasi.

Definisi (agar bisa ditulis apa adanya di laporan):
- Skor tiap pertanyaan = rata-rata 3 pengulangan; skor konfigurasi = rata-rata atas pertanyaan.
- Waktu respons = detik sejak pertanyaan diterima hingga jawaban lengkap (rata-rata semua eksekusi).
- Ketepatan penolakan = % eksekusi pertanyaan di luar cakupan yang ditolak.
- Kesesuaian tautan = per eksekusi dalam cakupan: tautan pada jawaban yang cocok dengan sumber acuan / jumlah tautan
  (0 jika jawaban tanpa tautan atau ditolak); lalu dirata-rata.
- Pemilihan: syarat faithfulness >= 0,80 dan waktu respons <= 10 detik; dari yang memenuhi, rata-rata empat metrik tertinggi.
"""
from __future__ import annotations

import argparse
import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

from wargaku_bot.configs import CONFIGS
from wargaku_bot.settings import Settings

from .common import METRICS, link_matches, read_jsonl

MIN_FAITHFULNESS = 0.80
MAX_LATENCY = 10.0


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def _pct95(xs):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))]


def link_score(rec: dict) -> float:
    links = rec.get("links") or []
    if rec.get("refused") or not links:
        return 0.0
    return sum(1 for u in links if link_matches(u, rec.get("reference_urls") or [])) / len(links)


def load_scores(path: Path) -> dict:
    scores = {}
    if path.exists():
        with path.open(encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                scores[r["key"]] = {m: (float(r[m]) if r.get(m) not in (None, "") else None) for m in METRICS}
    return scores


def summarize(runs: list[dict], scores: dict) -> dict:
    by_cfg: dict[str, dict] = {}
    for cfg in CONFIGS:
        rs = [r for r in runs if r["config"] == cfg]
        if not rs:
            continue
        inscope = [r for r in rs if r["in_scope"]]
        oos = [r for r in rs if not r["in_scope"]]

        # rata-rata per pertanyaan lalu per konfigurasi
        per_q: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
        siklus_of: dict[str, str] = {}
        for r in inscope:
            key = f"{r['qid']}|{r['config']}|{r['rep']}"
            siklus_of[r["qid"]] = r["siklus"]
            for m in METRICS:
                v = scores.get(key, {}).get(m)
                if v is not None:
                    per_q[r["qid"]][m].append(v)
            per_q[r["qid"]]["latency"].append(r["latency_s"])
            per_q[r["qid"]]["tautan"].append(link_score(r))
        q_means = {q: {m: _mean(v) for m, v in d.items()} for q, d in per_q.items()}

        def cfg_mean(metric, only_siklus=None):
            return _mean([d.get(metric) for q, d in q_means.items()
                          if only_siklus is None or siklus_of[q] == only_siklus])

        row = {m: cfg_mean(m) for m in METRICS}
        vals = [row[m] for m in METRICS]
        row["mean4"] = _mean(vals) if all(v is not None for v in vals) else None
        row["waktu_rata"] = _mean([r["latency_s"] for r in rs])
        row["waktu_p95"] = _pct95([r["latency_s"] for r in rs])
        row["kesesuaian_tautan"] = cfg_mean("tautan")
        row["ketepatan_penolakan"] = (sum(1 for r in oos if r["refused"]) / len(oos)) if oos else None
        row["n_eksekusi"] = len(rs)
        row["n_format_salah"] = sum(1 for r in rs if not r.get("format_ok", True))
        per_siklus = {}
        for sk in sorted(set(siklus_of.values())):
            sv = {m: cfg_mean(m, sk) for m in METRICS}
            sv["mean4"] = _mean(list(sv.values())) if all(v is not None for v in sv.values()) else None
            per_siklus[sk] = sv
        row["per_siklus"] = per_siklus
        by_cfg[cfg] = row
    return by_cfg


def choose(by_cfg: dict) -> tuple[str | None, str]:
    cands = {c: r for c, r in by_cfg.items() if r["mean4"] is not None}
    if not cands:
        return None, "Belum ada skor RAGAS; jalankan score_ragas.py."
    ok = {c: r for c, r in cands.items()
          if r["faithfulness"] >= MIN_FAITHFULNESS and r["waktu_rata"] <= MAX_LATENCY}
    if ok:
        best = max(ok, key=lambda c: ok[c]["mean4"])
        return best, f"{best} memenuhi syarat (faithfulness >= {MIN_FAITHFULNESS}, waktu <= {MAX_LATENCY} detik) dengan rata-rata empat metrik tertinggi ({ok[best]['mean4']:.3f})."
    best = max(cands, key=lambda c: cands[c]["mean4"])
    return best, (f"Tidak ada konfigurasi yang memenuhi syarat minimum; {best} dipilih karena rata-rata empat metrik "
                  f"tertinggi ({cands[best]['mean4']:.3f}). Laporkan ini sebagai keterbatasan.")


def fmt(v, d=3):
    return "" if v is None else (f"{v:.{d}f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default=".env")
    ap.add_argument("--runs", default=None)
    ap.add_argument("--scores", default=None)
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args(argv)
    settings = Settings.from_env(args.env)
    runs = read_jsonl(Path(args.runs) if args.runs else settings.eval_dir / "runs.jsonl")
    if not runs:
        print("runs.jsonl kosong. Jalankan: python -m eval.run_eval")
        return 1
    scores = load_scores(Path(args.scores) if args.scores else settings.eval_dir / "scores.csv")
    by_cfg = summarize(runs, scores)
    outdir = Path(args.outdir) if args.outdir else settings.eval_dir
    outdir.mkdir(parents=True, exist_ok=True)

    cols = [*METRICS, "mean4", "waktu_rata", "waktu_p95", "ketepatan_penolakan", "kesesuaian_tautan", "n_eksekusi", "n_format_salah"]
    with (outdir / "tabel_konfigurasi.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["konfigurasi", *cols])
        for c, r in by_cfg.items():
            w.writerow([c, *[fmt(r[k]) if k not in ("n_eksekusi", "n_format_salah") else r[k] for k in cols]])
    with (outdir / "tabel_siklus.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["konfigurasi", "siklus", *METRICS, "mean4"])
        for c, r in by_cfg.items():
            for sk, sv in r["per_siklus"].items():
                w.writerow([c, sk, *[fmt(sv[m]) for m in METRICS], fmt(sv["mean4"])])
    best, reason = choose(by_cfg)
    (outdir / "pemilihan_konfigurasi.txt").write_text(f"Konfigurasi terpilih: {best}\n{reason}\n", encoding="utf-8")

    print(f"{'Konf':5}" + "".join(f"{k[:10]:>11}" for k in cols[:9]))
    for c, r in by_cfg.items():
        print(f"{c:5}" + "".join(f"{fmt(r[k]):>11}" for k in cols[:9]))
    print("\n" + reason)
    print(f"Tabel tersimpan di {outdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
