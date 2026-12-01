import csv
import json

from eval import run_eval, summarize
from eval.common import link_matches, norm_url, read_jsonl


def write_questions(path):
    rows = [
        ["Q1", "dokumen", "Mendaftar Sekolah", "Berapa kuota beasiswa SD 3 juz?", "370 orang.", "https://dispendik.example.go.id/genmas", "", "ya"],
        ["Q2", "sehari-hari", "Memulai Berusaha", "Kode aktivasi akun SSW Alfa berapa digit?", "8 digit.", "https://sswalfa.example.go.id/", "", "ya"],
        ["OS1", "luar-cakupan", "Luar cakupan", "Rekomendasi restoran enak", "(ditolak)", "", "", "ya"],
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "jenis", "siklus", "pertanyaan", "jawaban_acuan", "sumber_url", "periode_berlaku", "perlu_verifikasi"])
        w.writerows(rows)


def test_url_helpers():
    assert norm_url("HTTPS://www.Example.go.id/a/?x=1#f") == "example.go.id/a"
    assert link_matches("https://x.go.id/genmas", ["http://x.go.id/genmas/"])
    assert link_matches("https://x.go.id/genmas/juknis", ["https://x.go.id/genmas"])
    assert not link_matches("https://x.go.id/lain", ["https://x.go.id/genmas"])


def test_run_eval_resume_and_summarize(built, tmp_path, monkeypatch):
    monkeypatch.setenv("BOT_DATA_DIR", str(built.data_dir))
    monkeypatch.setenv("EMBEDDER", "fake")
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    q = tmp_path / "q.csv"
    write_questions(q)
    env = str(tmp_path / "no.env")
    args = ["--env", env, "--questions", str(q), "--repeats", "2", "--configs", "K1,K4"]
    assert run_eval.main(args) == 0
    runs_path = built.eval_dir / "runs.jsonl"
    runs = read_jsonl(runs_path)
    assert len(runs) == 3 * 2 * 2
    assert run_eval.main(args) == 0  # dilanjutkan: tidak menambah duplikat
    assert len(read_jsonl(runs_path)) == 12
    r1 = next(r for r in runs if r["qid"] == "Q1" and r["config"] == "K1")
    assert r1["links"] == ["https://dispendik.example.go.id/genmas"] and r1["in_scope"] and r1["contexts"]

    # skor RAGAS palsu agar rekap bisa diuji
    with (built.eval_dir / "scores.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["key", "qid", "config", "rep", *summarize.METRICS, "judge_llm", "judge_embedding"])
        for r in runs:
            if r["in_scope"]:
                f = 0.9 if r["config"] == "K1" else 0.6
                w.writerow([f"{r['qid']}|{r['config']}|{r['rep']}", r["qid"], r["config"], r["rep"], f, 0.8, 0.7, 0.75, "j", "e"])
    assert summarize.main(["--env", env]) == 0
    table = list(csv.DictReader((built.eval_dir / "tabel_konfigurasi.csv").open(encoding="utf-8")))
    assert {r["konfigurasi"] for r in table} == {"K1", "K4"}
    k1 = next(r for r in table if r["konfigurasi"] == "K1")
    assert abs(float(k1["faithfulness"]) - 0.9) < 1e-6 and float(k1["kesesuaian_tautan"]) > 0
    assert "Konfigurasi terpilih: K1" in (built.eval_dir / "pemilihan_konfigurasi.txt").read_text(encoding="utf-8")
    assert (built.eval_dir / "tabel_siklus.csv").exists()


def test_check_references(built, tmp_path, monkeypatch):
    from eval import check_references

    monkeypatch.setenv("BOT_DATA_DIR", str(built.data_dir))
    q = tmp_path / "q.csv"
    write_questions(q)
    env = str(tmp_path / "no.env")
    assert check_references.main(["--env", env, "--questions", str(q)]) == 0  # Q1 dan Q2 ada di korpus uji
    bad = tmp_path / "bad.csv"
    with bad.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "jenis", "siklus", "pertanyaan", "jawaban_acuan", "sumber_url", "periode_berlaku", "perlu_verifikasi"])
        w.writerow(["B1", "dokumen", "Memulai Berusaha", "x", "Biaya Rp500.000 dan sertifikat halal wajib", "https://sswalfa.example.go.id/", "", ""])
    assert check_references.main(["--env", env, "--questions", str(bad)]) == 1
