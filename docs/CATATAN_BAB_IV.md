# Peta keluaran program ke Bab IV

Catat hanya yang benar-benar dijalankan. Simpan tangkapan layar tiap tahap dan versi library (`pip freeze > versi.txt`).

| Subbab | Perintah / berkas | Yang dicatat |
|---|---|---|
| 4.2.1 Pra-pemrosesan | `check-corpus`, `prepare` -> `data/corpus/prepare_report.json`, `check-corpus --require-clean` | metode ekstraksi per dokumen, halaman yang di-OCR, karakter sebelum dan sesudah bersih, dokumen ganda atau kosong yang ditemukan, aturan `clean_rules.txt` |
| 4.2.2 Perancangan sistem | diagram di README, `wargaku_bot/` | komponen: ekstraksi, chunking, embedding, basis vektor, retrieval, prompt, LLM, API, widget |
| 4.2.3 Pembangunan prototipe | `build-index`, `stats`, `.env`, `wargaku_bot/prompt.py` | model embedding (BAAI/bge-m3) + perangkat, **model LLM** + penyedia + parameter (suhu, max token), basis vektor, jumlah chunk per konfigurasi (K1-K3 sama, K4-K6 sama), prompt final (Lampiran), ambang penolakan bila dipakai, tangkapan layar widget dan penjelasan fiturnya |
| 4.2.4 Pelaksanaan pengujian | `check_references`, `run_eval` -> `runs.jsonl`, `score_ragas` | 648 eksekusi (540 + 108), format log F7, **LLM penilai dan embedding penilai RAGAS**, jumlah eksekusi gagal atau berformat salah (`format_ok`) |

Hasil angka (skor, perbandingan K1-K6, konfigurasi terpilih) masuk **Bab V**, bukan Bab IV: `python -m eval.summarize`.

Hal yang dijanjikan Bab III untuk dicatat di Bab IV: model LLM, basis vektor, LLM penilai + embedding penilai RAGAS,
ukuran chunk final dan hasil keputusan ambang kemiripan, penanganan dokumen yang tidak bisa dikonversi.
