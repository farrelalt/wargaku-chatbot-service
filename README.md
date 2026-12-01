# WargaKu Chatbot Service (RAG)

Layanan chatbot untuk proposal Capstone Kelompok 30. Mengikuti rancangan Bab III: korpus dokumen layanan 14 aplikasi
(3 siklus), embedding **M3-Embedding (BAAI/bge-m3)**, enam konfigurasi **K1-K6** (ukuran chunk 256/512 x pencarian
dense/sparse/multi-vector, top-5), jawaban LLM dengan tautan dari metadata, penolakan di luar cakupan, log F7, dan evaluasi RAGAS.

```
Browser --(widget)--> Laravel /chatbot/ask --(X-Internal-Key)--> chatbot-service /v1/ask
                                                                   |-- embed pertanyaan (BGE-M3)
                                                                   |-- cari top-5 chunk (indeks K terpilih)
                                                                   |-- prompt + LLM  --> STATUS/JAWABAN/SUMBER
                                                                   `-- tautan dari metadata chunk yang dikutip + log F7
```

## 1. Pasang

```bash
cd chatbot-service
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-ml.txt                       # + requirements-eval.txt untuk RAGAS
cp .env.example .env                                     # lalu isi LLM_MODEL, LLM_API_KEY, INTERNAL_API_KEY
```
Untuk OCR PDF pindai: pasang Tesseract + paket bahasa Indonesia (`tesseract-ocr-ind`) dan Poppler.
Windows: pasang Tesseract (UB Mannheim) dan Poppler lalu tambahkan ke PATH. Docker: lihat `Dockerfile` (sudah lengkap).
Model embedding (+/- 2,3 GB) diunduh otomatis pada penggunaan pertama.

## 2. Siapkan korpus (data yang kamu kumpulkan manual)

1. Isi `data/corpus/metadata.csv` (sudah terisi 34 baris awal dari daftar kita; lengkapi `tanggal_pengambilan`, koreksi URL).
2. Simpan tiap dokumen berstatus `lolos` ke `data/corpus/raw/<id>.<ext>` (.html, .pdf, .txt). Untuk halaman web, simpan
   sebagai HTML (Ctrl+S) atau tempel teksnya ke .txt.
3. Aturan buang baris tambahan (mis. nama kepala puskesmas, bagian akun di panduan WargaKu): `data/corpus/clean_rules.txt`.

```bash
python -m wargaku_bot.cli check-corpus                  # verifikasi metadata dan berkas
python -m wargaku_bot.cli prepare                       # ekstraksi + OCR + pembersihan -> corpus/clean/*.txt
python -m wargaku_bot.cli prepare --only sswalfa-panduan,wargaku-panduan --ocr-mode hybrid   # PDF bergambar
python -m wargaku_bot.cli check-corpus --require-clean  # cek dokumen ganda/kosong setelah dibersihkan
python -m wargaku_bot.cli build-index                   # indeks c256_o50 (K1-K3) dan c512_o100 (K4-K6)
python -m wargaku_bot.cli stats                         # jumlah chunk, token, per siklus (bahan Bab IV)
python -m wargaku_bot.cli ask "Bagaimana cara membatalkan antrean puskesmas?" --config K1 --show-context
```

## 3. Jalankan layanan

```bash
python -m wargaku_bot.cli serve        # http://127.0.0.1:8100 (hanya lokal)
```
Lalu pasang widget di WargaKu: `../laravel/PETUNJUK_INTEGRASI.md`.

## 4. Evaluasi (Bab V)

Isi `eval/questions.csv` (36 butir awal dari daftar kita; semua berstatus `perlu_verifikasi=ya`), lalu:

```bash
python -m eval.check_references --questions eval/questions.csv   # jawaban acuan benar-benar ada di korpus?
python -m eval.run_eval --questions eval/questions.csv --repeats 3   # 648 eksekusi; bisa dilanjutkan bila terputus
python -m eval.score_ragas                                         # 4 metrik RAGAS (butuh requirements-eval.txt + JUDGE_* di .env)
python -m eval.summarize                                           # tabel_konfigurasi.csv, tabel_siklus.csv, pemilihan_konfigurasi.txt
```
Setelah konfigurasi terbaik dipilih, set `DEFAULT_CONFIG=` pada `.env`.

## 5. Keputusan desain (catat di Bab IV, ubah bila tidak sesuai)

- **Basis vektor**: penyimpanan berkas NumPy buatan sendiri (satu folder per ukuran chunk). Alasan: tiga metode pencarian M3
  (dense, sparse, multi-vector) diterapkan dengan rumus resmi BGE-M3 tanpa server tambahan. Ganti bila dosen meminta basis vektor tertentu.
- **Tautan pada jawaban**: LLM wajib menyebut nomor konteks yang dipakai; tautan diambil dari metadata chunk yang dikutip (bukan ditulis LLM).
  Jika tidak ada kutipan, dipakai tautan chunk peringkat 1. Jawaban yang ditolak tidak membawa tautan.
- **Penolakan**: lewat aturan prompt (`STATUS: TOLAK`) dan, opsional, ambang skor per metode (`REFUSAL_MIN_SCORE_*`).
  Log menyimpan skor peringkat 1 sehingga ambang bisa dikalibrasi dari data uji.
- **Satu giliran**: tiap pertanyaan diproses mandiri (tanpa riwayat), sesuai rancangan evaluasi.
- **Data pribadi**: NIK, email, nomor telepon pada pertanyaan disamarkan sebelum LLM dan log. Isi pertanyaan tidak dicatat oleh Laravel.
- **LLM**: tidak dikunci; diatur lewat `.env` (`LLM_PROVIDER`, `LLM_MODEL`, ...). Pilihan harus sama untuk semua konfigurasi.

## 6. Pengujian

`pytest` (17 uji) memakai embedding dan LLM palsu untuk memeriksa chunking, tiga metode pencarian, pipeline, API, log F7,
pencabutan data pribadi, alur evaluasi, dan pemeriksa jawaban acuan. **Belum teruji di sini**: model BGE-M3 asli, LLM asli,
dan pemanggilan RAGAS sungguhan (butuh unduhan model dan kunci API). Jalankan `ask` dan satu putaran kecil `run_eval` lebih dulu.
