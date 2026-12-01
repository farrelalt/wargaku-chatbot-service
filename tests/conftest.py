import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wargaku_bot.settings import Settings  # noqa: E402

DOCS = [
    ("doc-ehealth", "Melahirkan Anak", "E-Health", "Halaman layanan", "Pendaftaran Pasien Online", "https://ehealth.example.go.id/daftar",
     "Pendaftaran pasien online tersedia untuk rumah sakit dan puskesmas.\nPilih sarana kesehatan lalu pilih wilayah puskesmas.\nMenu Batal atau Reprint dipakai untuk membatalkan antrean atau mencetak ulang tiket antrean.\nPendaftaran Catin untuk pemeriksaan kesehatan calon pengantin."),
    ("doc-beasiswa", "Mendaftar Sekolah", "Generasi Emas", "Panduan pengguna", "Juknis Beasiswa Penghafal Al-Quran 2026", "https://dispendik.example.go.id/genmas",
     "Kuota beasiswa jenjang SD sederajat 3 juz adalah 370 orang.\nBeasiswa jenjang TK sederajat 1 juz sebesar Rp100.000 per bulan.\nPendaftaran paling lambat 26 Januari 2026 pukul 16.00 WIB dan tidak dikenakan biaya apa pun."),
    ("doc-sswalfa", "Memulai Berusaha", "SSW Alfa", "Panduan pengguna", "Panduan Penggunaan SSW Alfa", "https://sswalfa.example.go.id/",
     "Daftar akun SSW Alfa dengan nama lengkap, email, username, nomor handphone, dan password.\nKode aktivasi akun sebanyak 8 digit dikirim melalui email.\nBerkas persyaratan yang diunggah maksimal 2 MB.\nBerkas yang pernah disimpan dapat dipilih lagi lewat Pilih dari berkas yang sudah ada."),
]


@pytest.fixture()
def settings(tmp_path):
    corpus = tmp_path / "data" / "corpus"
    (corpus / "raw").mkdir(parents=True)
    (corpus / "clean").mkdir()
    rows = []
    for did, siklus, app, jenis, judul, url, text in DOCS:
        (corpus / "raw" / f"{did}.txt").write_text(text, encoding="utf-8")
        rows.append({"id": did, "siklus": siklus, "aplikasi": app, "jenis_dokumen": jenis, "judul": judul, "url": url,
                     "file": "", "tanggal_pengambilan": "2026-11-28", "periode_berlaku": "", "status": "lolos",
                     "kode_alasan": "", "catatan": ""})
    rows.append({"id": "faq-akun", "siklus": "Pendukung WargaKu", "aplikasi": "WargaKu", "jenis_dokumen": "FAQ",
                 "judul": "FAQ", "url": "https://wargaku.example.go.id/faq", "file": "", "tanggal_pengambilan": "",
                 "periode_berlaku": "", "status": "dikeluarkan", "kode_alasan": "D1", "catatan": ""})
    with (corpus / "metadata.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return Settings(
        data_dir=tmp_path / "data", embedder="fake", embedding_model="fake", embedding_device="cpu",
        embedding_fp16=False, embedding_max_length=512, llm_provider="fake", llm_model="fake", llm_api_key="",
        llm_base_url="", llm_temperature=0.0, llm_max_tokens=100, llm_timeout=5, llm_token_param="max_tokens",
        llm_send_temperature=True, internal_api_key="rahasia", default_config="K1", refusal_min_score={},
        allow_config_override=True, max_question_chars=500, ocr_lang="eng", ocr_mode="scanned",
    )


@pytest.fixture()
def built(settings):
    from wargaku_bot.cli import main

    env = str(settings.data_dir / "none.env")
    import os
    os.environ["BOT_DATA_DIR"] = str(settings.data_dir)
    os.environ["EMBEDDER"] = "fake"
    assert main(["--env", env, "prepare"]) == 0
    assert main(["--env", env, "build-index"]) == 0
    return settings
