import numpy as np
import pytest

from wargaku_bot.chunking import chunk_text
from wargaku_bot.clean import clean_text
from wargaku_bot.configs import CONFIGS, get_config, index_keys
from wargaku_bot.corpus import check_corpus
from wargaku_bot.embedders import FakeEmbedder
from wargaku_bot.pii import redact_user_text
from wargaku_bot.prompt import parse_output
from wargaku_bot.tokenization import WhitespaceTokenizer


def test_configs_match_tabel_iii_8():
    assert len(CONFIGS) == 6
    assert [(c.chunk_tokens, c.overlap, c.retrieval, c.top_k) for c in CONFIGS.values()] == [
        (256, 50, "dense", 5), (256, 50, "sparse", 5), (256, 50, "multivec", 5),
        (512, 100, "dense", 5), (512, 100, "sparse", 5), (512, 100, "multivec", 5)]
    assert [k for k, _, _ in index_keys()] == ["c256_o50", "c512_o100"]
    with pytest.raises(KeyError):
        get_config("K9")


def test_chunk_size_and_overlap():
    tok = WhitespaceTokenizer()
    text = "\n".join(" ".join(f"w{i}_{j}" for j in range(10)) for i in range(40))  # 40 baris x 10 token
    chunks = chunk_text(text, tok, size=100, overlap=20)
    assert len(chunks) > 3
    assert all(tok.count(c) <= 100 for c in chunks)
    # overlap: baris terakhir chunk i muncul lagi di awal chunk i+1
    for a, b in zip(chunks, chunks[1:]):
        assert a.split("\n")[-1] in b.split("\n")
    assert "w0_0" in chunks[0] and "w39_9" in chunks[-1]


def test_chunk_long_line_is_split():
    tok = WhitespaceTokenizer()
    chunks = chunk_text(" ".join(f"k{i}" for i in range(1000)), tok, size=256, overlap=50)
    assert all(tok.count(c) <= 256 for c in chunks)
    assert len(chunks) >= 4


def test_chunk_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_text("a b c", WhitespaceTokenizer(), 10, 10)


def test_clean_text_redacts_and_drops():
    raw = "Lewati ke konten\nHalo  dunia\nHalo  dunia\nNIK 3578012345678901 dan a@gmail.com\nhubungi dispendik@surabaya.go.id\nCopyright © 2026 X"
    out = clean_text(raw)
    assert "Lewati" not in out and "Copyright" not in out
    assert out.count("Halo dunia") == 1
    assert "[NIK dihapus]" in out and "[email dihapus]" in out
    assert "dispendik@surabaya.go.id" in out


def test_pii_redaction():
    t, found = redact_user_text("NIK saya 3578012345678901, hp 081234567890, email a@b.com")
    assert "3578012345678901" not in t and "081234567890" not in t and "a@b.com" not in t
    assert set(found) >= {"nik", "telepon", "email"}
    assert redact_user_text("Berapa kuota 370 orang?")[1] == []


def test_parse_output():
    p = parse_output("STATUS: JAWAB\nJAWABAN: Kuota 370 orang.\nSUMBER: 2, 9, 1", 3)
    assert p.status == "JAWAB" and p.answer == "Kuota 370 orang." and p.source_ids == [2, 1] and p.format_ok
    t = parse_output("STATUS: TOLAK\nJAWABAN: Tidak ada.\nSUMBER: 1", 3)
    assert t.status == "TOLAK" and t.source_ids == []
    loose = parse_output("Jawaban bebas tanpa format", 3)
    assert loose.status == "JAWAB" and not loose.format_ok


def test_store_modes_find_right_chunk(built):
    from wargaku_bot.store import IndexStore

    store = IndexStore.load(built.index_dir / "c256_o50")
    emb = FakeEmbedder()
    q = emb.encode(["berapa kuota beasiswa SD 3 juz"])
    for mode in ("dense", "sparse", "multivec"):
        top = store.search(q, mode, 3)
        assert store.chunks[top[0][0]]["doc_id"] == "doc-beasiswa", mode
        assert top[0][1] >= top[1][1]
    q2 = emb.encode(["kode aktivasi akun SSW Alfa berapa digit"])
    for mode in ("dense", "sparse", "multivec"):
        assert store.chunks[store.search(q2, mode, 1)[0][0]]["doc_id"] == "doc-sswalfa", mode


def test_check_corpus(settings):
    rep = check_corpus(settings.corpus_dir)
    assert rep.ok and rep.per_status == {"lolos": 3, "dikeluarkan": 1}
    (settings.corpus_dir / "raw" / "doc-ehealth.txt").unlink()
    rep = check_corpus(settings.corpus_dir)
    assert not rep.ok and any("doc-ehealth" in p for p in rep.problems)
