"""Konfigurasi yang dibandingkan (Tabel III.8 pada proposal)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RagConfig:
    id: str
    chunk_tokens: int
    overlap: int
    retrieval: str  # "dense" | "sparse" | "multivec"
    top_k: int = 5

    @property
    def index_key(self) -> str:
        """K1-K3 berbagi indeks yang sama (ukuran chunk sama), begitu pula K4-K6."""
        return f"c{self.chunk_tokens}_o{self.overlap}"


CONFIGS: dict[str, RagConfig] = {
    "K1": RagConfig("K1", 256, 50, "dense"),
    "K2": RagConfig("K2", 256, 50, "sparse"),
    "K3": RagConfig("K3", 256, 50, "multivec"),
    "K4": RagConfig("K4", 512, 100, "dense"),
    "K5": RagConfig("K5", 512, 100, "sparse"),
    "K6": RagConfig("K6", 512, 100, "multivec"),
}


def get_config(config_id: str) -> RagConfig:
    key = config_id.strip().upper()
    if key not in CONFIGS:
        raise KeyError(f"Konfigurasi '{config_id}' tidak dikenal. Pilihan: {', '.join(CONFIGS)}")
    return CONFIGS[key]


def index_keys() -> list[tuple[str, int, int]]:
    """Daftar unik (index_key, chunk_tokens, overlap)."""
    seen: dict[str, tuple[str, int, int]] = {}
    for cfg in CONFIGS.values():
        seen.setdefault(cfg.index_key, (cfg.index_key, cfg.chunk_tokens, cfg.overlap))
    return list(seen.values())
