"""Alur Naive RAG: pertanyaan -> embedding -> pencarian -> prompt -> LLM -> jawaban + tautan."""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field

from .configs import RagConfig, get_config
from .logging_f7 import QueryLogger
from .pii import redact_user_text
from .prompt import REFUSAL_TEXT, SYSTEM_PROMPT, build_user_prompt, parse_output
from .store import IndexStore

PII_NOTICE = ("Mohon jangan mengirim data pribadi (NIK, nomor telepon, email) ke chatbot. "
              "Data tersebut sudah dihapus dari pertanyaan Anda.")


@dataclass
class AnswerResult:
    request_id: str
    config: str
    question: str  # sudah disamarkan
    answer: str
    refused: bool
    refused_by: str | None  # "llm" | "ambang" | None
    sources: list[dict]
    contexts: list[dict]
    latency_s: float
    timing: dict
    llm_model: str | None
    format_ok: bool
    notice: str | None = None
    pii_found: list[str] = field(default_factory=list)
    usage: dict = field(default_factory=dict)


class RAGPipeline:
    def __init__(self, settings, embedder, llm, logger: QueryLogger | None = None) -> None:
        self.settings = settings
        self.embedder = embedder
        self.llm = llm
        self.logger = logger
        self._stores: dict[str, IndexStore] = {}
        self._lock = threading.Lock()

    def store_for(self, cfg: RagConfig) -> IndexStore:
        with self._lock:
            if cfg.index_key not in self._stores:
                self._stores[cfg.index_key] = IndexStore.load(self.settings.index_dir / cfg.index_key)
            return self._stores[cfg.index_key]

    def loaded_indexes(self) -> dict[str, int]:
        return {k: len(v) for k, v in self._stores.items()}

    def answer(self, question: str, config_id: str | None = None, session_id: str | None = None,
               log: bool = True) -> AnswerResult:
        t0 = time.perf_counter()
        cfg = get_config(config_id or self.settings.default_config)
        request_id = uuid.uuid4().hex[:12]
        clean_q, pii = redact_user_text(question.strip())
        notice = PII_NOTICE if pii else None

        store = self.store_for(cfg)
        t1 = time.perf_counter()
        q_enc = self.embedder.encode([clean_q])
        hits_raw = store.search(q_enc, cfg.retrieval, cfg.top_k)
        t2 = time.perf_counter()

        contexts = []
        for rank, (idx, score) in enumerate(hits_raw, start=1):
            c = store.chunks[idx]
            contexts.append({"rank": rank, "chunk_id": c["id"], "doc_id": c["doc_id"], "score": round(score, 5),
                             "text": c["text"], "url": c["url"], "aplikasi": c["aplikasi"], "judul": c["judul"],
                             "siklus": c["siklus"], "periode_berlaku": c.get("periode_berlaku", "")})

        threshold = self.settings.refusal_min_score.get(cfg.retrieval)
        refused_by = None
        llm_model = None
        format_ok = True
        usage: dict = {}
        sources: list[dict] = []
        t_llm0 = time.perf_counter()
        if threshold is not None and (not contexts or contexts[0]["score"] < threshold):
            answer_text, refused, refused_by = REFUSAL_TEXT, True, "ambang"
        else:
            res = self.llm.generate(SYSTEM_PROMPT, build_user_prompt(clean_q, contexts))
            llm_model = res.model
            usage = {"prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens}
            parsed = parse_output(res.text, len(contexts))
            format_ok = parsed.format_ok
            answer_text = parsed.answer
            refused = parsed.status == "TOLAK"
            if refused:
                refused_by = "llm"
            else:
                ids = parsed.source_ids or ([1] if contexts else [])
                seen: set[str] = set()
                for n in ids:  # tautan diambil dari metadata chunk yang dikutip
                    c = contexts[n - 1]
                    if c["url"] not in seen:
                        seen.add(c["url"])
                        sources.append({"title": f"{c['aplikasi']} - {c['judul']}", "url": c["url"],
                                        "aplikasi": c["aplikasi"]})
        t3 = time.perf_counter()

        result = AnswerResult(
            request_id=request_id, config=cfg.id, question=clean_q, answer=answer_text, refused=refused,
            refused_by=refused_by, sources=sources, contexts=contexts, latency_s=round(t3 - t0, 4),
            timing={"embed_search_s": round(t2 - t1, 4), "generate_s": round(t3 - t_llm0, 4)},
            llm_model=llm_model, format_ok=format_ok, notice=notice, pii_found=pii, usage=usage,
        )
        if log and self.logger:
            self.logger.write({
                "request_id": request_id, "session": self.logger.session_hash(session_id), "config": cfg.id,
                "question": clean_q, "pii_found": pii, "refused": refused, "refused_by": refused_by,
                "answer": answer_text, "sources": [s["url"] for s in sources],
                "contexts": [{k: c[k] for k in ("rank", "chunk_id", "score", "url")} | {"text": c["text"][:2000]}
                             for c in contexts],
                "latency_s": result.latency_s, "timing": result.timing, "llm_model": llm_model,
                "embedder": getattr(self.embedder, "name", None), "format_ok": format_ok, "usage": usage,
            })
        return result


def build_pipeline(settings) -> RAGPipeline:
    from .embedders import make_embedder
    from .llm import make_llm

    logger = QueryLogger(settings.log_dir / "queries.jsonl")
    return RAGPipeline(settings, make_embedder(settings), make_llm(settings), logger)
