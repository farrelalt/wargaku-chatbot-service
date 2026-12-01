"""Hitung empat metrik RAGAS untuk hasil run_eval (subbab 3.4.1).

Memakai SATU LLM penilai dan SATU model embedding yang sama untuk semua konfigurasi
(dicatat pada Bab IV). Hanya pertanyaan dalam cakupan yang dinilai RAGAS; pertanyaan di luar
cakupan dinilai lewat 'ketepatan penolakan' pada summarize.py.

Kebutuhan: pip install -r requirements-eval.txt  (ragas 0.2.x, langchain-openai, langchain-huggingface)
.env: JUDGE_LLM_MODEL, JUDGE_API_KEY, JUDGE_BASE_URL (opsional), JUDGE_EMBEDDING (bge-m3 | openai:<model>)
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

from wargaku_bot.settings import Settings, load_dotenv

from .common import METRICS, read_jsonl, run_key

RAGAS_COLUMNS = {  # nama kolom keluaran ragas -> nama metrik kita
    "faithfulness": "faithfulness",
    "answer_relevancy": "answer_relevancy",
    "llm_context_precision_with_reference": "context_precision",
    "context_recall": "context_recall",
}


def build_judge():
    try:
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
    except ImportError as exc:
        raise SystemExit("Paket evaluasi belum terpasang: pip install -r requirements-eval.txt") from exc

    model = os.environ.get("JUDGE_LLM_MODEL", "")
    if not model:
        raise SystemExit("JUDGE_LLM_MODEL belum diisi pada .env")
    llm = ChatOpenAI(model=model, api_key=os.environ.get("JUDGE_API_KEY", ""), temperature=0,
                     base_url=os.environ.get("JUDGE_BASE_URL") or None)
    emb_spec = os.environ.get("JUDGE_EMBEDDING", "bge-m3")
    if emb_spec.startswith("openai:"):
        emb = OpenAIEmbeddings(model=emb_spec.split(":", 1)[1], api_key=os.environ.get("JUDGE_API_KEY", ""),
                               base_url=os.environ.get("JUDGE_BASE_URL") or None)
    else:
        from langchain_huggingface import HuggingFaceEmbeddings

        emb = HuggingFaceEmbeddings(model_name="BAAI/bge-m3" if emb_spec == "bge-m3" else emb_spec)
    return LangchainLLMWrapper(llm), LangchainEmbeddingsWrapper(emb), model, emb_spec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default=".env")
    ap.add_argument("--runs", default=None)
    ap.add_argument("--out", default=None, help="default: <data>/eval/scores.csv")
    ap.add_argument("--batch", type=int, default=30, help="jumlah eksekusi per batch (hemat jika terputus)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)

    load_dotenv(args.env)
    settings = Settings.from_env(args.env)
    runs_path = Path(args.runs) if args.runs else settings.eval_dir / "runs.jsonl"
    out = Path(args.out) if args.out else settings.eval_dir / "scores.csv"

    runs = [r for r in read_jsonl(runs_path) if r["in_scope"]]
    done = set()
    if out.exists():
        with out.open(encoding="utf-8", newline="") as fh:
            done = {r["key"] for r in csv.DictReader(fh)}
    todo = [r for r in runs if run_key(r) not in done]
    print(f"{len(runs)} eksekusi dalam cakupan; {len(todo)} belum dinilai.")
    if not todo:
        return 0

    from ragas import EvaluationDataset, RunConfig, evaluate
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy

    llm, emb, judge_model, judge_emb = build_judge()
    metrics = [Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithReference(), LLMContextRecall()]
    new_file = not out.exists()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["key", "qid", "config", "rep", *METRICS, "judge_llm", "judge_embedding"])
        if new_file:
            w.writeheader()
        for i in range(0, len(todo), args.batch):
            batch = todo[i:i + args.batch]
            ds = EvaluationDataset.from_list([
                {"user_input": r["question"], "response": r["answer"],
                 "retrieved_contexts": r["contexts"], "reference": r["reference"]} for r in batch])
            result = evaluate(ds, metrics=metrics, llm=llm, embeddings=emb,
                              run_config=RunConfig(timeout=180, max_workers=args.workers), show_progress=False)
            df = result.to_pandas()
            for r, (_, row) in zip(batch, df.iterrows()):
                vals = {ours: row.get(theirs) for theirs, ours in RAGAS_COLUMNS.items()}
                w.writerow({"key": run_key(r), "qid": r["qid"], "config": r["config"], "rep": r["rep"],
                            **{k: ("" if v != v else f"{float(v):.4f}") for k, v in vals.items()},
                            "judge_llm": judge_model, "judge_embedding": judge_emb})
            fh.flush()
            print(f"  batch {i // args.batch + 1}: {len(batch)} dinilai")
    return 0


if __name__ == "__main__":
    sys.exit(main())
