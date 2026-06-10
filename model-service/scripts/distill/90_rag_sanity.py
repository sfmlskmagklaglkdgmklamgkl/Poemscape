#!/root/miniconda3/bin/python
# -*- coding: utf-8 -*-
"""RAG retrieval sanity check.

For each of 200 rag_eval_questions, embed the question, search top-K in FAISS,
record whether the target_poem_id appears in the retrieved chunks (any chunk_type).
Report Recall@1/5/10 per task_type and overall, plus median retrieval latency.

Output: eval/rag_sanity_summary.json + a markdown summary written to stdout.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import faiss
import numpy as np


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="data/processed/rag_eval_questions.jsonl")
    ap.add_argument("--index", default="data/index/faiss.index")
    ap.add_argument("--meta", default="data/index/chunks_meta.jsonl")
    ap.add_argument("--config", default="data/index/index_config.json")
    ap.add_argument("--out", default="eval/rag_sanity_summary.json")
    ap.add_argument("--ks", type=str, default="1,3,5,10,20")
    ap.add_argument("--top_k_search", type=int, default=50,
                    help="how many to retrieve from FAISS before scoring")
    args = ap.parse_args()

    ks = [int(k) for k in args.ks.split(",")]
    K_search = max(args.top_k_search, max(ks))

    print(f"loading config: {args.config}", flush=True)
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    print(f"  config: {cfg}", flush=True)

    embedding_model = cfg.get("model_name", "BAAI/bge-small-zh-v1.5")

    print(f"loading FAISS index: {args.index}", flush=True)
    index = faiss.read_index(args.index)
    print(f"  ntotal: {index.ntotal}", flush=True)

    # Lazy load of chunks metadata so we have poem_id per row index
    print(f"loading chunks_meta: {args.meta} (large file)", flush=True)
    t0 = time.time()
    chunk_poem_ids = []  # ordered list matching FAISS row order
    with Path(args.meta).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            md = r.get("metadata") or {}
            chunk_poem_ids.append(str(md.get("poem_id", "")))
    t1 = time.time()
    print(f"  loaded {len(chunk_poem_ids)} chunks in {t1-t0:.1f}s", flush=True)

    if len(chunk_poem_ids) != index.ntotal:
        print(f"  WARNING: meta count {len(chunk_poem_ids)} != index.ntotal {index.ntotal}", flush=True)

    print(f"loading embedding model: {embedding_model}", flush=True)
    # Try local path first
    local_path = "/root/autodl-tmp/project_root/models/bge-small-zh-v1.5"
    use_path = local_path if Path(local_path).exists() else embedding_model
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(use_path)
    print(f"  encoder ready: {use_path}", flush=True)

    questions = load_jsonl(Path(args.questions))
    print(f"questions: {len(questions)}", flush=True)

    per_q_results = []
    latencies_ms = []

    for i, q in enumerate(questions):
        text = q.get("question", "")
        target = str(q.get("target_poem_id", ""))
        task_type = q.get("task_type", "")

        t_enc0 = time.perf_counter()
        emb = enc.encode([text], normalize_embeddings=True).astype("float32")
        t_enc1 = time.perf_counter()

        t_search0 = time.perf_counter()
        D, I = index.search(emb, K_search)
        t_search1 = time.perf_counter()
        total_ms = (t_search1 - t_enc0) * 1000
        latencies_ms.append(total_ms)

        retrieved_pids = [chunk_poem_ids[idx] for idx in I[0] if 0 <= idx < len(chunk_poem_ids)]
        first_hit_rank = None
        for r, pid in enumerate(retrieved_pids):
            if pid == target:
                first_hit_rank = r + 1  # 1-based
                break

        per_q_results.append({
            "i": i, "task_type": task_type, "target": target,
            "first_hit_rank": first_hit_rank,
            "encode_ms": (t_enc1 - t_enc0) * 1000,
            "search_ms": (t_search1 - t_search0) * 1000,
            "total_ms": total_ms,
        })

        if (i + 1) % 25 == 0:
            print(f"  [{i+1}/{len(questions)}] last total_ms={total_ms:.1f}", flush=True)

    # Aggregate
    by_type = defaultdict(list)
    for r in per_q_results:
        by_type[r["task_type"]].append(r)
    by_type["overall"] = per_q_results

    def recall_at_k(rows, k):
        hits = sum(1 for r in rows if r["first_hit_rank"] is not None and r["first_hit_rank"] <= k)
        return hits / max(len(rows), 1)

    summary = {
        "n_questions": len(per_q_results),
        "embedding_model": use_path,
        "index_ntotal": index.ntotal,
        "latency_ms": {
            "mean": statistics.mean(latencies_ms),
            "p50": statistics.median(latencies_ms),
            "p95": sorted(latencies_ms)[int(0.95 * len(latencies_ms))] if latencies_ms else None,
            "min": min(latencies_ms) if latencies_ms else None,
            "max": max(latencies_ms) if latencies_ms else None,
        },
        "recall": {},
    }
    for ttype, rows in by_type.items():
        summary["recall"][ttype] = {
            "n": len(rows),
            **{f"@{k}": recall_at_k(rows, k) for k in ks},
        }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print()
    print("==== RAG SANITY SUMMARY ====")
    print(f"questions: {summary['n_questions']}, index ntotal: {summary['index_ntotal']}")
    print(f"latency ms: mean={summary['latency_ms']['mean']:.1f}  p50={summary['latency_ms']['p50']:.1f}  p95={summary['latency_ms']['p95']:.1f}")
    print()
    print(f"{'task_type':22s}  n     " + "  ".join(f"R@{k:<4d}" for k in ks))
    for ttype in ["author_lookup", "line_to_title", "analysis_generation", "overall"]:
        if ttype in summary["recall"]:
            r = summary["recall"][ttype]
            print(f"{ttype:22s}  {r['n']:<4d}  " + "  ".join(f"{r[f'@{k}']:.3f}" for k in ks))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
