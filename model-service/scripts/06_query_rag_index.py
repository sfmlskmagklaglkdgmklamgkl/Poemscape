# -*- coding: utf-8 -*-
"""
查询 FAISS RAG 索引。
示例：
python scripts/06_query_rag_index.py --query "这首诗表达了什么情感？" --top_k 5
python scripts/06_query_rag_index.py --query "李白是谁？" --chunk_type author_profile
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

INDEX_DIR = Path("data/index")


def read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--model_name", default=None)
    parser.add_argument("--scope", default=None, help="可选：tang_core / song_extension")
    parser.add_argument("--chunk_type", default=None, help="可选：poem_full / poem_line / author_profile / translation / annotation / emotion / background / artistic_features / appreciation")
    args = parser.parse_args()

    config = json.load((INDEX_DIR / "index_config.json").open("r", encoding="utf-8"))
    model_name = args.model_name or config["model_name"]
    chunks = read_jsonl(INDEX_DIR / "chunks_meta.jsonl")
    index = faiss.read_index(str(INDEX_DIR / "faiss.index"))
    model = SentenceTransformer(model_name)

    q_emb = model.encode([args.query], normalize_embeddings=True).astype("float32")
    # 先多取一些，再按 scope/chunk_type 过滤。
    search_k = min(max(args.top_k * 20, args.top_k), len(chunks))
    scores, ids = index.search(q_emb, search_k)

    results = []
    for score, idx in zip(scores[0], ids[0]):
        if idx < 0:
            continue
        c = chunks[int(idx)]
        if args.scope and c.get("metadata", {}).get("corpus_scope") != args.scope:
            continue
        if args.chunk_type and c.get("chunk_type") != args.chunk_type:
            continue
        results.append((float(score), c))
        if len(results) >= args.top_k:
            break

    print(f"Query: {args.query}")
    print("=" * 80)
    for i, (score, c) in enumerate(results, start=1):
        meta = c.get("metadata", {})
        print(f"[{i}] score={score:.4f} type={c['chunk_type']} title={meta.get('title','')} author={meta.get('author','')} scope={meta.get('corpus_scope','')}")
        print(c["text"][:800].replace("\n", "\n  "))
        print("-" * 80)


if __name__ == "__main__":
    main()
