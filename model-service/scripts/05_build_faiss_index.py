# -*- coding: utf-8 -*-
"""
构建 FAISS 向量索引。
默认使用 BAAI/bge-small-zh-v1.5。
如果没有联网，请先把模型下载到本地，并通过 --model_name 指向本地目录。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

CHUNKS_PATH = Path("data/processed/rag_chunks.jsonl")
INDEX_DIR = Path("data/index")


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="BAAI/bge-small-zh-v1.5")
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    chunks = list(read_jsonl(CHUNKS_PATH))
    if not chunks:
        raise RuntimeError("rag_chunks.jsonl 为空。")

    model = SentenceTransformer(args.model_name)
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(
        texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    ).astype("float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_DIR / "faiss.index"))
    with (INDEX_DIR / "chunks_meta.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with (INDEX_DIR / "index_config.json").open("w", encoding="utf-8") as f:
        json.dump({"model_name": args.model_name, "dim": dim, "chunks": len(chunks)}, f, ensure_ascii=False, indent=2)
    print(f"索引完成：{INDEX_DIR / 'faiss.index'}，chunks={len(chunks)}，dim={dim}")


if __name__ == "__main__":
    main()
