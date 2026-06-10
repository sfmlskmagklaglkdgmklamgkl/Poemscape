# -*- coding: utf-8 -*-
"""
根据 poems_enriched.jsonl 和 authors_clean.jsonl 生成最终 RAG chunks。
输出：data/processed/rag_chunks.jsonl
"""
from __future__ import annotations

import json
from pathlib import Path

POEMS_PATH = Path("data/processed/poems_enriched.jsonl")
AUTHORS_PATH = Path("data/processed/authors_clean.jsonl")
OUT_PATH = Path("data/processed/rag_chunks.jsonl")

ENRICH_FIELDS = {
    "translation": "现代文翻译",
    "annotation": "字词注释",
    "emotion": "情感分析",
    "background": "创作背景",
    "artistic_features": "艺术手法",
    "appreciation": "整体赏析",
}


def read_jsonl(path: Path):
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def add_chunk(chunks: list[dict], doc_id: str, chunk_type: str, text: str, metadata: dict) -> None:
    text = str(text).strip()
    if not text:
        return
    chunks.append({
        "doc_id": doc_id,
        "chunk_type": chunk_type,
        "text": text,
        "metadata": metadata,
    })


def main() -> None:
    poems = read_jsonl(POEMS_PATH)
    if not poems:
        raise FileNotFoundError("未找到 data/processed/poems_enriched.jsonl，请先运行 03_merge_enrichment_outputs.py")

    authors = read_jsonl(AUTHORS_PATH)

    chunks = []

    for p in poems:
        tags = p.get("tags", [])
        if not isinstance(tags, list):
            tags = []
        tag_text = "、".join(tags) if tags else ""

        meta = {
            "poem_id": p["poem_id"],
            "title": p["title"],
            "author": p["author"],
            "dynasty": p["dynasty"],
            "corpus_scope": p["corpus_scope"],
            "source_file_type": p.get("source_file_type", ""),
            "is_enriched": p.get("is_enriched", False),
            "tags": tags,
            "is_tang300": p.get("is_tang300", False),
        }

        full_text = f"题目：{p['title']}\n作者：{p['author']}\n朝代：{p['dynasty']}"
        if tag_text:
            full_text += f"\n标签：{tag_text}"
        full_text += f"\n原文：\n{p['content']}"

        add_chunk(
            chunks,
            f"{p['poem_id']}::poem_full",
            "poem_full",
            full_text,
            meta,
        )

        for idx, line in enumerate(p.get("paragraphs", []), start=1):
            line_text = f"题目：{p['title']}\n作者：{p['author']}\n朝代：{p['dynasty']}"
            if tag_text:
                line_text += f"\n标签：{tag_text}"
            line_text += f"\n第{idx}句：{line}"

            add_chunk(
                chunks,
                f"{p['poem_id']}::line::{idx}",
                "poem_line",
                line_text,
                {**meta, "line_no": idx},
            )

        for field, label in ENRICH_FIELDS.items():
            value = p.get(field, "")
            enrich_text = f"题目：{p['title']}\n作者：{p['author']}\n朝代：{p['dynasty']}"
            if tag_text:
                enrich_text += f"\n标签：{tag_text}"
            enrich_text += f"\n{label}：{value}"

            add_chunk(
                chunks,
                f"{p['poem_id']}::{field}",
                field,
                enrich_text,
                {**meta, "field": field},
            )

    for a in authors:
        if not a.get("desc"):
            continue
        add_chunk(
            chunks,
            f"author::{a['author_id']}",
            "author_profile",
            f"作者：{a['name']}\n朝代：{a['dynasty']}\n简介：{a['desc']}",
            {
                "author_id": a["author_id"],
                "author": a["name"],
                "dynasty": a["dynasty"],
                "source": a["source"],
            },
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for row in chunks:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"RAG chunks 已生成：{OUT_PATH}，共 {len(chunks)} 条")
    print("下一步：python scripts/05_build_faiss_index.py")


if __name__ == "__main__":
    main()