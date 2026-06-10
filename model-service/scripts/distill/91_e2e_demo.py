#!/root/miniconda3/bin/python
# -*- coding: utf-8 -*-
"""End-to-end RAG + distilled student demo.

Pipeline:
  user question -> BGE encode -> FAISS top-K -> assemble poem context
                -> distilled student -> structured 7-field JSON output

Writes a markdown report at eval/demo_runs.md showing each demo query, the
retrieved top-3 chunks, and the student's structured analysis.

Usage:
    python 91_e2e_demo.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import faiss
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("HF_HUB_OFFLINE", "1")

sys.path.insert(0, str(Path(__file__).parent.parent))
from distill.common import REQUIRED_FIELDS, extract_json, normalize_output


DEMO_QUESTIONS = [
    # 诗句补全 (line completion / line-to-poem context)
    ("床前明月光，疑是地上霜。 的下两句是什么？", "line_completion"),
    ("举头望明月，下一句是？", "line_completion"),
    # 语义 / 释义
    ("请解释《静夜思》的意思。", "semantic"),
    ("《登鹳雀楼》表达了什么？", "semantic"),
    # 情感
    ("李商隐《乐游原》最后一句的情感是什么？", "emotion"),
    ("孟浩然的《春晓》表现了什么样的心境？", "emotion"),
    # 艺术手法
    ("王之涣《登鹳雀楼》运用了什么艺术手法？", "artistic"),
    ("分析杜甫《春望》的对仗手法。", "artistic"),
    # 诗人背景
    ("李白生活在什么朝代？写诗的风格怎样？", "background"),
    ("白居易的诗歌特点是什么？", "background"),
]


def load_chunks_index(meta_path: Path, index_path: Path):
    print(f"loading FAISS index: {index_path}", flush=True)
    index = faiss.read_index(str(index_path))
    print(f"  ntotal: {index.ntotal}", flush=True)
    print(f"loading chunks meta: {meta_path}", flush=True)
    chunks = []
    t0 = time.time()
    with meta_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))
    t1 = time.time()
    print(f"  loaded {len(chunks)} chunks in {t1-t0:.1f}s", flush=True)
    return index, chunks


def retrieve(query: str, encoder, index, chunks, top_k: int, overfetch: int = 100):
    emb = encoder.encode([query], normalize_embeddings=True).astype("float32")
    D, I = index.search(emb, overfetch)
    out = []
    seen_poem = set()
    for score, idx in zip(D[0].tolist(), I[0].tolist()):
        if idx < 0 or idx >= len(chunks):
            continue
        c = chunks[idx]
        pid = (c.get("metadata") or {}).get("poem_id")
        # dedupe by poem_id so retrieved context spans multiple poems
        if pid in seen_poem:
            continue
        seen_poem.add(pid)
        out.append({"score": score, **c})
        if len(out) >= top_k:
            break
    return out


def build_context_block(retrieved):
    """Render top retrieved chunks as a context block for the LLM."""
    parts = []
    for i, c in enumerate(retrieved, start=1):
        md = c.get("metadata") or {}
        title = md.get("title", "")
        author = md.get("author", "")
        dynasty = md.get("dynasty", "")
        ct = c.get("chunk_type", "")
        text = c.get("text", "")
        parts.append(f"【参考片段 {i} ({ct})】 {title} · {author} · {dynasty}\n{text}")
    return "\n\n".join(parts)


def build_prompt(question: str, context: str) -> str:
    return f"""你是严谨的古典诗词教学助手。下面是与用户问题相关的检索片段，请综合这些片段回答用户的问题。

【检索到的相关片段】
{context}

【用户问题】
{question}

请按照下面的 JSON 结构输出你的回答，所有字段都是字符串。如果用户问题不需要某个字段，把对应字段填写为"（与本问题无关）"或简短说明。要求：
- 必须只输出一个 JSON 对象，不要 Markdown 代码块，不要解释。
- poem_id 字段：如果你能确定参考片段中最相关的一首诗，使用该诗 poem_id 占位；否则填空字符串。

{{
  "poem_id": "若有则填，否则空",
  "translation": "白话翻译（如适用）",
  "annotation": "重点字词注释（如适用）",
  "emotion": "情感分析（如适用）",
  "background": "创作背景或一般情境（如适用）",
  "artistic_features": "艺术手法（如适用）",
  "appreciation": "综合赏析或对问题的整体回答"
}}"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index/faiss.index")
    ap.add_argument("--meta", default="data/index/chunks_meta.jsonl")
    ap.add_argument("--encoder", default="/root/autodl-tmp/project_root/models/bge-small-zh-v1.5")
    ap.add_argument("--base", default="/root/autodl-tmp/project_root/models/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", default="/root/autodl-tmp/project_root/models/student-1.5B-poetry-lora")
    ap.add_argument("--top_k", type=int, default=4)
    ap.add_argument("--out", default="eval/demo_runs.md")
    args = ap.parse_args()

    index, chunks = load_chunks_index(Path(args.meta), Path(args.index))

    print(f"loading encoder: {args.encoder}", flush=True)
    encoder = SentenceTransformer(args.encoder)

    print(f"loading base: {args.base}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.adapter, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True,
    )
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    runs = []
    for q, qtype in DEMO_QUESTIONS:
        print(f"\n==== Q ({qtype}): {q}", flush=True)
        t0 = time.perf_counter()
        retrieved = retrieve(q, encoder, index, chunks, args.top_k)
        t_ret = time.perf_counter()
        context = build_context_block(retrieved)
        prompt = build_prompt(q, context)
        messages = [
            {"role": "system",
             "content": "你是严谨的古典诗词教学助手。必须只输出合法 JSON 对象。"},
            {"role": "user", "content": prompt},
        ]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok([text], return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=900,
                temperature=0.1, top_p=0.9, do_sample=True,
                repetition_penalty=1.05,
            )
        raw = tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        t_gen = time.perf_counter()
        parsed = extract_json(raw)
        runs.append({
            "question": q,
            "qtype": qtype,
            "retrieval_ms": (t_ret - t0) * 1000,
            "generation_ms": (t_gen - t_ret) * 1000,
            "retrieved": retrieved,
            "raw": raw,
            "parsed": parsed,
        })
        print(f"  retrieved {len(retrieved)} chunks in {(t_ret-t0)*1000:.0f}ms; generated in {(t_gen-t_ret)*1000:.0f}ms; json_ok={bool(parsed)}", flush=True)

    # Write markdown report
    md = ["# 端到端 RAG + distilled-1.5B Demo 报告\n",
          "**Encoder**: BAAI/bge-small-zh-v1.5 (BGE 中文小模型) + FAISS IndexFlatIP",
          "**Student**: Qwen2.5-1.5B-Instruct + LoRA poetry-distill 适配器",
          "**检索策略**: top-K 按 poem_id 去重",
          f"**top_K = {args.top_k}**\n",
          "## 总览\n",
          f"| # | Q (前40字) | 类别 | retrieve ms | gen ms | JSON ok |",
          f"|---|---|---|---|---|---|"]
    for i, r in enumerate(runs, 1):
        q_disp = r['question'][:40] + ("…" if len(r['question']) > 40 else "")
        md.append(f"| {i} | {q_disp} | {r['qtype']} | {r['retrieval_ms']:.0f} | {r['generation_ms']:.0f} | {'✓' if r['parsed'] else '✗'} |")
    md.append("")
    for i, r in enumerate(runs, 1):
        md.append(f"\n## Q{i}: {r['question']}\n")
        md.append(f"**类别**: {r['qtype']} · retrieve {r['retrieval_ms']:.0f}ms · gen {r['generation_ms']:.0f}ms · json_ok {'✓' if r['parsed'] else '✗'}\n")
        md.append("### 检索结果（top-3）")
        for j, c in enumerate(r["retrieved"][:3], 1):
            md_meta = c.get("metadata") or {}
            md.append(f"- **{j}** [{c.get('chunk_type','')}] {md_meta.get('title','')} · {md_meta.get('author','')} · {md_meta.get('dynasty','')} (score={c['score']:.3f})")
            txt = (c.get("text", "") or "")[:120].replace("\n", " ")
            md.append(f"  > {txt}{'…' if len(c.get('text','')) > 120 else ''}")
        md.append("")
        md.append("### 学生模型输出")
        if r["parsed"]:
            md.append("```json")
            md.append(json.dumps(r["parsed"], ensure_ascii=False, indent=2))
            md.append("```")
        else:
            md.append("**JSON parse 失败**, raw output:")
            md.append("```")
            md.append(r["raw"][:1500])
            md.append("```")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(md), encoding="utf-8")
    print(f"\nwrote {args.out}", flush=True)

    # Stats summary
    ok = sum(1 for r in runs if r["parsed"])
    avg_ret = sum(r["retrieval_ms"] for r in runs) / max(len(runs), 1)
    avg_gen = sum(r["generation_ms"] for r in runs) / max(len(runs), 1)
    print(f"\n==== DEMO SUMMARY ====")
    print(f"queries: {len(runs)} | json_ok: {ok}/{len(runs)} | avg retrieve: {avg_ret:.0f}ms | avg gen: {avg_gen:.0f}ms")


if __name__ == "__main__":
    main()
