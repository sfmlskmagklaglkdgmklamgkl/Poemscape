#!/root/miniconda3/bin/python
# -*- coding: utf-8 -*-
"""A1 · 单次提问：用任一已训练好的模型回答一个问题。

支持模型 (--model):
    teacher-7B            base 教师模型
    teacher-7B-ft         教师 LoRA 微调版（EXP1 用）
    base-1.5B             1.5B 通用基线
    distilled-1.5B        1.5B 蒸馏专家学生（主推产品）
    base-0.5B             0.5B 通用基线
    distilled-0.5B        0.5B 蒸馏专家学生（极简旗帜）

可选 RAG 检索（--rag）：先用 BGE+FAISS 找相关诗词片段作为上下文。

示例：
    python A1_ask_model.py --model distilled-1.5B --question "请解释《静夜思》"
    python A1_ask_model.py --model distilled-1.5B --question "李白《静夜思》表达了什么情感？" --rag
    python A1_ask_model.py --model teacher-7B --question "《登鹳雀楼》运用了什么艺术手法？" --rag --top_k 5
    python A1_ask_model.py --model distilled-1.5B --question "..." --temperature 0.5 --max_new_tokens 1200
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("HF_HUB_OFFLINE", "1")

sys.path.insert(0, str(Path(__file__).parent.parent))
from distill.common import extract_json


PROJECT_ROOT = Path("/root/autodl-tmp/project_root")
MODELS_DIR = PROJECT_ROOT / "models"

MODEL_REGISTRY = {
    "teacher-7B": {
        "base": MODELS_DIR / "Qwen2.5-7B-Instruct",
        "adapter": None,
    },
    "teacher-7B-ft": {
        "base": MODELS_DIR / "Qwen2.5-7B-Instruct",
        "adapter": MODELS_DIR / "teacher-7B-finetuned-lora",
    },
    "base-1.5B": {
        "base": MODELS_DIR / "Qwen2.5-1.5B-Instruct",
        "adapter": None,
    },
    "distilled-1.5B": {
        "base": MODELS_DIR / "Qwen2.5-1.5B-Instruct",
        "adapter": MODELS_DIR / "student-1.5B-poetry-lora",
    },
    "base-0.5B": {
        "base": MODELS_DIR / "Qwen2.5-0.5B-Instruct",
        "adapter": None,
    },
    "distilled-0.5B": {
        "base": MODELS_DIR / "Qwen2.5-0.5B-Instruct",
        "adapter": MODELS_DIR / "student-0.5B-poetry-lora",
    },
}


def load_model(tag: str):
    cfg = MODEL_REGISTRY[tag]
    base = cfg["base"]
    adapter = cfg["adapter"]

    tok_path = adapter if adapter else base
    print(f"[load] tokenizer: {tok_path}", flush=True)
    tok = AutoTokenizer.from_pretrained(str(tok_path), trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    print(f"[load] base model: {base}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(base), dtype=torch.bfloat16, device_map="auto", trust_remote_code=True,
    )
    if adapter:
        print(f"[load] LoRA adapter: {adapter}", flush=True)
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    return tok, model


def retrieve_rag(question: str, top_k: int, index_path: Path, meta_path: Path, encoder_path: Path):
    import faiss
    from sentence_transformers import SentenceTransformer
    print(f"[rag] loading index: {index_path}", flush=True)
    index = faiss.read_index(str(index_path))
    print(f"[rag] loading meta:  {meta_path}", flush=True)
    chunks = []
    with meta_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))
    print(f"[rag] loading encoder: {encoder_path}", flush=True)
    encoder = SentenceTransformer(str(encoder_path))
    emb = encoder.encode([question], normalize_embeddings=True).astype("float32")
    D, I = index.search(emb, max(top_k * 10, 50))
    out = []
    seen_poem = set()
    for s, idx in zip(D[0].tolist(), I[0].tolist()):
        if idx < 0 or idx >= len(chunks):
            continue
        c = chunks[idx]
        pid = (c.get("metadata") or {}).get("poem_id")
        if pid in seen_poem:
            continue
        seen_poem.add(pid)
        out.append({"score": s, **c})
        if len(out) >= top_k:
            break
    return out


def build_context_block(retrieved) -> str:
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


def build_prompt(question: str, context: str | None) -> str:
    if context:
        return f"""你是严谨的古典诗词教学助手。下面是与用户问题相关的检索片段，请综合这些片段回答用户的问题。

【检索到的相关片段】
{context}

【用户问题】
{question}

请按照下面的 JSON 结构输出你的回答，所有字段都是字符串。如果用户问题不需要某个字段，把对应字段填写为"（与本问题无关）"。要求：
- 必须只输出一个 JSON 对象，不要 Markdown 代码块，不要解释。
- poem_id 字段：若可确定参考片段中最相关一首诗，则填该 poem_id；否则空。

{{
  "poem_id": "若有则填，否则空",
  "translation": "白话翻译（如适用）",
  "annotation": "重点字词注释（如适用）",
  "emotion": "情感分析（如适用）",
  "background": "创作背景或一般情境（如适用）",
  "artistic_features": "艺术手法（如适用）",
  "appreciation": "综合赏析或对问题的整体回答"
}}"""
    return f"""你是严谨的古典诗词教学助手。请回答用户的问题。

【用户问题】
{question}

请按照下面的 JSON 结构输出你的回答，所有字段都是字符串。要求：
- 必须只输出一个 JSON 对象，不要 Markdown 代码块，不要解释。
- 如果某字段与问题无关，填写"（与本问题无关）"。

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
    ap = argparse.ArgumentParser(description="单次提问任一已训练模型，可选 RAG。")
    ap.add_argument("--model", required=True, choices=list(MODEL_REGISTRY.keys()),
                    help="模型 tag")
    ap.add_argument("--question", required=True, help="你的问题")
    ap.add_argument("--rag", action="store_true", help="启用 RAG 检索增强")
    ap.add_argument("--top_k", type=int, default=4, help="RAG 检索片段数")
    ap.add_argument("--index", default="data/index/faiss.index")
    ap.add_argument("--meta", default="data/index/chunks_meta.jsonl")
    ap.add_argument("--encoder", default="/root/autodl-tmp/project_root/models/bge-small-zh-v1.5")
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--max_new_tokens", type=int, default=900)
    ap.add_argument("--repetition_penalty", type=float, default=1.05)
    ap.add_argument("--raw", action="store_true", help="同时打印 raw decoded 文本（未解析）")
    args = ap.parse_args()

    # 1. retrieve context if --rag
    context = None
    retrieved = []
    if args.rag:
        retrieved = retrieve_rag(
            args.question, args.top_k,
            Path(args.index), Path(args.meta), Path(args.encoder),
        )
        context = build_context_block(retrieved)

    # 2. load model
    tok, model = load_model(args.model)

    # 3. build prompt
    prompt = build_prompt(args.question, context)
    messages = [
        {"role": "system",
         "content": "你是严谨的古典诗词教学助手。必须只输出合法 JSON 对象。"},
        {"role": "user", "content": prompt},
    ]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok([text], return_tensors="pt").to(model.device)

    # 4. generate
    print(f"\n========== Q ==========", flush=True)
    print(args.question, flush=True)
    if args.rag:
        print(f"\n[检索 top-{args.top_k}]", flush=True)
        for i, c in enumerate(retrieved, 1):
            md = c.get("metadata") or {}
            print(f"  {i}. [{c.get('chunk_type')}] {md.get('title','')} · {md.get('author','')} (score={c['score']:.3f})", flush=True)

    print(f"\n[generating with {args.model}, temp={args.temperature}]...", flush=True)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            do_sample=True if args.temperature > 0 else False,
            repetition_penalty=args.repetition_penalty,
        )
    dt = time.perf_counter() - t0
    raw = tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    n_new = out.shape[1] - inputs.input_ids.shape[1]
    tps = n_new / dt if dt > 0 else 0

    parsed = extract_json(raw)
    print(f"\n========== A ==========", flush=True)
    if parsed:
        print(json.dumps(parsed, ensure_ascii=False, indent=2), flush=True)
    else:
        print("[JSON 解析失败，输出 raw]", flush=True)
        print(raw, flush=True)

    if args.raw and parsed:
        print(f"\n========== RAW ==========", flush=True)
        print(raw, flush=True)

    print(f"\n========== STATS ==========", flush=True)
    print(f"model: {args.model} | rag: {args.rag} | json_ok: {bool(parsed)}", flush=True)
    print(f"gen: {dt*1000:.0f} ms | {n_new} new tokens | {tps:.1f} tok/s", flush=True)


if __name__ == "__main__":
    main()
