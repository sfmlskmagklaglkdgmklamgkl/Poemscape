#!/root/miniconda3/bin/python
# -*- coding: utf-8 -*-
"""A2 · 同一题多模型并排：把同一个问题分别送给多个模型，输出 markdown 对比表。

支持的 model tag 与 A1_ask_model.py 完全一致。

示例：
    # 全 5 模型对比一道题，写入默认 eval/compare_<timestamp>.md
    python A2_compare_models.py --question "请解释《静夜思》" --models all

    # 只比 distilled 系列 vs 教师
    python A2_compare_models.py --question "李白《静夜思》表达了什么情感？" \
        --models teacher-7B distilled-1.5B distilled-0.5B

    # 带 RAG
    python A2_compare_models.py --question "《登鹳雀楼》运用了什么艺术手法？" \
        --models teacher-7B distilled-1.5B base-1.5B --rag

注意：模型按顺序逐一加载、推理、释放显存，因此 7B 也能在 32G 显卡上跑。
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("HF_HUB_OFFLINE", "1")

sys.path.insert(0, str(Path(__file__).parent.parent))
from distill.common import extract_json, REQUIRED_FIELDS


PROJECT_ROOT = Path("/root/autodl-tmp/project_root")
MODELS_DIR = PROJECT_ROOT / "models"

MODEL_REGISTRY = {
    "teacher-7B": {"base": MODELS_DIR / "Qwen2.5-7B-Instruct", "adapter": None},
    "teacher-7B-ft": {"base": MODELS_DIR / "Qwen2.5-7B-Instruct",
                      "adapter": MODELS_DIR / "teacher-7B-finetuned-lora"},
    "base-1.5B": {"base": MODELS_DIR / "Qwen2.5-1.5B-Instruct", "adapter": None},
    "distilled-1.5B": {"base": MODELS_DIR / "Qwen2.5-1.5B-Instruct",
                       "adapter": MODELS_DIR / "student-1.5B-poetry-lora"},
    "base-0.5B": {"base": MODELS_DIR / "Qwen2.5-0.5B-Instruct", "adapter": None},
    "distilled-0.5B": {"base": MODELS_DIR / "Qwen2.5-0.5B-Instruct",
                       "adapter": MODELS_DIR / "student-0.5B-poetry-lora"},
}

ALL_MODELS = ["teacher-7B", "teacher-7B-ft", "base-1.5B", "distilled-1.5B",
              "base-0.5B", "distilled-0.5B"]


def load_model(tag: str):
    cfg = MODEL_REGISTRY[tag]
    base, adapter = cfg["base"], cfg["adapter"]
    tok_path = adapter if adapter else base
    tok = AutoTokenizer.from_pretrained(str(tok_path), trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        str(base), dtype=torch.bfloat16, device_map="auto", trust_remote_code=True,
    )
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    return tok, model


def free_model(model):
    try:
        del model
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def retrieve_rag(question: str, top_k: int, index_path: Path, meta_path: Path, encoder_path: Path):
    import faiss
    from sentence_transformers import SentenceTransformer
    index = faiss.read_index(str(index_path))
    chunks = []
    with meta_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))
    encoder = SentenceTransformer(str(encoder_path))
    emb = encoder.encode([question], normalize_embeddings=True).astype("float32")
    D, I = index.search(emb, max(top_k * 10, 50))
    out, seen = [], set()
    for s, idx in zip(D[0].tolist(), I[0].tolist()):
        if idx < 0 or idx >= len(chunks):
            continue
        c = chunks[idx]
        pid = (c.get("metadata") or {}).get("poem_id")
        if pid in seen:
            continue
        seen.add(pid)
        out.append({"score": s, **c})
        if len(out) >= top_k:
            break
    return out


def build_context_block(retrieved) -> str:
    parts = []
    for i, c in enumerate(retrieved, start=1):
        md = c.get("metadata") or {}
        parts.append(
            f"【参考片段 {i} ({c.get('chunk_type','')})】 "
            f"{md.get('title','')} · {md.get('author','')} · {md.get('dynasty','')}\n"
            f"{c.get('text','')}"
        )
    return "\n\n".join(parts)


def build_prompt(question: str, context: str | None) -> str:
    if context:
        return f"""你是严谨的古典诗词教学助手。下面是与用户问题相关的检索片段，请综合这些片段回答用户的问题。

【检索到的相关片段】
{context}

【用户问题】
{question}

请按照下面的 JSON 结构输出你的回答，所有字段都是字符串。若字段与问题无关填"（与本问题无关）"。
- 必须只输出一个 JSON 对象，不要 Markdown 代码块，不要解释。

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

请按照下面的 JSON 结构输出你的回答，所有字段都是字符串。若字段与问题无关填"（与本问题无关）"。
- 必须只输出一个 JSON 对象，不要 Markdown 代码块，不要解释。

{{
  "poem_id": "若有则填，否则空",
  "translation": "白话翻译（如适用）",
  "annotation": "重点字词注释（如适用）",
  "emotion": "情感分析（如适用）",
  "background": "创作背景或一般情境（如适用）",
  "artistic_features": "艺术手法（如适用）",
  "appreciation": "综合赏析或对问题的整体回答"
}}"""


def run_one(tag: str, prompt: str, temperature: float, top_p: float,
            max_new_tokens: int, repetition_penalty: float):
    print(f"\n---- [{tag}] loading...", flush=True)
    tok, model = load_model(tag)
    messages = [
        {"role": "system",
         "content": "你是严谨的古典诗词教学助手。必须只输出合法 JSON 对象。"},
        {"role": "user", "content": prompt},
    ]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok([text], return_tensors="pt").to(model.device)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True if temperature > 0 else False,
            repetition_penalty=repetition_penalty,
        )
    dt = time.perf_counter() - t0
    raw = tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    n_new = out.shape[1] - inputs.input_ids.shape[1]
    parsed = extract_json(raw)
    peak_gb = torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    print(f"---- [{tag}] gen {dt*1000:.0f}ms, {n_new} tok, json_ok={bool(parsed)}, peak_vram={peak_gb:.1f}GB", flush=True)
    free_model(model)
    return {
        "tag": tag,
        "raw": raw,
        "parsed": parsed,
        "gen_ms": dt * 1000,
        "n_tokens": n_new,
        "tok_per_sec": n_new / dt if dt > 0 else 0,
        "peak_vram_gb": peak_gb,
    }


def render_markdown(question: str, rag: bool, retrieved, results, params: dict) -> str:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    md = [f"# 模型对比：{question}\n",
          f"**生成时间**: {ts}",
          f"**RAG**: {'开启 (top_' + str(params['top_k']) + ')' if rag else '关闭'}",
          f"**采样参数**: temperature={params['temperature']}, top_p={params['top_p']}, "
          f"max_new_tokens={params['max_new_tokens']}, rep_penalty={params['repetition_penalty']}",
          ""]

    if rag and retrieved:
        md.append("## 检索到的参考片段（top-K，按 poem_id 去重）\n")
        for i, c in enumerate(retrieved, 1):
            m = c.get("metadata") or {}
            txt = (c.get("text", "") or "")[:120].replace("\n", " ")
            md.append(f"- **{i}** [{c.get('chunk_type','')}] {m.get('title','')} · "
                      f"{m.get('author','')} · {m.get('dynasty','')} (score={c['score']:.3f})")
            md.append(f"  > {txt}{'…' if len(c.get('text','')) > 120 else ''}")
        md.append("")

    # 速度/资源对比表
    md.append("## 速度 / 资源对比")
    md.append("| Model | gen_ms | tokens | tok/s | peak VRAM (GB) | JSON ok |")
    md.append("|---|---|---|---|---|---|")
    for r in results:
        md.append(f"| {r['tag']} | {r['gen_ms']:.0f} | {r['n_tokens']} | "
                  f"{r['tok_per_sec']:.1f} | {r['peak_vram_gb']:.1f} | "
                  f"{'✓' if r['parsed'] else '✗'} |")
    md.append("")

    # 每模型分字段答复
    md.append("## 各模型答复（按字段对齐）\n")
    for r in results:
        md.append(f"### {r['tag']}")
        if r["parsed"]:
            for fld in ["translation", "annotation", "emotion", "background",
                        "artistic_features", "appreciation"]:
                v = r["parsed"].get(fld, "")
                md.append(f"- **{fld}**: {v}")
        else:
            md.append("**JSON 解析失败 · raw 输出（前 800 字符）**:")
            md.append("```")
            md.append(r["raw"][:800])
            md.append("```")
        md.append("")

    # 字段并排对比（每字段一节小表）
    md.append("## 同字段并排对比（便于发现差异）\n")
    for fld in ["translation", "annotation", "emotion", "background",
                 "artistic_features", "appreciation"]:
        md.append(f"### {fld}")
        for r in results:
            v = (r["parsed"] or {}).get(fld, "[JSON 解析失败]")
            md.append(f"- **{r['tag']}**: {v}")
        md.append("")

    return "\n".join(md)


def main() -> None:
    ap = argparse.ArgumentParser(description="同一题多模型并排对比")
    ap.add_argument("--question", required=True)
    ap.add_argument("--models", nargs="+", default=["all"],
                    help='要对比的 model tag 列表；填 "all" 表示全部 6 个')
    ap.add_argument("--rag", action="store_true")
    ap.add_argument("--top_k", type=int, default=4)
    ap.add_argument("--index", default="data/index/faiss.index")
    ap.add_argument("--meta", default="data/index/chunks_meta.jsonl")
    ap.add_argument("--encoder", default="/root/autodl-tmp/project_root/models/bge-small-zh-v1.5")
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--max_new_tokens", type=int, default=900)
    ap.add_argument("--repetition_penalty", type=float, default=1.05)
    ap.add_argument("--out", default=None, help="输出 markdown 路径；默认 eval/compare_<ts>.md")
    args = ap.parse_args()

    # resolve models
    if len(args.models) == 1 and args.models[0].lower() == "all":
        models = ALL_MODELS
    else:
        models = args.models
    for m in models:
        if m not in MODEL_REGISTRY:
            raise SystemExit(f"未知 model: {m}; 可选: {list(MODEL_REGISTRY)}")

    # RAG one-shot
    context = None
    retrieved = []
    if args.rag:
        print(f"[rag] retrieving top-{args.top_k} for: {args.question}", flush=True)
        retrieved = retrieve_rag(
            args.question, args.top_k,
            Path(args.index), Path(args.meta), Path(args.encoder),
        )
        context = build_context_block(retrieved)

    prompt = build_prompt(args.question, context)
    params = dict(
        top_k=args.top_k,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        repetition_penalty=args.repetition_penalty,
    )

    results = []
    for tag in models:
        r = run_one(tag, prompt, args.temperature, args.top_p,
                    args.max_new_tokens, args.repetition_penalty)
        results.append(r)

    md = render_markdown(args.question, args.rag, retrieved, results, params)

    if args.out:
        out_path = Path(args.out)
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = Path("eval") / f"compare_{ts}.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    print(f"\n==== wrote {out_path} ====", flush=True)


if __name__ == "__main__":
    main()
