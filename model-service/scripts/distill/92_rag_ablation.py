#!/root/miniconda3/bin/python
# -*- coding: utf-8 -*-
"""RAG vs no-RAG ablation on distilled-1.5B.

For N test poems (drawn from OOD set), run the distilled student twice:
  A) no-RAG: standard prompt (poem metadata + content only)
  B) with-RAG: standard prompt + top-K FAISS retrieved chunks (author profile / similar poems / analysis fragments) prepended as context

Compare:
- Quantitative: BERTScore F1 vs teacher gold (per field), JSON validity, output char length
- Qualitative: side-by-side markdown for selected examples

Outputs:
- eval/exp3_rag_ablation_summary.json
- eval/exp3_rag_ablation_qual.md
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
from distill.common import (REQUIRED_FIELDS, build_prompt_from_poem,
                            extract_json, normalize_output, read_jsonl)


def retrieve(query: str, encoder, index, chunks, top_k: int, exclude_poem_id: str | None = None):
    emb = encoder.encode([query], normalize_embeddings=True).astype("float32")
    D, I = index.search(emb, top_k * 10)
    out = []
    seen_poem = {exclude_poem_id} if exclude_poem_id else set()
    for score, idx in zip(D[0].tolist(), I[0].tolist()):
        if idx < 0 or idx >= len(chunks):
            continue
        c = chunks[idx]
        pid = (c.get("metadata") or {}).get("poem_id")
        if pid in seen_poem:
            continue
        seen_poem.add(pid)
        out.append({"score": score, **c})
        if len(out) >= top_k:
            break
    return out


def render_rag_context(retrieved):
    parts = []
    for i, c in enumerate(retrieved, 1):
        md = c.get("metadata") or {}
        title = md.get("title", "")
        author = md.get("author", "")
        dynasty = md.get("dynasty", "")
        ct = c.get("chunk_type", "")
        text = (c.get("text", "") or "").strip()
        parts.append(f"【参考片段 {i} · {ct}】《{title}》· {author} · {dynasty}\n{text}")
    return "\n\n".join(parts)


def build_no_rag_prompt(poem: dict) -> str:
    return build_prompt_from_poem(poem)


def build_with_rag_prompt(poem: dict, retrieved) -> str:
    base = build_prompt_from_poem(poem)
    context = render_rag_context(retrieved)
    # Insert the retrieved context block at the top of the prompt
    rag_block = f"""【外部检索证据 — 可作参考】
{context}

【提示】上述参考片段是从古诗知识库检索到的相关材料（其他诗篇 / 作者背景 / 已有分析片段），仅供参考。请综合参考材料和下面的目标诗作，按规范输出 7 字段 JSON。

"""
    return rag_block + base


def generate(tok, model, prompt: str, max_new_tokens: int = 1200) -> str:
    messages = [
        {"role": "system",
         "content": "你是严谨的古典诗词教学专家。必须只输出合法 JSON 对象，不要输出 Markdown，不要输出额外解释。"},
        {"role": "user", "content": prompt},
    ]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok([text], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens,
            temperature=0.1, top_p=0.9, do_sample=True,
            repetition_penalty=1.05,
        )
    return tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)


def compute_bertscore_macro(preds_per_field, refs_per_field):
    """Returns macro-averaged BERTScore F1 across 6 text fields."""
    import bert_score.utils as _bsu
    _orig = _bsu.sent_encode
    def _patched(tokenizer, sent):
        return tokenizer.encode(sent, add_special_tokens=True, max_length=510, truncation=True)
    _bsu.sent_encode = _patched
    from bert_score import score
    fields = [f for f in REQUIRED_FIELDS if f != "poem_id"]
    f1s = []
    for fld in fields:
        ps = [p if p.strip() else " " for p in preds_per_field[fld]]
        rs = [r if r.strip() else " " for r in refs_per_field[fld]]
        if not ps:
            continue
        _, _, F1 = score(ps, rs, lang="zh",
                         model_type="/root/autodl-tmp/project_root/models/bert-base-chinese",
                         num_layers=8, verbose=False, batch_size=32)
        f1s.append(float(F1.mean()))
    _bsu.sent_encode = _orig
    return sum(f1s) / max(len(f1s), 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ood", default="data/processed/distill/ood_test.jsonl")
    ap.add_argument("--n", type=int, default=20, help="how many poems to run ablation on")
    ap.add_argument("--top_k", type=int, default=4, help="how many chunks to retrieve")
    ap.add_argument("--base", default="/root/autodl-tmp/project_root/models/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", default="/root/autodl-tmp/project_root/models/student-1.5B-poetry-lora")
    ap.add_argument("--encoder", default="/root/autodl-tmp/project_root/models/bge-small-zh-v1.5")
    ap.add_argument("--index", default="data/index/faiss.index")
    ap.add_argument("--meta", default="data/index/chunks_meta.jsonl")
    ap.add_argument("--out_json", default="eval/exp3_rag_ablation_summary.json")
    ap.add_argument("--out_md", default="eval/exp3_rag_ablation_qual.md")
    args = ap.parse_args()

    print("loading OOD set...", flush=True)
    ood_rows = read_jsonl(args.ood)[: args.n]
    print(f"  {len(ood_rows)} poems", flush=True)

    print("loading FAISS index...", flush=True)
    index = faiss.read_index(args.index)
    print(f"  ntotal={index.ntotal}", flush=True)

    print("loading chunks_meta...", flush=True)
    t0 = time.time()
    chunks = []
    with open(args.meta, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))
    print(f"  {len(chunks)} chunks in {time.time()-t0:.1f}s", flush=True)

    print(f"loading encoder: {args.encoder}", flush=True)
    encoder = SentenceTransformer(args.encoder)

    print(f"loading distilled student...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.adapter, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True,
    )
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    pairs = []
    fields = [f for f in REQUIRED_FIELDS if f != "poem_id"]
    preds_norag = {f: [] for f in fields}
    preds_rag = {f: [] for f in fields}
    refs = {f: [] for f in fields}
    json_ok_norag = json_ok_rag = 0
    len_norag = []
    len_rag = []

    for i, poem in enumerate(ood_rows):
        pid = str(poem.get("poem_id", ""))
        title = poem.get("title", "")
        # Build a retrieval query that captures the poem's identity but
        # uses the poem text as the query (since we want similar poems / authors).
        retrieval_query = f"{title} {poem.get('author','')} {poem.get('content','')}"
        retrieved = retrieve(retrieval_query, encoder, index, chunks,
                             args.top_k, exclude_poem_id=pid)

        t0 = time.perf_counter()
        out_norag_raw = generate(tok, model, build_no_rag_prompt(poem))
        t1 = time.perf_counter()
        out_rag_raw = generate(tok, model, build_with_rag_prompt(poem, retrieved))
        t2 = time.perf_counter()

        norag_parsed = extract_json(out_norag_raw) or {}
        rag_parsed = extract_json(out_rag_raw) or {}

        if norag_parsed: json_ok_norag += 1
        if rag_parsed: json_ok_rag += 1

        norag_norm = normalize_output(norag_parsed, pid) if norag_parsed else {f: "" for f in REQUIRED_FIELDS}
        rag_norm = normalize_output(rag_parsed, pid) if rag_parsed else {f: "" for f in REQUIRED_FIELDS}

        len_norag.append(sum(len(norag_norm.get(f, "")) for f in fields))
        len_rag.append(sum(len(rag_norm.get(f, "")) for f in fields))

        for f in fields:
            preds_norag[f].append(norag_norm.get(f, ""))
            preds_rag[f].append(rag_norm.get(f, ""))
            refs[f].append(poem.get(f, ""))

        pairs.append({
            "poem_id": pid, "title": title, "author": poem.get("author", ""),
            "dynasty": poem.get("dynasty", ""), "content": poem.get("content", ""),
            "retrieved": [{"title": (c.get("metadata") or {}).get("title", ""),
                           "author": (c.get("metadata") or {}).get("author", ""),
                           "chunk_type": c.get("chunk_type", ""),
                           "score": c["score"],
                           "text": (c.get("text") or "")[:200]} for c in retrieved],
            "norag_raw": out_norag_raw, "norag_parsed": norag_norm,
            "rag_raw": out_rag_raw, "rag_parsed": rag_norm,
            "reference": {f: poem.get(f, "") for f in REQUIRED_FIELDS},
            "norag_gen_ms": (t1 - t0) * 1000,
            "rag_gen_ms": (t2 - t1) * 1000,
        })
        print(f"  [{i+1}/{len(ood_rows)}] norag_ok={bool(norag_parsed)} rag_ok={bool(rag_parsed)}", flush=True)

    print("\ncomputing BERTScore...", flush=True)
    bert_norag = compute_bertscore_macro(preds_norag, refs)
    bert_rag = compute_bertscore_macro(preds_rag, refs)

    avg_len_norag = sum(len_norag) / max(len(len_norag), 1)
    avg_len_rag = sum(len_rag) / max(len(len_rag), 1)
    avg_gen_norag = sum(p["norag_gen_ms"] for p in pairs) / max(len(pairs), 1)
    avg_gen_rag = sum(p["rag_gen_ms"] for p in pairs) / max(len(pairs), 1)

    summary = {
        "n_poems": len(pairs),
        "no_rag": {
            "json_validity": json_ok_norag / max(len(pairs), 1),
            "bertscore_macro_F1": bert_norag,
            "avg_output_chars": avg_len_norag,
            "avg_gen_ms": avg_gen_norag,
        },
        "with_rag": {
            "json_validity": json_ok_rag / max(len(pairs), 1),
            "bertscore_macro_F1": bert_rag,
            "avg_output_chars": avg_len_rag,
            "avg_gen_ms": avg_gen_rag,
        },
        "delta": {
            "bertscore_F1_lift": bert_rag - bert_norag,
            "json_validity_lift": (json_ok_rag - json_ok_norag) / max(len(pairs), 1),
            "avg_chars_lift": avg_len_rag - avg_len_norag,
        },
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"summary -> {args.out_json}", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    # Markdown qualitative report — first 5 pairs in depth
    md = [
        "# EXP3 · 有无 RAG 消融实验（distilled-1.5B）\n",
        f"测试集：OOD 前 {len(pairs)} 首；检索 top-K={args.top_k}（按 poem_id 去重，排除目标诗本身）\n",
        "## 总览\n",
        f"| 指标 | 无 RAG | 有 RAG | 差值 |",
        f"|---|---|---|---|",
        f"| JSON 解析率 | {summary['no_rag']['json_validity']:.3f} | {summary['with_rag']['json_validity']:.3f} | {summary['delta']['json_validity_lift']:+.3f} |",
        f"| BERTScore F1（vs 教师 gold） | {summary['no_rag']['bertscore_macro_F1']:.3f} | {summary['with_rag']['bertscore_macro_F1']:.3f} | {summary['delta']['bertscore_F1_lift']:+.3f} |",
        f"| 平均输出字符数 | {summary['no_rag']['avg_output_chars']:.0f} | {summary['with_rag']['avg_output_chars']:.0f} | {summary['delta']['avg_chars_lift']:+.0f} |",
        f"| 平均生成耗时 (ms) | {summary['no_rag']['avg_gen_ms']:.0f} | {summary['with_rag']['avg_gen_ms']:.0f} | {summary['delta'] and (summary['with_rag']['avg_gen_ms'] - summary['no_rag']['avg_gen_ms']):.0f} |",
        "",
        "## 前 5 例并排展示\n",
    ]
    for i, p in enumerate(pairs[:5], 1):
        md.append(f"### 例 {i}：《{p['title']}》— {p['author']} ({p['dynasty']})\n")
        md.append(f"**原诗**：{p['content']}\n")
        md.append(f"**检索到的 top-{args.top_k} 参考片段**：")
        for j, r in enumerate(p["retrieved"], 1):
            md.append(f"- {j}. [{r['chunk_type']}] 《{r['title']}》· {r['author']} (score={r['score']:.3f}): {r['text'][:80]}{'…' if len(r['text']) > 80 else ''}")
        md.append("")
        md.append("**无 RAG 输出**：")
        md.append("```json")
        md.append(json.dumps(p["norag_parsed"], ensure_ascii=False, indent=2))
        md.append("```")
        md.append("**有 RAG 输出**：")
        md.append("```json")
        md.append(json.dumps(p["rag_parsed"], ensure_ascii=False, indent=2))
        md.append("```")
        md.append("**教师参考答案**：")
        md.append("```json")
        md.append(json.dumps(p["reference"], ensure_ascii=False, indent=2))
        md.append("```")
        md.append("")
    Path(args.out_md).write_text("\n".join(md), encoding="utf-8")
    print(f"qual md -> {args.out_md}", flush=True)


if __name__ == "__main__":
    main()
