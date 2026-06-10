# -*- coding: utf-8 -*-
"""Evaluate one model on one test set: BERTScore + JSON validity + field coverage."""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent.parent))
from distill.common import REQUIRED_FIELDS, extract_json, normalize_output, read_jsonl, write_jsonl


def load_model(base_path: str, adapter_path: str | None):
    tok = AutoTokenizer.from_pretrained(adapter_path or base_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base_path, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True,
    )
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return tok, model


def generate(tok, model, prompt: str, max_new_tokens: int, temperature: float, top_p: float) -> str:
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
            temperature=temperature, top_p=top_p, do_sample=True,
            repetition_penalty=1.05,
        )
    return tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)


def compute_bertscore_per_field(preds: dict[str, list[str]], refs: dict[str, list[str]]) -> dict:
    """Returns {field: {P, R, F1}} averaged over rows."""
    import bert_score.utils as _bsu
    # Monkey-patch sent_encode to cap max_length at 510 — fixes OverflowError on
    # transformers 5.x where tokenizer.max_len_single_sentence may be sys.maxsize
    # and the Rust tokenizer backend rejects ints that big.
    _orig = _bsu.sent_encode
    def _patched_sent_encode(tokenizer, sent):
        return tokenizer.encode(sent, add_special_tokens=True, max_length=510, truncation=True)
    _bsu.sent_encode = _patched_sent_encode
    from bert_score import score
    out = {}
    fields_with_text = [f for f in REQUIRED_FIELDS if f != "poem_id"]
    for fld in fields_with_text:
        ps = preds[fld]
        rs = refs[fld]
        # bert-score chokes on empty strings — replace with single space
        ps2 = [p if p.strip() else " " for p in ps]
        rs2 = [r if r.strip() else " " for r in rs]
        P, R, F1 = score(
            ps2, rs2, lang="zh",
            model_type="/root/autodl-tmp/project_root/models/bert-base-chinese",
            num_layers=8,  # default best layer for bert-base-chinese per bert-score authors
            verbose=False, batch_size=32,
        )
        out[fld] = {"P": float(P.mean()), "R": float(R.mean()), "F1": float(F1.mean())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="base model path")
    ap.add_argument("--adapter", default=None, help="LoRA adapter path (omit for base eval)")
    ap.add_argument("--test_set", required=True, help="path to test jsonl with 'prompt' field + 7-field reference")
    ap.add_argument("--out_preds", required=True, help="per-row prediction jsonl output")
    ap.add_argument("--out_summary", required=True, help="aggregate summary json output")
    ap.add_argument("--tag", required=True, help="model tag for the summary")
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--max_new_tokens", type=int, default=1200)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    rows = read_jsonl(args.test_set)
    if args.limit:
        rows = rows[: args.limit]
    print(f"loaded test_set: {len(rows)}", flush=True)

    tok, model = load_model(args.base, args.adapter)
    print("model loaded", flush=True)

    preds_per_field = {f: [] for f in REQUIRED_FIELDS if f != "poem_id"}
    refs_per_field = {f: [] for f in REQUIRED_FIELDS if f != "poem_id"}
    n_json_ok = 0
    field_coverage = Counter()
    pred_rows = []

    for i, r in enumerate(rows):
        prompt = r.get("prompt")
        if not prompt:
            print(f"  skip row {i}: no prompt", flush=True)
            continue
        raw = generate(tok, model, prompt, args.max_new_tokens, args.temperature, args.top_p)
        parsed = extract_json(raw)
        if parsed:
            n_json_ok += 1
            pred = normalize_output(parsed, str(r.get("poem_id", "")))
        else:
            pred = {fld: "" for fld in REQUIRED_FIELDS}
            pred["poem_id"] = str(r.get("poem_id", ""))

        for fld in preds_per_field:
            preds_per_field[fld].append(pred.get(fld, ""))
            refs_per_field[fld].append(r.get(fld, ""))
            if pred.get(fld, "").strip():
                field_coverage[fld] += 1

        pred_rows.append({
            "poem_id": pred["poem_id"],
            "raw_response": raw,
            "predicted": pred,
            "reference": {fld: r.get(fld, "") for fld in REQUIRED_FIELDS},
        })
        print(f"  [{i+1}/{len(rows)}] json_ok={bool(parsed)}", flush=True)

    write_jsonl(args.out_preds, pred_rows)
    print(f"computing bert-score over {len(pred_rows)} rows...", flush=True)
    bs = compute_bertscore_per_field(preds_per_field, refs_per_field)

    macro_F1 = sum(v["F1"] for v in bs.values()) / max(len(bs), 1)
    macro_P = sum(v["P"] for v in bs.values()) / max(len(bs), 1)
    macro_R = sum(v["R"] for v in bs.values()) / max(len(bs), 1)

    summary = {
        "tag": args.tag,
        "test_set": args.test_set,
        "n_rows": len(pred_rows),
        "n_json_ok": n_json_ok,
        "json_validity": n_json_ok / max(len(pred_rows), 1),
        "field_coverage": {f: field_coverage[f] / max(len(pred_rows), 1)
                           for f in field_coverage},
        "bertscore_per_field": bs,
        "bertscore_macro": {"P": macro_P, "R": macro_R, "F1": macro_F1},
    }
    Path(args.out_summary).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_summary).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"summary -> {args.out_summary}", flush=True)
    print(json.dumps({"json_validity": summary["json_validity"],
                      "bertscore_macro_F1": macro_F1}, indent=2))


if __name__ == "__main__":
    main()
