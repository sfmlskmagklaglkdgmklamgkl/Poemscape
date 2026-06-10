# -*- coding: utf-8 -*-
"""Latency & VRAM benchmark for all 5 models on OOD first 10 items × 3 reps."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from statistics import mean

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent.parent))
from distill.common import read_jsonl

MODELS = [
    {"tag": "teacher-7B",      "base": "models/Qwen2.5-7B-Instruct",   "adapter": None},
    {"tag": "base-1.5B",       "base": "models/Qwen2.5-1.5B-Instruct", "adapter": None},
    {"tag": "distilled-1.5B",  "base": "models/Qwen2.5-1.5B-Instruct", "adapter": "models/student-1.5B-poetry-lora"},
    {"tag": "base-0.5B",       "base": "models/Qwen2.5-0.5B-Instruct", "adapter": None},
    {"tag": "distilled-0.5B",  "base": "models/Qwen2.5-0.5B-Instruct", "adapter": "models/student-0.5B-poetry-lora"},
]


def time_one(tok, model, prompt: str, max_new_tokens: int) -> dict:
    """Single generation: return first_token_ms, total_ms, tokens_generated."""
    messages = [
        {"role": "system", "content": "你是严谨的古典诗词教学专家。必须只输出合法 JSON 对象。"},
        {"role": "user", "content": prompt},
    ]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok([text], return_tensors="pt").to(model.device)

    from transformers import TextIteratorStreamer
    import threading
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    gen_kwargs = dict(**inputs, max_new_tokens=max_new_tokens,
                      temperature=0.1, top_p=0.9, do_sample=True,
                      streamer=streamer)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    thread = threading.Thread(target=model.generate, kwargs=gen_kwargs)
    thread.start()

    first_token_t = None
    tokens_text = []
    for chunk in streamer:
        if first_token_t is None:
            first_token_t = time.perf_counter()
        tokens_text.append(chunk)
    thread.join()
    t1 = time.perf_counter()
    full_text = "".join(tokens_text)
    n_tokens = len(tok.encode(full_text, add_special_tokens=False))
    return {
        "first_token_ms": (first_token_t - t0) * 1000 if first_token_t else None,
        "total_ms": (t1 - t0) * 1000,
        "n_new_tokens": n_tokens,
        "peak_vram_gb": torch.cuda.max_memory_allocated() / (1024**3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_set", default="data/processed/distill/ood_test.jsonl")
    ap.add_argument("--n_items", type=int, default=10)
    ap.add_argument("--n_reps", type=int, default=3)
    ap.add_argument("--max_new_tokens", type=int, default=1200)
    ap.add_argument("--out", default="eval/latency.json")
    args = ap.parse_args()

    rows = read_jsonl(args.test_set)[: args.n_items]
    print(f"benchmark items: {len(rows)} × reps {args.n_reps}", flush=True)

    results = []
    for spec in MODELS:
        print(f"\n==== {spec['tag']} ====", flush=True)
        torch.cuda.empty_cache()
        tok = AutoTokenizer.from_pretrained(spec["adapter"] or spec["base"], trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            spec["base"], dtype=torch.bfloat16, device_map="auto", trust_remote_code=True,
        )
        if spec["adapter"]:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, spec["adapter"])
        model.eval()

        _ = time_one(tok, model, rows[0]["prompt"], 60)

        per_run = []
        for rep in range(args.n_reps):
            for r in rows:
                m = time_one(tok, model, r["prompt"], args.max_new_tokens)
                per_run.append(m)
        per_run.sort(key=lambda x: x["total_ms"])
        keep = per_run[: -1 if len(per_run) > 1 else None]
        agg = {
            "tag": spec["tag"],
            "first_token_ms_mean": mean(x["first_token_ms"] for x in keep if x["first_token_ms"]),
            "total_ms_mean":       mean(x["total_ms"] for x in keep),
            "tok_per_sec_mean":    mean(x["n_new_tokens"] / (x["total_ms"] / 1000) for x in keep),
            "peak_vram_gb_max":    max(x["peak_vram_gb"] for x in keep),
            "n_samples": len(keep),
        }
        results.append(agg)
        print(json.dumps(agg, indent=2))

        del model, tok
        torch.cuda.empty_cache()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
