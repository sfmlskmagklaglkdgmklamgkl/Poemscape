# -*- coding: utf-8 -*-
"""Sample 50 poems NOT in enrichment_candidates, run teacher 7B to label them."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from distill.common import (REQUIRED_FIELDS, build_prompt_from_poem, extract_json,
                            normalize_output, read_jsonl, response_to_json_string, write_jsonl)


def sample_pool(poems_path: Path, exclude_ids: set, n_tang: int, n_song: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    tang_pool, song_pool = [], []
    with poems_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            pid = str(r.get("poem_id", ""))
            if pid in exclude_ids:
                continue
            if r.get("is_tang300"):
                continue  # 唐诗三百首在评估 eval 集里都有，绝对避开
            dyn = r.get("dynasty", "")
            if dyn == "唐":
                tang_pool.append(r)
            elif dyn == "宋":
                song_pool.append(r)
    rng.shuffle(tang_pool)
    rng.shuffle(song_pool)
    picked = tang_pool[:n_tang] + song_pool[:n_song]
    return picked


def run_teacher(picked: list[dict], model_path: str, max_new_tokens: int,
                temperature: float, top_p: float) -> list[dict]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"loading teacher: {model_path}", flush=True)
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True,
    )
    model.eval()

    results = []
    for i, p in enumerate(picked):
        pid = str(p.get("poem_id", ""))
        prompt = build_prompt_from_poem(p)
        messages = [
            {"role": "system", "content": "你是严谨的古典诗词教学专家。必须只输出合法 JSON 对象。"},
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
        raw = tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        parsed = extract_json(raw)
        if not parsed:
            row = {
                "poem_id": pid, "parse_error": True, "raw_response": raw,
                "title": p.get("title"), "author": p.get("author"),
                "dynasty": p.get("dynasty"), "content": p.get("content"),
            }
        else:
            row = normalize_output(parsed, pid)
            row["parse_error"] = False
            row["title"] = p.get("title")
            row["author"] = p.get("author")
            row["dynasty"] = p.get("dynasty")
            row["content"] = p.get("content")
            row["is_tang300"] = bool(p.get("is_tang300", False))
            row["prompt"] = prompt
            row["response"] = response_to_json_string(row)
        results.append(row)
        print(f"  [{i+1}/{len(picked)}] {pid} parse_error={row.get('parse_error')}", flush=True)

    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--poems", default="data/processed/poems_clean.jsonl")
    ap.add_argument("--candidates", default="data/processed/enrichment_candidates.jsonl")
    ap.add_argument("--model", default="/root/autodl-tmp/project_root/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--out", default="data/processed/distill/ood_test.jsonl")
    ap.add_argument("--n_tang", type=int, default=30)
    ap.add_argument("--n_song", type=int, default=20)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max_new_tokens", type=int, default=1200)
    ap.add_argument("--temperature", type=float, default=0.15)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--smoke", action="store_true", help="only sample 3 poems for smoke")
    args = ap.parse_args()

    exclude = {str(r.get("poem_id", "")) for r in read_jsonl(args.candidates)}
    print(f"exclude set size: {len(exclude)}")

    n_tang = 1 if args.smoke else args.n_tang
    n_song = 2 if args.smoke else args.n_song
    picked = sample_pool(Path(args.poems), exclude, n_tang, n_song, args.seed)
    print(f"picked: {len(picked)} (tang={n_tang} song={n_song})")

    rows = run_teacher(picked, args.model, args.max_new_tokens, args.temperature, args.top_p)
    ok = [r for r in rows if not r.get("parse_error")]
    print(f"parse_ok: {len(ok)}/{len(rows)}")

    n = write_jsonl(args.out, ok)
    print(f"wrote {n} -> {args.out}")


if __name__ == "__main__":
    main()
