# -*- coding: utf-8 -*-
"""
本地加载 Qwen2.5-7B-Instruct，批量回答 enrichment_prompts.jsonl，
生成 enrichment_outputs.jsonl。

输入：
data/processed/enrichment_prompts.jsonl

输出：
data/processed/enrichment_outputs.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


IN_PATH = Path("data/processed/enrichment_prompts.jsonl")
OUT_PATH = Path("data/processed/enrichment_outputs.jsonl")

REQUIRED_FIELDS = [
    "poem_id",
    "translation",
    "annotation",
    "emotion",
    "background",
    "artistic_features",
    "appreciation",
]


def read_jsonl(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"未找到输入文件：{path}")

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_done_ids(path: Path) -> set[str]:
    done = set()
    if not path.exists():
        return done

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
                poem_id = row.get("poem_id")
                if poem_id:
                    done.add(str(poem_id))
            except Exception:
                continue
    return done


def extract_json(text: str) -> dict:
    text = text.strip()

    text = re.sub(r"^```json\s*", "", text)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    try:
        return json.loads(text)
    except Exception:
        pass

    match = re.search(r"\{.*\}", text, flags=re.S)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            return {}

    return {}


def normalize_output(parsed: dict, poem_id: str, raw_response: str = "") -> dict:
    out = {}

    for field in REQUIRED_FIELDS:
        value = parsed.get(field, "")

        if field == "poem_id":
            value = value or poem_id

        if isinstance(value, (list, dict)):
            value = json.dumps(value, ensure_ascii=False)

        if value is None:
            value = ""

        out[field] = str(value).strip()

    out["poem_id"] = poem_id
    out["parse_error"] = False

    missing = [field for field in REQUIRED_FIELDS if not out.get(field)]
    out["missing_fields"] = missing
    out["raw_response"] = raw_response if missing else ""

    return out


def make_error_output(poem_id: str, raw_response: str, error_msg: str) -> dict:
    return {
        "poem_id": poem_id,
        "translation": "",
        "annotation": "",
        "emotion": "",
        "background": "",
        "artistic_features": "",
        "appreciation": "",
        "parse_error": True,
        "missing_fields": REQUIRED_FIELDS,
        "error_msg": error_msg,
        "raw_response": raw_response,
    }


def build_messages(prompt: str):
    return [
        {
            "role": "system",
            "content": "你是严谨的古典诗词教学专家。必须只输出合法 JSON 对象，不要输出 Markdown，不要输出额外解释。",
        },
        {
            "role": "user",
            "content": prompt,
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_name",
        type=str,
        default="/root/autodl-tmp/project_root/models/Qwen2.5-7B-Instruct",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.15)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--max_new_tokens", type=int, default=1200)
    args = parser.parse_args()

    print(f"加载模型：{args.model_name}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        trust_remote_code=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    model.eval()

    prompts = list(read_jsonl(IN_PATH))
    if args.limit is not None:
        prompts = prompts[:args.limit]

    done_ids = load_done_ids(OUT_PATH) if args.resume else set()
    if done_ids:
        print(f"检测到已有输出 {len(done_ids)} 条，将跳过这些 poem_id。")

    for item in tqdm(prompts, desc="Generating"):
        poem_id = str(item.get("poem_id", "")).strip()
        if not poem_id:
            continue

        if poem_id in done_ids:
            continue

        prompt = item["prompt"]
        messages = build_messages(prompt)

        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = tokenizer([text], return_tensors="pt").to(model.device)

        raw_response = ""

        try:
            with torch.no_grad():
                generated_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    do_sample=True,
                    repetition_penalty=1.05,
                )

            output_ids = generated_ids[0][inputs.input_ids.shape[1]:]
            raw_response = tokenizer.decode(output_ids, skip_special_tokens=True)

            parsed = extract_json(raw_response)

            if not parsed:
                result = make_error_output(
                    poem_id=poem_id,
                    raw_response=raw_response,
                    error_msg="JSON parse failed",
                )
            else:
                result = normalize_output(parsed, poem_id, raw_response=raw_response)

        except Exception as e:
            result = make_error_output(
                poem_id=poem_id,
                raw_response=raw_response,
                error_msg=str(e),
            )

        append_jsonl(OUT_PATH, result)

    print(f"生成完成：{OUT_PATH}")
    print("下一步：python scripts/03_merge_enrichment_outputs.py")


if __name__ == "__main__":
    main()