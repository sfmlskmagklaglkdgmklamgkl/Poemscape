# -*- coding: utf-8 -*-
"""
合并教师模型输出字段。
输入：
- data/processed/poems_clean.jsonl
- data/processed/enrichment_outputs.jsonl
输出：
- data/processed/poems_enriched.jsonl

教师模型输出每行建议是：
{"poem_id":"...", "translation":"...", "annotation":"...", "emotion":"...", "background":"...", "artistic_features":"...", "appreciation":"..."}
"""
from __future__ import annotations

import json
import re
from pathlib import Path

POEMS_PATH = Path("data/processed/poems_clean.jsonl")
ENRICH_PATH = Path("data/processed/enrichment_outputs.jsonl")
OUT_PATH = Path("data/processed/poems_enriched.jsonl")
FIELDS = ["translation", "annotation", "emotion", "background", "artistic_features", "appreciation"]


def read_jsonl(path: Path):
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield parse_json_maybe(line)


def parse_json_maybe(text: str) -> dict:
    try:
        return json.loads(text)
    except Exception:
        # 兼容模型输出 ```json ... ``` 的情况
        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            return {}
        try:
            return json.loads(m.group(0))
        except Exception:
            return {}


def main() -> None:
    poems = list(read_jsonl(POEMS_PATH))
    enrich_map = {}
    if ENRICH_PATH.exists():
        for row in read_jsonl(ENRICH_PATH):
            poem_id = row.get("poem_id")
            if poem_id:
                enrich_map[poem_id] = row
    else:
        print("未发现 data/processed/enrichment_outputs.jsonl，将生成未增强版 poems_enriched.jsonl。")

    merged = []
    enriched_count = 0
    for p in poems:
        e = enrich_map.get(p["poem_id"], {})
        has_any = False
        for field in FIELDS:
            value = e.get(field, "")
            if isinstance(value, (list, dict)):
                value = json.dumps(value, ensure_ascii=False)
            value = str(value).strip()
            if value:
                p[field] = value
                has_any = True
        p["is_enriched"] = has_any
        if has_any:
            enriched_count += 1
        merged.append(p)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for row in merged:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"合并完成：{OUT_PATH}")
    print(f"总诗词数：{len(merged)}，已增强：{enriched_count}")
    print("下一步：python scripts/04_build_rag_chunks.py")


if __name__ == "__main__":
    main()
