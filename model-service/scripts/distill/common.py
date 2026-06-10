# -*- coding: utf-8 -*-
"""Shared utilities for distillation pipeline."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

REQUIRED_FIELDS = [
    "poem_id",
    "translation",
    "annotation",
    "emotion",
    "background",
    "artistic_features",
    "appreciation",
]


def read_jsonl(path: str | Path) -> list[dict]:
    p = Path(path)
    rows = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def extract_json(text: str) -> dict:
    """Pull a JSON object out of teacher/student response."""
    t = text.strip()
    t = re.sub(r"^```json\s*", "", t)
    t = re.sub(r"^```\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    try:
        return json.loads(t)
    except Exception:
        pass
    m = re.search(r"\{.*\}", t, flags=re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return {}
    return {}


def normalize_output(parsed: dict, poem_id: str) -> dict:
    out = {}
    for fld in REQUIRED_FIELDS:
        v = parsed.get(fld, "")
        if isinstance(v, (list, dict)):
            v = json.dumps(v, ensure_ascii=False)
        if v is None:
            v = ""
        out[fld] = str(v).strip()
    out["poem_id"] = poem_id
    return out


SYSTEM_REQUIREMENT = """你是严谨的古典诗词教学专家，正在为"诗词理解助手"构建高质量知识库。

你需要基于给定的诗词题目、作者、朝代、标签和原文，补充结构化解释字段。

总要求：
1. 只输出一个合法 JSON 对象，不要输出 Markdown，不要使用 ```json 代码块，不要添加额外解释。
2. JSON 中必须包含 poem_id、translation、annotation、emotion、background、artistic_features、appreciation 七个字段。
3. 所有字段的值都必须是字符串，不要输出数组、对象、null、None。
4. 语言使用现代简体中文，面向中学生或普通诗词学习者，表达清楚、准确、不过度学术化。
5. 分析必须尽量依据诗词文本本身；可以结合作者风格和文学史常识，但不得编造无法确认的具体史实。
6. 对创作背景尤其要谨慎：如果无法确认具体创作时间、地点、人物关系或历史事件，必须明确说明"具体创作时间、地点和事件资料不足，无法确定"；但仍应根据诗题、诗句、题材和意象分析一般写作情境。
7. 不要把推测性内容写成确定事实。
8. 不要改写原诗，不要补写诗句，不要生成与诗词无关的内容。
"""


FIELD_REQUIREMENT = """字段要求：
1. translation：现代文翻译。优先逐句翻译；如果原诗较长，可以整体现代文翻译。
2. annotation：重点字词注释。选择 3—8 个关键词解释即可，格式"字词1：解释；字词2：解释"。
3. emotion：情感主题与原因说明。必须结合诗句内容说明情感来源。
4. background：创作背景。无法确认具体史实时，明确说明"资料不足"，并基于诗题/诗句分析一般写作情境。
5. artistic_features：艺术手法。必须结合具体诗句或意象说明，不要只罗列术语。
6. appreciation：整体赏析。综合内容、结构、情感和表达效果，自然准确有教学价值。
"""


def build_prompt_from_poem(p: dict) -> str:
    """Build the same prompt used by 02_make_enrichment_prompts.py."""
    poem_id = str(p.get("poem_id", "")).strip()
    title = str(p.get("title", "")).strip()
    author = str(p.get("author", "")).strip()
    dynasty = str(p.get("dynasty", "")).strip()
    content = str(p.get("content", "")).strip()
    tags = p.get("tags") or []
    if isinstance(tags, str):
        tags = [tags]
    tag_text = "、".join(str(t).strip() for t in tags if str(t).strip()) or "无"
    is_tang300 = bool(p.get("is_tang300", False))
    source_file_type = str(p.get("source_file_type", "")).strip() or "unknown"

    base_info = f"""【诗词信息】
poem_id：{poem_id}
题目：{title}
作者：{author}
朝代：{dynasty}
标签：{tag_text}
数据来源类型：{source_file_type}
是否唐诗三百首精选：{"是" if is_tang300 else "否"}

【原文】
{content}
"""
    author_info = """
【说明】
本次任务不提供原始作者简介。请优先依据诗词文本本身进行解释。
"""
    output_schema = f"""【必须严格输出以下 JSON 结构】
{{
  "poem_id": "{poem_id}",
  "translation": "现代文翻译",
  "annotation": "重点字词注释",
  "emotion": "情感主题与原因说明",
  "background": "创作背景或一般写作情境",
  "artistic_features": "艺术手法分析",
  "appreciation": "整体赏析"
}}
"""
    return f"""{SYSTEM_REQUIREMENT}

{FIELD_REQUIREMENT}

{base_info}
{author_info}
{output_schema}
请现在只输出 JSON 对象。"""


def response_to_json_string(out_dict: dict) -> str:
    """Canonical JSON form used as the SFT target."""
    obj = {fld: out_dict.get(fld, "") for fld in REQUIRED_FIELDS}
    return json.dumps(obj, ensure_ascii=False, indent=2)
