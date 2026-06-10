# -*- coding: utf-8 -*-
"""
为教师模型生成“解释字段补充”prompt。

输入：
data/processed/enrichment_candidates.jsonl

输出：
data/processed/enrichment_prompts.jsonl

设计原则：
1. 默认不把原始 author_desc / 作者简介写入 prompt，避免噪声污染。
2. 只提供题目、作者、朝代、原文、标签和数据来源。
3. 要求教师模型输出严格 JSON，便于后续脚本解析。
4. 对 background 字段采用“具体史实背景 + 一般写作情境”的双层策略：
   - 不能确定具体创作时间、地点、人物关系、历史事件时，必须明确说明资料不足；
   - 但仍需根据诗题、诗句、题材、意象和作者常识分析一般写作情境。
5. 生成字段用于 RAG 知识库和后续蒸馏数据，因此要求内容准确、稳定、适合学生理解。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, Any


IN_PATH = Path("data/processed/enrichment_candidates.jsonl")
OUT_PATH = Path("data/processed/enrichment_prompts.jsonl")


SYSTEM_REQUIREMENT = """你是严谨的古典诗词教学专家，正在为“诗词理解助手”构建高质量知识库。

你需要基于给定的诗词题目、作者、朝代、标签和原文，补充结构化解释字段。

总要求：
1. 只输出一个合法 JSON 对象，不要输出 Markdown，不要使用 ```json 代码块，不要添加额外解释。
2. JSON 中必须包含 poem_id、translation、annotation、emotion、background、artistic_features、appreciation 七个字段。
3. 所有字段的值都必须是字符串，不要输出数组、对象、null、None。
4. 语言使用现代简体中文，面向中学生或普通诗词学习者，表达清楚、准确、不过度学术化。
5. 分析必须尽量依据诗词文本本身；可以结合作者风格和文学史常识，但不得编造无法确认的具体史实。
6. 对创作背景尤其要谨慎：如果无法确认具体创作时间、地点、人物关系或历史事件，必须明确说明“具体创作时间、地点和事件资料不足，无法确定”；但仍应根据诗题、诗句、题材和意象分析一般写作情境，不要让 background 字段只有一句“资料不足”。
7. 不要把推测性内容写成确定事实。可以写“从诗意看”“从题材看”“可能与……情境有关”，但不能虚构年份、地点、事件、人物关系。
8. 不要改写原诗，不要补写诗句，不要生成与诗词无关的内容。
"""


SYSTEM_REQUIREMENT_WITH_AUTHOR_DESC = """你是严谨的古典诗词教学专家，正在为“诗词理解助手”构建高质量知识库。

你需要基于给定诗词信息、作者简介和诗词原文，补充结构化解释字段。

总要求：
1. 只输出一个合法 JSON 对象，不要输出 Markdown，不要使用 ```json 代码块，不要添加额外解释。
2. JSON 中必须包含 poem_id、translation、annotation、emotion、background、artistic_features、appreciation 七个字段。
3. 所有字段的值都必须是字符串，不要输出数组、对象、null、None。
4. 作者简介仅作为辅助参考；如果作者简介重复、不完整、含混或与本诗无直接关系，不要强行使用。
5. 语言使用现代简体中文，面向中学生或普通诗词学习者，表达清楚、准确、不过度学术化。
6. 分析必须尽量依据诗词文本本身；可以结合作者风格和文学史常识，但不得编造无法确认的具体史实。
7. 对创作背景尤其要谨慎：如果无法确认具体创作时间、地点、人物关系或历史事件，必须明确说明“具体创作时间、地点和事件资料不足，无法确定”；但仍应根据诗题、诗句、题材和意象分析一般写作情境，不要让 background 字段只有一句“资料不足”。
8. 不要把推测性内容写成确定事实。可以写“从诗意看”“从题材看”“可能与……情境有关”，但不能虚构年份、地点、事件、人物关系。
9. 不要改写原诗，不要补写诗句，不要生成与诗词无关的内容。
"""


FIELD_REQUIREMENT = """字段要求：
1. translation：现代文翻译。优先逐句翻译；如果原诗较长，可以整体现代文翻译。要求忠实原意，语言通顺，适合学生理解。

2. annotation：重点字词注释。选择 3—8 个关键词解释即可，格式建议为“字词1：解释；字词2：解释”。不要把整首诗翻译重复写在这里。

3. emotion：情感主题与原因说明。必须结合诗句内容说明情感来源，不要只写一个情绪词。可以说明诗中哪些意象、场景或动作体现了这种情感。

4. background：创作背景与写作情境。请按照以下原则回答：
   （1）如果有较可靠的具体创作背景，如创作时间、地点、事件、人物关系，可以简要说明；
   （2）如果无法确认具体史实，不要只写“资料不足”，而应先明确写“具体创作时间、地点和事件资料不足，无法确定”，然后继续基于诗题、诗句、题材、意象和作者常识分析一般写作情境；
   （3）允许使用“从诗意看”“从题材看”“可能与……情境有关”等谨慎表述；
   （4）禁止把推测写成确定事实，禁止虚构年份、地点、事件、人物交往。

5. artistic_features：艺术手法。可分析借景抒情、托物言志、对仗、用典、白描、意象、夸张、动静结合、虚实结合等。必须结合具体诗句或诗中意象说明，不要只罗列术语。

6. appreciation：整体赏析。综合说明内容、结构、情感和表达效果，适合直接用于 RAG 检索和诗词学习讲解。语言应自然、准确、有教学价值。
"""


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"未找到输入文件：{path}")

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def safe_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def normalize_tags(tags: Any) -> list[str]:
    if not tags:
        return []

    if isinstance(tags, list):
        return [safe_str(x) for x in tags if safe_str(x)]

    if isinstance(tags, str):
        return [safe_str(tags)] if safe_str(tags) else []

    return []


def build_prompt(p: Dict[str, Any], include_author_desc: bool = False) -> str:
    poem_id = safe_str(p.get("poem_id"))
    title = safe_str(p.get("title"))
    author = safe_str(p.get("author"))
    dynasty = safe_str(p.get("dynasty"))
    content = safe_str(p.get("content"))

    tags = normalize_tags(p.get("tags"))
    tag_text = "、".join(tags) if tags else "无"

    source_file_type = safe_str(p.get("source_file_type"))
    is_tang300 = bool(p.get("is_tang300", False))

    base_info = f"""【诗词信息】
poem_id：{poem_id}
题目：{title}
作者：{author}
朝代：{dynasty}
标签：{tag_text}
数据来源类型：{source_file_type or "unknown"}
是否唐诗三百首精选：{"是" if is_tang300 else "否"}

【原文】
{content}
"""

    if include_author_desc:
        requirement = SYSTEM_REQUIREMENT_WITH_AUTHOR_DESC
        author_info = f"""
【作者简介】
{safe_str(p.get("author_desc")) or "暂无作者简介"}
"""
    else:
        requirement = SYSTEM_REQUIREMENT
        author_info = """
【说明】
本次任务不提供原始作者简介。请优先依据诗词文本本身进行解释；涉及作者风格或创作背景时，可以结合可靠的文学史常识，但不得编造无法确认的具体史实。
"""

    output_schema = f"""【必须严格输出以下 JSON 结构】
{{
  "poem_id": "{poem_id}",
  "translation": "现代文翻译",
  "annotation": "重点字词注释",
  "emotion": "情感主题与原因说明",
  "background": "具体创作背景说明；若具体史实不足，则说明资料不足，并分析一般写作情境",
  "artistic_features": "艺术手法分析",
  "appreciation": "整体赏析"
}}
"""

    return f"""{requirement}

{FIELD_REQUIREMENT}

{base_info}
{author_info}
{output_schema}
请现在只输出 JSON 对象。"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=1000, help="生成 prompt 的最大数量")
    parser.add_argument(
        "--include_author_desc",
        action="store_true",
        help="是否把原始作者简介写入 prompt；默认不写入",
    )
    args = parser.parse_args()

    rows = []

    for i, p in enumerate(read_jsonl(IN_PATH)):
        if i >= args.limit:
            break

        rows.append({
            "poem_id": safe_str(p.get("poem_id")),
            "title": safe_str(p.get("title")),
            "author": safe_str(p.get("author")),
            "dynasty": safe_str(p.get("dynasty")),
            "source_file_type": safe_str(p.get("source_file_type")),
            "is_tang300": bool(p.get("is_tang300", False)),
            "tags": normalize_tags(p.get("tags")),
            "prompt": build_prompt(p, include_author_desc=args.include_author_desc),
        })

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUT_PATH.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"已生成 {OUT_PATH}: {len(rows)} 条")

    if args.include_author_desc:
        print("当前模式：已把作者简介写入 prompt。")
    else:
        print("当前模式：未把作者简介写入 prompt，教师模型将主要依据诗词文本和可靠文学常识分析。")

    print("下一步：用教师模型回答这些 prompt，并把 JSON 结果保存到 data/processed/enrichment_outputs.jsonl")


if __name__ == "__main__":
    main()