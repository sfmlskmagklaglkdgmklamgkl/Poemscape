# -*- coding: utf-8 -*-
"""
清洗基础诗词数据，生成：
- data/processed/authors_clean.jsonl
- data/processed/poems_clean.jsonl
- data/processed/rag_base_chunks.jsonl
- data/processed/enrichment_candidates.jsonl
- data/processed/rag_eval_questions.jsonl
- data/processed/statistics.json

说明：
1. 支持 data/raw 中直接放 json 文件；
2. 支持 data/raw 中只放 zip，脚本会自动解压到 data/raw/_extracted；
3. 支持读取 poet.tang.*.json、poet.song.*.json；
4. 支持额外读取 data/raw/唐诗三百首.json；
5. 路径均为相对路径。
"""

from __future__ import annotations

import json
import re
import uuid
import zipfile
from pathlib import Path
from collections import Counter


RAW_DIR = Path("data/raw")
EXTRACT_DIR = RAW_DIR / "_extracted"
OUT_DIR = Path("data/processed")


def ensure_dirs() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)


def maybe_extract_zip() -> None:
    """
    如果 data/raw 下没有 json，但有 zip，则自动解压。
    如果已经有 json，则不处理 zip。
    """
    json_files = list(RAW_DIR.rglob("*.json"))
    if json_files:
        return

    zip_files = list(RAW_DIR.glob("*.zip"))
    if not zip_files:
        raise FileNotFoundError("data/raw 中没有 json 文件，也没有 zip 文件。")

    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)

    for z in zip_files:
        print(f"解压 {z} -> {EXTRACT_DIR}")
        with zipfile.ZipFile(z, "r") as archive:
            archive.extractall(EXTRACT_DIR)


def find_json_files(pattern: str) -> list[Path]:
    """
    在 data/raw 下递归查找符合 pattern 的 JSON 文件。
    """
    files = list(RAW_DIR.rglob(pattern))
    return sorted(files, key=lambda p: str(p))


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def clean_text(text: str | None) -> str:
    if not text:
        return ""
    text = str(text)
    text = text.replace("\u3000", " ").replace("　", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_line(line: str | None) -> str:
    return clean_text(line)


def infer_poem_source(path: Path) -> tuple[str, str, str]:
    """
    根据文件名推断：
    dynasty: 朝代
    corpus_scope: 语料范围
    source_file_type: 文件来源类型
    """
    name = path.name

    if name == "唐诗三百首.json":
        # 唐诗三百首作为唐诗精选补充语料。
        # 归入 tang_core，便于后续按唐诗核心语料检索。
        # 同时通过 source_file_type=tang300 区分来源。
        return "唐", "tang_core", "tang300"

    if name.startswith("poet.tang."):
        return "唐", "tang_core", "poet.tang"

    if name.startswith("poet.song."):
        # 宋代诗词作为扩展语料。
        return "宋", "song_extension", "poet.song"

    return "未知", "unknown", "unknown"


def load_authors() -> tuple[list[dict], dict[tuple[str, str], dict]]:
    """
    读取作者信息。
    支持：
    - authors.tang.json
    - authors.song.json
    """
    authors: list[dict] = []
    author_map: dict[tuple[str, str], dict] = {}

    configs = [
        ("authors.tang.json", "唐", "authors.tang"),
        ("authors.song.json", "宋", "authors.song"),
    ]

    seen_authors = set()

    for filename, dynasty, source in configs:
        paths = find_json_files(filename)

        if not paths:
            print(f"[提醒] 未找到 {filename}")
            continue

        for path in paths:
            data = load_json(path)

            if not isinstance(data, list):
                print(f"[跳过] {path} 不是 JSON 数组结构")
                continue

            for item in data:
                name = clean_text(item.get("name"))
                desc = clean_text(item.get("desc"))

                if not name:
                    continue

                dedup_key = (dynasty, name)
                if dedup_key in seen_authors:
                    continue
                seen_authors.add(dedup_key)

                author_id = item.get("id") or str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{dynasty}:{name}"))

                row = {
                    "author_id": author_id,
                    "name": name,
                    "dynasty": dynasty,
                    "desc": desc,
                    "source": source,
                }

                authors.append(row)

                # 精确匹配：朝代 + 作者名
                author_map[(dynasty, name)] = row

                # 兜底匹配：只按作者名
                # 当诗歌来源和作者简介朝代不一致时可用。
                if ("any", name) not in author_map:
                    author_map[("any", name)] = row

    return authors, author_map


def normalize_tags(tags) -> list[str]:
    """
    统一 tags 字段。
    唐诗三百首.json 中一般有 tags；
    poet.*.json 中可能没有。
    """
    if not tags:
        return []

    if isinstance(tags, list):
        return [clean_text(x) for x in tags if clean_text(x)]

    if isinstance(tags, str):
        text = clean_text(tags)
        if not text:
            return []
        return [text]

    return []


def make_poem_id(source: str, title: str, author: str, content: str, raw_id: str | None = None) -> str:
    """
    生成 poem_id。
    如果原数据有 id，优先使用原 id；
    否则使用 uuid5 稳定生成。
    """
    if raw_id:
        return str(raw_id)

    base = f"{source}:{title}:{author}:{content[:80]}"
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, base))


def load_poems(author_map: dict[tuple[str, str], dict]) -> list[dict]:
    """
    读取诗词正文数据。

    支持：
    1. 唐诗三百首.json
    2. poet.tang.*.json
    3. poet.song.*.json

    处理策略：
    - 优先读取 唐诗三百首.json；
    - 再读取 poet.*.json；
    - 如果 title + author + content 完全重复，保留先出现的版本；
    - 因为 唐诗三百首.json 优先读取，所以重复时优先保留它的 tags。
    """
    tang300_files = find_json_files("唐诗三百首.json")
    poet_files = find_json_files("poet.*.json")

    poem_files = tang300_files + poet_files

    if not poem_files:
        print("[警告] 未找到 poet.*.json 或 唐诗三百首.json")
        return []

    poems: list[dict] = []
    seen_content = set()

    for fp in poem_files:
        dynasty, corpus_scope, source = infer_poem_source(fp)

        data = load_json(fp)

        if not isinstance(data, list):
            print(f"[跳过] {fp} 不是 JSON 数组结构")
            continue

        print(f"读取诗词文件：{fp}，来源类型：{source}，数量：{len(data)}")

        for item in data:
            if not isinstance(item, dict):
                continue

            title = clean_text(item.get("title"))
            author = clean_text(item.get("author"))

            raw_paragraphs = item.get("paragraphs", [])
            if isinstance(raw_paragraphs, str):
                raw_paragraphs = [raw_paragraphs]
            if not isinstance(raw_paragraphs, list):
                raw_paragraphs = []

            paragraphs = [clean_line(x) for x in raw_paragraphs if clean_line(x)]
            content = "\n".join(paragraphs)

            if not title or not author or not content:
                continue

            dedup_key = (title, author, content)
            if dedup_key in seen_content:
                continue
            seen_content.add(dedup_key)

            author_info = author_map.get((dynasty, author)) or author_map.get(("any", author)) or {}

            poem_id = make_poem_id(
                source=source,
                title=title,
                author=author,
                content=content,
                raw_id=item.get("id"),
            )

            tags = normalize_tags(item.get("tags"))

            row = {
                "poem_id": poem_id,
                "title": title,
                "author": author,
                "dynasty": dynasty,
                "corpus_scope": corpus_scope,
                "source_file_type": source,
                "content": content,
                "paragraphs": paragraphs,
                "line_count": len(paragraphs),
                "char_count": len(content.replace("\n", "")),
                "author_desc": author_info.get("desc", ""),
                "author_id": author_info.get("author_id", ""),

                # 唐诗三百首补充字段
                "tags": tags,
                "is_tang300": source == "tang300",

                # 以下字段后续由教师模型补充
                "translation": "",
                "annotation": "",
                "emotion": "",
                "background": "",
                "artistic_features": "",
                "appreciation": "",
            }

            poems.append(row)

    return poems


def make_base_chunks(poems: list[dict], authors: list[dict]) -> list[dict]:
    """
    生成基础版 RAG chunks。
    包括：
    - poem_full
    - poem_line
    - author_profile
    """
    chunks: list[dict] = []

    for p in poems:
        tags = p.get("tags", [])
        if not isinstance(tags, list):
            tags = []
        tag_text = "、".join(tags) if tags else ""

        meta = {
            "poem_id": p["poem_id"],
            "title": p["title"],
            "author": p["author"],
            "dynasty": p["dynasty"],
            "corpus_scope": p["corpus_scope"],
            "source_file_type": p["source_file_type"],
            "tags": tags,
            "is_tang300": p.get("is_tang300", False),
        }

        full_text = f"题目：{p['title']}\n作者：{p['author']}\n朝代：{p['dynasty']}"
        if tag_text:
            full_text += f"\n标签：{tag_text}"
        full_text += f"\n原文：\n{p['content']}"

        chunks.append({
            "doc_id": f"{p['poem_id']}::poem_full",
            "chunk_type": "poem_full",
            "text": full_text,
            "metadata": meta,
        })

        for idx, line in enumerate(p["paragraphs"], start=1):
            line_text = f"题目：{p['title']}\n作者：{p['author']}\n朝代：{p['dynasty']}"
            if tag_text:
                line_text += f"\n标签：{tag_text}"
            line_text += f"\n第{idx}句：{line}"

            chunks.append({
                "doc_id": f"{p['poem_id']}::line::{idx}",
                "chunk_type": "poem_line",
                "text": line_text,
                "metadata": {**meta, "line_no": idx},
            })

    for a in authors:
        if not a.get("desc"):
            continue

        chunks.append({
            "doc_id": f"author::{a['author_id']}",
            "chunk_type": "author_profile",
            "text": f"作者：{a['name']}\n朝代：{a['dynasty']}\n简介：{a['desc']}",
            "metadata": {
                "author_id": a["author_id"],
                "author": a["name"],
                "dynasty": a["dynasty"],
                "source": a["source"],
            },
        })

    return chunks


def select_enrichment_candidates(poems: list[dict], limit: int = 1000) -> list[dict]:
    """
    选择用于教师模型补充解释字段的候选诗词。

    优先级：
    1. 唐诗三百首精选诗；
    2. 名家作品；
    3. 唐诗核心语料；
    4. 篇幅适中；
    5. 有作者简介。
    """
    famous_authors = {
        "李白", "杜甫", "王维", "白居易", "孟浩然", "王昌龄", "李商隐", "杜牧", "岑参", "高适",
        "韦应物", "刘禹锡", "柳宗元", "韩愈", "元稹", "贾岛", "孟郊", "张九龄", "王勃", "骆宾王",
        "常建", "李颀", "崔颢", "王之涣", "王翰", "刘长卿", "韦庄", "温庭筠", "张祜", "许浑",
        "宋太祖", "苏轼", "陆游", "王安石", "欧阳修", "黄庭坚", "杨万里", "范成大",
    }

    def score(p: dict) -> tuple[int, int, str]:
        s = 0

        if p.get("source_file_type") == "tang300" or p.get("is_tang300"):
            s += 120

        if p.get("author") in famous_authors:
            s += 100

        if p.get("corpus_scope") == "tang_core":
            s += 50

        if 10 <= p.get("char_count", 0) <= 120:
            s += 30

        if p.get("author_desc"):
            s += 20

        # 分数越高越靠前；字数越短越靠前；标题用于稳定排序
        return (-s, p.get("char_count", 999999), p.get("title", ""))

    selected = sorted(poems, key=score)[:limit]
    return selected


def make_eval_questions(poems: list[dict], limit: int = 200) -> list[dict]:
    """
    生成基础 RAG 检索评估问题。
    优先从唐诗三百首和唐诗核心语料中生成。
    """
    rows: list[dict] = []

    sorted_poems = sorted(
        poems,
        key=lambda p: (
            0 if p.get("is_tang300") else 1,
            0 if p.get("corpus_scope") == "tang_core" else 1,
            p.get("char_count", 999999),
        )
    )

    sample = sorted_poems[:limit]

    for p in sample:
        first_line = p["paragraphs"][0] if p.get("paragraphs") else ""

        rows.extend([
            {
                "question": f"《{p['title']}》的作者是谁？",
                "expected_answer_hint": p["author"],
                "target_poem_id": p["poem_id"],
                "task_type": "author_lookup",
                "source_file_type": p.get("source_file_type", ""),
                "is_tang300": p.get("is_tang300", False),
            },
            {
                "question": f"{first_line} 出自哪首诗？",
                "expected_answer_hint": p["title"],
                "target_poem_id": p["poem_id"],
                "task_type": "line_to_title",
                "source_file_type": p.get("source_file_type", ""),
                "is_tang300": p.get("is_tang300", False),
            },
            {
                "question": f"请对《{p['title']}》进行内容理解和情感分析。",
                "expected_answer_hint": p["title"],
                "target_poem_id": p["poem_id"],
                "task_type": "analysis_generation",
                "source_file_type": p.get("source_file_type", ""),
                "is_tang300": p.get("is_tang300", False),
            },
        ])

    return rows[:limit]


def main() -> None:
    ensure_dirs()
    maybe_extract_zip()

    authors, author_map = load_authors()
    poems = load_poems(author_map)

    base_chunks = make_base_chunks(poems, authors)
    candidates = select_enrichment_candidates(poems, limit=1000)
    eval_questions = make_eval_questions(poems, limit=200)

    write_jsonl(OUT_DIR / "authors_clean.jsonl", authors)
    write_jsonl(OUT_DIR / "poems_clean.jsonl", poems)
    write_jsonl(OUT_DIR / "rag_base_chunks.jsonl", base_chunks)
    write_jsonl(OUT_DIR / "enrichment_candidates.jsonl", candidates)
    write_jsonl(OUT_DIR / "rag_eval_questions.jsonl", eval_questions)

    stats = {
        "authors_total": len(authors),
        "poems_total": len(poems),
        "chunks_base_total": len(base_chunks),
        "enrichment_candidates_total": len(candidates),
        "eval_questions_total": len(eval_questions),
        "poem_by_corpus_scope": dict(Counter(p["corpus_scope"] for p in poems)),
        "poem_by_source_file_type": dict(Counter(p["source_file_type"] for p in poems)),
        "poem_by_dynasty": dict(Counter(p["dynasty"] for p in poems)),
        "tang300_total": sum(1 for p in poems if p.get("is_tang300")),
        "warning": "若 poem_by_source_file_type 中没有 poet.tang，则当前诗歌正文不是严格全唐诗核心语料。",
    }

    with (OUT_DIR / "statistics.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("\n处理完成：")
    print(f"- authors_clean.jsonl: {len(authors)}")
    print(f"- poems_clean.jsonl: {len(poems)}")
    print(f"- rag_base_chunks.jsonl: {len(base_chunks)}")
    print(f"- enrichment_candidates.jsonl: {len(candidates)}")
    print(f"- rag_eval_questions.jsonl: {len(eval_questions)}")
    print(f"- 唐诗三百首读入数量: {stats['tang300_total']}")
    print("\n来源统计：")
    for k, v in stats["poem_by_source_file_type"].items():
        print(f"  {k}: {v}")
    print("\n下一步：python scripts/02_make_enrichment_prompts.py --limit 1000")


if __name__ == "__main__":
    main()