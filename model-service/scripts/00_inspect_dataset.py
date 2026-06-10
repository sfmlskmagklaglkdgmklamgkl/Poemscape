# -*- coding: utf-8 -*-
"""
检查当前数据目录是否满足项目要求。
路径均为相对路径：默认读取 data/raw。
如果 data/raw 里只有 zip，会临时读取 zip 文件名列表，不强制解压。
"""
from __future__ import annotations

import zipfile
from pathlib import Path
from collections import Counter

RAW_DIR = Path("data/raw")


def list_files() -> list[str]:
    files = []
    if RAW_DIR.exists():
        files.extend(str(p.relative_to(RAW_DIR)) for p in RAW_DIR.rglob("*.json"))
        zips = list(RAW_DIR.glob("*.zip"))
        for z in zips:
            with zipfile.ZipFile(z, "r") as archive:
                files.extend(archive.namelist())
    return sorted(set(files))


def main() -> None:
    files = list_files()
    if not files:
        print("未在 data/raw 下发现 json 或 zip。请先把原始 json 文件放入 data/raw。")
        return

    counter = Counter()
    for name in files:
        base = Path(name).name
        if base.startswith("poet.tang.") and base.endswith(".json"):
            counter["poet.tang"] += 1
        elif base.startswith("poet.song.") and base.endswith(".json"):
            counter["poet.song"] += 1
        elif base == "authors.tang.json":
            counter["authors.tang"] += 1
        elif base == "authors.song.json":
            counter["authors.song"] += 1
        elif base == "唐诗三百首.json":
            counter["tang300"] += 1
        else:
            counter["other"] += 1

    print("数据文件统计：")
    for k in ["poet.tang", "poet.song", "authors.tang", "authors.song", "tang300", "other"]:
        print(f"- {k}: {counter[k]}")

    if counter["poet.tang"] == 0:
        print("\n[重要提醒] 当前未发现 poet.tang.*.json。")
        print("如果你的目标是严格的“全唐诗核心语料”，需要补充 poet.tang.*.json。")
    else:
        print("\n已发现 poet.tang.*.json，可作为全唐诗核心语料。")

    if counter["tang300"] > 0:
        print("已发现 唐诗三百首.json，将作为唐诗精选补充语料读取。")

    print("\n建议下一步：运行 python scripts/01_prepare_base_corpus.py")


if __name__ == "__main__":
    main()