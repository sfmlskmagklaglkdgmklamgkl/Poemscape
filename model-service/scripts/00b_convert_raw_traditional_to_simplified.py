# -*- coding: utf-8 -*-
"""
将 data/raw/*.json 中的繁体中文递归转换为简体中文，
并输出到 data/raw_simplified/*.json。

适配当前目录结构：
data/raw/
├─ authors.tang.json
├─ authors.song.json
├─ poet.tang.0.json
├─ poet.tang.1000.json
├─ poet.song.0.json
└─ ...

说明：
1. 不修改 data/raw 原始文件。
2. 只处理 data/raw 目录下的 .json 文件。
3. 递归转换 JSON 中所有字符串字段。
4. 保持原始文件名不变，输出到 data/raw_simplified。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from opencc import OpenCC


RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/raw_simplified")

# t2s = Traditional Chinese to Simplified Chinese
cc = OpenCC("t2s")


def convert_obj(obj: Any) -> Any:
    """
    递归转换 JSON 对象中的字符串。
    支持 dict、list、str，其余类型保持不变。
    """
    if isinstance(obj, str):
        return cc.convert(obj)

    if isinstance(obj, list):
        return [convert_obj(item) for item in obj]

    if isinstance(obj, dict):
        return {key: convert_obj(value) for key, value in obj.items()}

    return obj


def convert_json_file(src_path: Path, dst_path: Path) -> None:
    """
    读取单个 JSON 文件，转换其中所有字符串字段，并写入目标路径。
    """
    with src_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    converted_data = convert_obj(data)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with dst_path.open("w", encoding="utf-8") as f:
        json.dump(converted_data, f, ensure_ascii=False, indent=2)


def main() -> None:
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"未找到原始数据目录：{RAW_DIR}")

    json_files = sorted(RAW_DIR.glob("*.json"))

    if not json_files:
        raise RuntimeError(f"{RAW_DIR} 下没有找到 .json 文件，请检查数据目录。")

    print(f"输入目录：{RAW_DIR}")
    print(f"输出目录：{OUT_DIR}")
    print(f"发现 JSON 文件数量：{len(json_files)}")

    for index, src_path in enumerate(json_files, start=1):
        dst_path = OUT_DIR / src_path.name
        convert_json_file(src_path, dst_path)
        print(f"[{index}/{len(json_files)}] 已转换：{src_path} -> {dst_path}")

    print("\n繁体转简体完成。")
    print(f"简体数据已输出到：{OUT_DIR}")
    print("建议下一步运行检查脚本，确认转换效果。")


if __name__ == "__main__":
    main()