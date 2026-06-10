# -*- coding: utf-8 -*-
"""
检查 data/raw_simplified/*.json 中是否仍存在可被 OpenCC t2s 转换的字符串。

判断逻辑：
如果一个字符串再次经过 t2s 转换后发生变化，
说明其中可能仍有繁体字、异体字或 OpenCC 规则可处理的字符。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from opencc import OpenCC


CHECK_DIR = Path("data/raw_simplified")
cc = OpenCC("t2s")


def iter_strings(obj: Any):
    """
    递归遍历 JSON 对象中的所有字符串。
    """
    if isinstance(obj, str):
        yield obj

    elif isinstance(obj, list):
        for item in obj:
            yield from iter_strings(item)

    elif isinstance(obj, dict):
        for value in obj.values():
            yield from iter_strings(value)


def main() -> None:
    if not CHECK_DIR.exists():
        raise FileNotFoundError(f"未找到检查目录：{CHECK_DIR}")

    json_files = sorted(CHECK_DIR.glob("*.json"))

    if not json_files:
        raise RuntimeError(f"{CHECK_DIR} 下没有找到 .json 文件，请先运行转换脚本。")

    total_strings = 0
    changed_strings = 0
    examples = []

    for path in json_files:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        for text in iter_strings(data):
            total_strings += 1
            converted = cc.convert(text)

            if converted != text:
                changed_strings += 1

                if len(examples) < 20:
                    examples.append({
                        "file": str(path),
                        "before": text[:120],
                        "after": converted[:120],
                    })

    print(f"检查目录：{CHECK_DIR}")
    print(f"JSON 文件数：{len(json_files)}")
    print(f"字符串字段总数：{total_strings}")
    print(f"仍可被 t2s 改变的字符串数：{changed_strings}")

    if examples:
        print("\n发现仍可转换的示例：")
        for index, item in enumerate(examples, start=1):
            print(f"\n[{index}] 文件：{item['file']}")
            print(f"原文：{item['before']}")
            print(f"转换：{item['after']}")
    else:
        print("\n检查通过：未发现明显可继续转换的繁体字符串。")


if __name__ == "__main__":
    main()