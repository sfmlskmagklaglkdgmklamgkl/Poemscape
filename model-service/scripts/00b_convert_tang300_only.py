# -*- coding: utf-8 -*-
"""
只转换 data/raw/唐诗三百首.json 这一个文件。

功能：
1. 读取 data/raw/唐诗三百首.json
2. 将其中所有字符串字段从繁体转换为简体
3. 输出到 data/raw/唐诗三百首_简体.json
4. 不处理 data/raw 目录下其他文件
5. 不覆盖原文件
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from opencc import OpenCC


SRC_PATH = Path("data/raw/唐诗三百首.json")
OUT_PATH = Path("data/raw/唐诗三百首_简体.json")

cc = OpenCC("t2s")


def convert_obj(obj: Any) -> Any:
    """
    递归转换 JSON 对象中的所有字符串。
    dict、list 会继续递归；其他类型保持不变。
    """
    if isinstance(obj, str):
        return cc.convert(obj)

    if isinstance(obj, list):
        return [convert_obj(item) for item in obj]

    if isinstance(obj, dict):
        return {key: convert_obj(value) for key, value in obj.items()}

    return obj


def main() -> None:
    if not SRC_PATH.exists():
        raise FileNotFoundError(f"未找到文件：{SRC_PATH}")

    print(f"输入文件：{SRC_PATH}")
    print(f"输出文件：{OUT_PATH}")

    with SRC_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)

    converted_data = convert_obj(data)

    with OUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(converted_data, f, ensure_ascii=False, indent=2)

    print("转换完成。")

    # 抽样展示第一条，便于确认转换效果
    if isinstance(converted_data, list) and converted_data:
        first = converted_data[0]
        print("\n第一条转换后示例：")
        print("author:", first.get("author", ""))
        print("title:", first.get("title", ""))
        paragraphs = first.get("paragraphs", [])
        if paragraphs:
            print("paragraph[0]:", paragraphs[0])


if __name__ == "__main__":
    main()