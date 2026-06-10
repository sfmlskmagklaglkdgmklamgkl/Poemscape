# -*- coding: utf-8 -*-
"""LLM-as-judge pairwise A/B blind eval. Judge = teacher 7B.

Compares student vs teacher on 30 OOD samples, 6 dimensions, with position-swap.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent.parent))
from distill.common import read_jsonl, REQUIRED_FIELDS

DIMS = ["翻译准确", "情感命中", "注释贴切", "背景克制", "手法到位", "整体可读"]

JUDGE_SYSTEM = """你是公正的古典诗词点评裁判。你会看到一首古诗、以及两份匿名的"7字段解析答案"A 和 B。
请按 6 个维度比较 A 和 B 哪份更好（或持平），严格按 JSON 输出，不要解释。"""

JUDGE_USER_TPL = """【古诗】
题目：{title}
作者：{author}
朝代：{dynasty}
原文：
{content}

【答案 A】
{answer_a}

【答案 B】
{answer_b}

请按下列 6 个维度逐一判定，每个维度只能填 "A"、"B" 或 "TIE"。
维度：翻译准确 / 情感命中 / 注释贴切 / 背景克制 / 手法到位 / 整体可读

只输出如下 JSON：
{{
  "翻译准确": "A|B|TIE",
  "情感命中": "A|B|TIE",
  "注释贴切": "A|B|TIE",
  "背景克制": "A|B|TIE",
  "手法到位": "A|B|TIE",
  "整体可读": "A|B|TIE"
}}"""


def render_answer(row: dict) -> str:
    lines = []
    for fld in REQUIRED_FIELDS:
        if fld == "poem_id":
            continue
        lines.append(f"【{fld}】{row.get(fld, '')}")
    return "\n".join(lines)


def parse_judge_response(text: str) -> dict | None:
    t = text.strip()
    t = re.sub(r"^```json\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    m = re.search(r"\{.*\}", t, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None
    for k in DIMS:
        if obj.get(k) not in ("A", "B", "TIE"):
            return None
    return obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="/root/autodl-tmp/project_root/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--ood", default="/root/autodl-tmp/project_root/data/processed/distill/ood_test.jsonl")
    ap.add_argument("--teacher_preds", required=True,
                    help="eval/teacher-7B_ood_test.jsonl (gold candidate)")
    ap.add_argument("--student_preds", required=True,
                    help="eval/distilled-1.5B_ood_test.jsonl etc.")
    ap.add_argument("--student_tag", required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ood = {str(r["poem_id"]): r for r in read_jsonl(args.ood)}
    teacher = {str(r["poem_id"]): r["predicted"] for r in read_jsonl(args.teacher_preds)}
    student = {str(r["poem_id"]): r["predicted"] for r in read_jsonl(args.student_preds)}

    common_ids = list(teacher.keys() & student.keys() & ood.keys())[: args.n]
    print(f"pairing {len(common_ids)} poems", flush=True)

    tok = AutoTokenizer.from_pretrained(args.judge, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.judge, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True,
    )
    model.eval()

    pair_rows = []
    for i, pid in enumerate(common_ids):
        poem = ood[pid]
        ta = render_answer(teacher[pid])
        st = render_answer(student[pid])
        for swap, (a_text, a_who, b_text, b_who) in enumerate(
                [(st, args.student_tag, ta, "teacher-7B"),
                 (ta, "teacher-7B", st, args.student_tag)]):
            user = JUDGE_USER_TPL.format(
                title=poem.get("title", ""), author=poem.get("author", ""),
                dynasty=poem.get("dynasty", ""), content=poem.get("content", ""),
                answer_a=a_text, answer_b=b_text,
            )
            messages = [
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": user},
            ]
            text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tok([text], return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=200,
                                     temperature=0.1, top_p=0.9, do_sample=True,
                                     repetition_penalty=1.05)
            raw = tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            verdict = parse_judge_response(raw)
            pair_rows.append({
                "poem_id": pid, "swap": swap, "a_who": a_who, "b_who": b_who,
                "verdict": verdict, "raw": raw,
            })
            print(f"  [{i+1}/{len(common_ids)}] swap={swap} parsed={bool(verdict)}", flush=True)

    from collections import Counter
    dim_stats = {dim: Counter() for dim in DIMS}
    for row in pair_rows:
        v = row["verdict"]
        if not v:
            continue
        student_is_A = (row["a_who"] == args.student_tag)
        for dim in DIMS:
            pick = v.get(dim)
            if pick == "TIE":
                dim_stats[dim]["TIE"] += 1
            elif (pick == "A" and student_is_A) or (pick == "B" and not student_is_A):
                dim_stats[dim]["student_win"] += 1
            else:
                dim_stats[dim]["student_loss"] += 1

    def norm_score(c: Counter) -> float:
        total = c["student_win"] + c["TIE"] + c["student_loss"]
        if total == 0:
            return 0.0
        return (c["student_win"] + 0.5 * c["TIE"]) / total

    summary = {
        "student_tag": args.student_tag,
        "n_pairs": len(pair_rows) // 2,
        "per_dim": {dim: dict(dim_stats[dim], norm=norm_score(dim_stats[dim])) for dim in DIMS},
        "overall_norm": sum(norm_score(dim_stats[d]) for d in DIMS) / len(DIMS),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pair_path = out_path.with_suffix(".pairs.jsonl")
    with pair_path.open("w", encoding="utf-8") as f:
        for r in pair_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"pairs -> {pair_path}\nsummary -> {out_path}")


if __name__ == "__main__":
    main()
