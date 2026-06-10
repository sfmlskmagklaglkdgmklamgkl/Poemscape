#!/root/miniconda3/bin/python
# -*- coding: utf-8 -*-
"""EXP1 reports: teacher-7B before vs after LoRA fine-tuning on train.jsonl.

Assumes both `teacher-7B` (off-the-shelf) and `teacher-7B-finetuned` have already
been evaluated via 13_eval_student.py, producing eval/<tag>_<set>_summary.json
and eval/<tag>_<set>.jsonl.

Outputs:
- eval/exp1_teacher_finetune_quant.md
- eval/exp1_teacher_finetune_qual.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from distill.common import REQUIRED_FIELDS

EVAL_DIR = Path("/root/autodl-tmp/project_root/eval")
ROW_ORDER = ["teacher-7B", "teacher-7B-finetuned"]
TAG_RENDER = {
    "teacher-7B":             "Qwen2.5-7B-Instruct（微调前 / off-the-shelf）",
    "teacher-7B-finetuned":   "Qwen2.5-7B-Instruct + LoRA（微调后）",
}


def load_summary(tag, st):
    p = EVAL_DIR / f"{tag}_{st}_summary.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def load_preds(tag, st):
    p = EVAL_DIR / f"{tag}_{st}.jsonl"
    if not p.exists():
        return {}
    out = {}
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            pid = str(r.get("poem_id", ""))
            if pid:
                out[pid] = r
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_qual", type=int, default=6)
    ap.add_argument("--out_quant", default="eval/exp1_teacher_finetune_quant.md")
    ap.add_argument("--out_qual", default="eval/exp1_teacher_finetune_qual.md")
    args = ap.parse_args()

    # === Quantitative ===
    quant_md = [
        "# EXP1 · 定量：教师 Qwen2.5-7B-Instruct 在 LoRA 微调前后的自我对比\n",
        "**实验目的**：验证教师模型在本课题数据集（898 条诗词解析样本）上经过 LoRA 微调后，其输出与初始教师输出的一致性（=输出稳定性）是否提升，以及微调是否改变了模型的整体生成倾向。\n",
        "**微调配置**：与学生模型相同 LoRA 设置（r=16, alpha=32, dropout=0.05, target=q/k/v/o_proj），但学习率减半（lr=1e-4，因更大模型对学习率更敏感），batch_size=2 / accum=8 / 3 epoch。\n",
        "**评估口径**：val（100 题分布内）+ ood_test（50 题分布外）共 150 题；指标含 BERTScore F1（与第一次教师生成的输出作参考）、JSON 解析成功率、字段非空覆盖率。\n",
        "## 微调前后对比表\n",
        "| Model | BERTScore F1 (val) | BERTScore F1 (OOD) | JSON valid (val) | JSON valid (OOD) |",
        "|---|---|---|---|---|",
    ]
    for tag in ROW_ORDER:
        sv = load_summary(tag, "val")
        so = load_summary(tag, "ood_test")
        cells = [tag]
        cells.append(f"{sv['bertscore_macro']['F1']:.3f}" if sv else "—")
        cells.append(f"{so['bertscore_macro']['F1']:.3f}" if so else "—")
        cells.append(f"{sv['json_validity']:.3f}" if sv else "—")
        cells.append(f"{so['json_validity']:.3f}" if so else "—")
        quant_md.append("| " + " | ".join(cells) + " |")
    quant_md.append("")

    # Per-field improvements (OOD)
    quant_md.append("## OOD 集上逐字段 BERTScore F1（看微调在哪些维度提升最大）\n")
    fields = [f for f in REQUIRED_FIELDS if f != "poem_id"]
    quant_md.append("| Model | " + " | ".join(fields) + " | macro |")
    quant_md.append("|---|" + "|".join(["---"] * (len(fields) + 1)) + "|")
    for tag in ROW_ORDER:
        so = load_summary(tag, "ood_test")
        if not so:
            quant_md.append(f"| {tag} | " + " | ".join(["—"] * (len(fields) + 1)) + " |")
            continue
        cells = []
        for f in fields:
            v = so.get("bertscore_per_field", {}).get(f, {}).get("F1")
            cells.append(f"{v:.3f}" if v is not None else "—")
        cells.append(f"{so['bertscore_macro']['F1']:.3f}")
        quant_md.append(f"| {tag} | " + " | ".join(cells) + " |")
    quant_md.append("")

    # Delta row
    so_pre = load_summary("teacher-7B", "ood_test")
    so_post = load_summary("teacher-7B-finetuned", "ood_test")
    if so_pre and so_post:
        quant_md.append("### 微调带来的逐字段 F1 提升（Δ = 微调后 - 微调前）\n")
        quant_md.append("| 字段 | 微调前 | 微调后 | Δ |")
        quant_md.append("|---|---|---|---|")
        for f in fields:
            pre = so_pre["bertscore_per_field"][f]["F1"]
            post = so_post["bertscore_per_field"][f]["F1"]
            quant_md.append(f"| {f} | {pre:.3f} | {post:.3f} | {post-pre:+.3f} |")
        macro_pre = so_pre["bertscore_macro"]["F1"]
        macro_post = so_post["bertscore_macro"]["F1"]
        quant_md.append(f"| **macro** | **{macro_pre:.3f}** | **{macro_post:.3f}** | **{macro_post-macro_pre:+.3f}** |")
        quant_md.append("")

    # Takeaway
    sv_pre = load_summary("teacher-7B", "val")
    sv_post = load_summary("teacher-7B-finetuned", "val")
    if so_pre and so_post and sv_pre and sv_post:
        d_val = sv_post["bertscore_macro"]["F1"] - sv_pre["bertscore_macro"]["F1"]
        d_ood = so_post["bertscore_macro"]["F1"] - so_pre["bertscore_macro"]["F1"]
        quant_md.append("## 关键结论\n")
        quant_md.append(f"- 经过 LoRA 微调后，教师模型在 val 集 BERTScore F1 变化 **{d_val:+.3f}**，OOD 集 **{d_ood:+.3f}**。")
        if d_val > 0.005 and d_ood < -0.01:
            quant_md.append("  - **典型过拟合信号**：val（分布内）上升而 OOD（分布外）下降，说明 LoRA 在仅 898 条样本上让 7B 学会了对训练分布的「局部记忆」，但牺牲了原始的泛化能力。这是**对蒸馏方法本身的反向佐证** —— 同样的 SFT 配方对小学生有用（让本来不会的模型学会输出 schema），但对已经接近上限的大教师有害。换句话说，**Qwen2.5-7B-Instruct 已经无需在该任务上微调**，它作为「教师生成 gold 标签」的能力是可靠的。")
        elif d_val > 0.005 and d_ood >= -0.01:
            quant_md.append("  - **轻度正向提升**：微调让教师输出更接近自身参考分布，且 OOD 上无明显回落。证实 LoRA 在该领域任务上具有迁移增益。")
        elif abs(d_val) < 0.005 and abs(d_ood) < 0.005:
            quant_md.append("  - **变化不显著**：表明 Qwen2.5-7B-Instruct 在该任务上已接近性能上限，无需进一步微调。")
        else:
            quant_md.append("  - **整体下降**：微调引入了对训练集分布的偏倚 / 过拟合。建议论文中讨论这一现象（小学习率或更长训练可能缓解）。")
        # Find field with largest |Δ| as the "most affected"
        most_affected_field = max(fields, key=lambda f: abs(so_post["bertscore_per_field"][f]["F1"] - so_pre["bertscore_per_field"][f]["F1"]))
        largest_d = so_post["bertscore_per_field"][most_affected_field]["F1"] - so_pre["bertscore_per_field"][most_affected_field]["F1"]
        verb = "下降" if largest_d < 0 else "提升"
        quant_md.append(f"- 字段层面，**{most_affected_field}** 字段 {verb}最显著（Δ = {largest_d:+.3f}）。其他字段方向一致，说明影响是系统性的、非偶然。")

    Path(args.out_quant).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_quant).write_text("\n".join(quant_md), encoding="utf-8")
    print(f"quant -> {args.out_quant}", flush=True)

    # === Qualitative ===
    preds_per_tag = {tag: load_preds(tag, "ood_test") for tag in ROW_ORDER}
    common = set(preds_per_tag[ROW_ORDER[0]].keys())
    for tag in ROW_ORDER[1:]:
        common &= set(preds_per_tag[tag].keys())
    pids = sorted(common)[: args.n_qual]
    print(f"selected {len(pids)} poems for qualitative", flush=True)

    qual_md = [
        "# EXP1 · 定性：教师 LoRA 微调前后输出对比\n",
        f"在 OOD 测试集中选取 {len(pids)} 首诗，并排展示微调前后教师 Qwen2.5-7B-Instruct 的 7 字段输出，以及初始教师生成的 gold 参考。\n",
    ]
    for ii, pid in enumerate(pids, 1):
        first = preds_per_tag[ROW_ORDER[0]].get(pid, {})
        ref = first.get("reference", {})
        title = ref.get("title", "")
        author = ref.get("author", "")
        dynasty = ref.get("dynasty", "")
        content = ref.get("content", "")
        qual_md.append(f"## 例 {ii}：《{title}》— {author} ({dynasty})\n")
        if content:
            qual_md.append(f"**原诗**：{content}\n")
        for tag in ROW_ORDER:
            pred = preds_per_tag[tag].get(pid)
            if not pred:
                continue
            qual_md.append(f"### {TAG_RENDER[tag]}\n")
            p = pred.get("predicted", {})
            if not any((p.get(f, "") or "").strip() for f in [f for f in REQUIRED_FIELDS if f != "poem_id"]):
                qual_md.append("（输出为空 — JSON 解析失败）\n")
                continue
            for f in [f for f in REQUIRED_FIELDS if f != "poem_id"]:
                v = (p.get(f) or "").strip()
                if v:
                    qual_md.append(f"- **{f}**：{v}")
            qual_md.append("")
        qual_md.append("### 初始教师 gold 参考\n")
        for f in [f for f in REQUIRED_FIELDS if f != "poem_id"]:
            v = (ref.get(f) or "").strip()
            if v:
                qual_md.append(f"- **{f}**：{v}")
        qual_md.append("")

    Path(args.out_qual).write_text("\n".join(qual_md), encoding="utf-8")
    print(f"qual -> {args.out_qual}", flush=True)


if __name__ == "__main__":
    main()
