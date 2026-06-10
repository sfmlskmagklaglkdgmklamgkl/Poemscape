#!/root/miniconda3/bin/python
# -*- coding: utf-8 -*-
"""V1 · 一键生成毕设全部实验图表 (matplotlib)。

输入：eval/*.json （所有 _summary.json / judge_*.json / latency.json / exp3_*.json / rag_sanity_summary.json）
输出：eval/plots/*.png（共 8 张图）

生成的图表：
  1. plot1_bertscore_main.png         主表：5 模型 BERTScore F1 (val/OOD) 柱状图
  2. plot2_per_field_heatmap.png      逐字段 BERTScore F1 热力图 (5×6)
  3. plot3_latency_throughput.png     首-token 延迟与 tok/s 对比
  4. plot4_vram.png                   峰值显存对比
  5. plot5_judge_radar.png            LLM-judge 雷达图（distilled 1.5B / 0.5B vs 教师 0.5 线）
  6. plot6_rag_recall.png             RAG Recall@K 折线图（4 类问题）
  7. plot7_exp1_teacher_ft.png        教师微调前后逐字段差异 (EXP1)
  8. plot8_exp3_rag_ablation.png      有无 RAG 对比 (EXP3)

字体：默认走 matplotlib 自带；中文先试 SimHei/Noto Sans CJK，不存在则退回 DejaVu（中文会显示为方块，但不影响图形）。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

EVAL_DIR = Path("eval")
PLOTS_DIR = EVAL_DIR / "plots"


def setup_cjk_font():
    """Try to use a CJK font that supports Chinese; fall back to default."""
    candidates = [
        "Noto Sans CJK SC", "Noto Sans CJK", "Noto Serif CJK SC",
        "WenQuanYi Zen Hei", "WenQuanYi Micro Hei",
        "SimHei", "Microsoft YaHei", "PingFang SC", "Heiti SC",
        "Source Han Sans SC", "Source Han Sans CN",
        "AR PL UMing CN", "AR PL UKai CN",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name] + plt.rcParams.get("font.sans-serif", [])
            plt.rcParams["axes.unicode_minus"] = False
            print(f"[font] using CJK font: {name}", flush=True)
            return name
    # Try registering common Linux paths
    for p in [
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK.ttc",
    ]:
        if Path(p).exists():
            try:
                fm.fontManager.addfont(p)
                name = fm.FontProperties(fname=p).get_name()
                plt.rcParams["font.sans-serif"] = [name]
                plt.rcParams["axes.unicode_minus"] = False
                print(f"[font] registered CJK font from {p}: {name}", flush=True)
                return name
            except Exception as e:
                print(f"[font] failed registering {p}: {e}", flush=True)
    print("[font] no CJK font found; Chinese labels will fall back to default", flush=True)
    return None


def load_summary(tag: str, suffix: str) -> dict | None:
    """suffix: 'val' or 'ood_test'"""
    p = EVAL_DIR / f"{tag}_{suffix}_summary.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def plot1_bertscore_main():
    tags = ["teacher-7B", "base-1.5B", "distilled-1.5B", "base-0.5B", "distilled-0.5B"]
    val_f1, ood_f1 = [], []
    for t in tags:
        v = load_summary(t, "val")
        o = load_summary(t, "ood_test")
        val_f1.append(v["bertscore_macro"]["F1"] if v else 0)
        ood_f1.append(o["bertscore_macro"]["F1"] if o else 0)

    x = np.arange(len(tags))
    w = 0.36
    fig, ax = plt.subplots(figsize=(10, 5.5))
    b1 = ax.bar(x - w/2, val_f1, w, label="val (in-distribution)", color="#4C72B0")
    b2 = ax.bar(x + w/2, ood_f1, w, label="ood_test (out-of-distribution)", color="#DD8452")
    for b in [b1, b2]:
        for rect in b:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width()/2, h + 0.005,
                    f"{h:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(tags, rotation=15)
    ax.set_ylabel("BERTScore F1 (vs teacher gold)")
    ax.set_ylim(0, 1.0)
    ax.set_title("Plot 1 · 主表：BERTScore F1 跨模型对比 (val vs OOD)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = PLOTS_DIR / "plot1_bertscore_main.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  wrote {out}", flush=True)


def plot2_per_field_heatmap():
    tags = ["teacher-7B", "base-1.5B", "distilled-1.5B", "base-0.5B", "distilled-0.5B"]
    fields = ["translation", "annotation", "emotion", "background", "artistic_features", "appreciation"]
    mat = np.zeros((len(tags), len(fields)))
    for i, t in enumerate(tags):
        o = load_summary(t, "ood_test")
        if not o:
            continue
        bs = o.get("bertscore_per_field", {})
        for j, f in enumerate(fields):
            mat[i, j] = bs.get(f, {}).get("F1", 0)

    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(mat, aspect="auto", cmap="YlGn", vmin=0.4, vmax=1.0)
    ax.set_xticks(np.arange(len(fields)))
    ax.set_xticklabels(fields, rotation=20)
    ax.set_yticks(np.arange(len(tags)))
    ax.set_yticklabels(tags)
    for i in range(len(tags)):
        for j in range(len(fields)):
            ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center",
                    color="black" if mat[i,j] < 0.75 else "white", fontsize=10)
    ax.set_title("Plot 2 · 逐字段 BERTScore F1 (OOD 集) — 越绿越接近教师")
    fig.colorbar(im, ax=ax, label="BERTScore F1")
    fig.tight_layout()
    out = PLOTS_DIR / "plot2_per_field_heatmap.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  wrote {out}", flush=True)


def plot3_latency_throughput():
    p = EVAL_DIR / "latency.json"
    if not p.exists():
        print(f"  skip plot3: missing {p}", flush=True)
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    tags = [d["tag"] for d in data]
    first_ms = [d["first_token_ms_mean"] for d in data]
    tps = [d["tok_per_sec_mean"] for d in data]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    bars1 = ax1.bar(tags, first_ms, color="#C44E52")
    ax1.set_ylabel("first-token latency (ms)")
    ax1.set_title("首-token 延迟（越低越好）")
    for b in bars1:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width()/2, h + 1, f"{h:.0f}", ha="center", fontsize=9)
    ax1.tick_params(axis="x", rotation=15)
    ax1.grid(axis="y", alpha=0.3)

    bars2 = ax2.bar(tags, tps, color="#55A868")
    ax2.set_ylabel("tok/s")
    ax2.set_title("生成吞吐 tok/s（越高越好）")
    for b in bars2:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width()/2, h + 1, f"{h:.1f}", ha="center", fontsize=9)
    ax2.tick_params(axis="x", rotation=15)
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle("Plot 3 · 速度对比")
    fig.tight_layout()
    out = PLOTS_DIR / "plot3_latency_throughput.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  wrote {out}", flush=True)


def plot4_vram():
    p = EVAL_DIR / "latency.json"
    if not p.exists():
        print(f"  skip plot4: missing {p}", flush=True)
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    tags = [d["tag"] for d in data]
    vrams = [d["peak_vram_gb_max"] for d in data]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(tags, vrams, color=["#4C72B0", "#8172B2", "#CCB974", "#937860", "#DA8BC3"])
    for b, v in zip(bars, vrams):
        ax.text(b.get_x() + b.get_width()/2, v + 0.1, f"{v:.1f} GB", ha="center", fontsize=10)
    ax.set_ylabel("peak VRAM (GB)")
    ax.set_title("Plot 4 · 峰值显存（部署成本指示）")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = PLOTS_DIR / "plot4_vram.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  wrote {out}", flush=True)


def plot5_judge_radar():
    j15 = json.loads((EVAL_DIR / "judge_distilled-1.5B.json").read_text(encoding="utf-8"))
    j05 = json.loads((EVAL_DIR / "judge_distilled-0.5B.json").read_text(encoding="utf-8"))
    dims = ["翻译准确", "情感命中", "注释贴切", "背景克制", "手法到位", "整体可读"]
    v15 = [j15["per_dim"][d]["norm"] for d in dims]
    v05 = [j05["per_dim"][d]["norm"] for d in dims]

    angles = np.linspace(0, 2*np.pi, len(dims), endpoint=False).tolist()
    v15c = v15 + [v15[0]]
    v05c = v05 + [v05[0]]
    angles_c = angles + [angles[0]]
    teacher = [0.5] * (len(dims) + 1)

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    ax.plot(angles_c, teacher, color="black", linewidth=1.5, linestyle="--",
            label="teacher 0.5 (parity)")
    ax.plot(angles_c, v15c, color="#4C72B0", linewidth=2, label="distilled-1.5B")
    ax.fill(angles_c, v15c, color="#4C72B0", alpha=0.15)
    ax.plot(angles_c, v05c, color="#DD8452", linewidth=2, label="distilled-0.5B")
    ax.fill(angles_c, v05c, color="#DD8452", alpha=0.15)
    ax.set_xticks(angles)
    ax.set_xticklabels(dims)
    ax.set_ylim(0.3, 0.6)
    ax.set_yticks([0.35, 0.40, 0.45, 0.50, 0.55])
    ax.set_yticklabels(["0.35", "0.40", "0.45", "0.50 (持平)", "0.55"])
    ax.set_title("Plot 5 · LLM-judge 雷达图 (0.5 = 与教师 7B 持平)", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1))
    fig.tight_layout()
    out = PLOTS_DIR / "plot5_judge_radar.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  wrote {out}", flush=True)


def plot6_rag_recall():
    p = EVAL_DIR / "rag_sanity_summary.json"
    if not p.exists():
        print(f"  skip plot6: missing {p}", flush=True)
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    recall = data["recall"]
    ks = [1, 3, 5, 10, 20]
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = {"author_lookup": "#4C72B0", "line_to_title": "#DD8452",
              "analysis_generation": "#55A868", "overall": "black"}
    for cat, vals in recall.items():
        ys = [vals[f"@{k}"] for k in ks]
        ls = "-" if cat != "overall" else "--"
        lw = 2 if cat != "overall" else 2.5
        ax.plot(ks, ys, marker="o", label=f"{cat} (n={vals['n']})",
                color=colors.get(cat, None), linewidth=lw, linestyle=ls)
        for k, y in zip(ks, ys):
            ax.text(k, y + 0.02, f"{y:.2f}", ha="center", fontsize=8,
                    color=colors.get(cat, "black"))
    ax.set_xlabel("top-K")
    ax.set_ylabel("Recall@K")
    ax.set_title(f"Plot 6 · RAG Recall@K (FAISS index ntotal={data['index_ntotal']:,})")
    ax.set_xticks(ks)
    ax.set_ylim(0, 1.0)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = PLOTS_DIR / "plot6_rag_recall.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  wrote {out}", flush=True)


def plot7_exp1_teacher_ft():
    t = load_summary("teacher-7B", "ood_test")
    tf = load_summary("teacher-7B-finetuned", "ood_test")
    if not t or not tf:
        print("  skip plot7: missing teacher / teacher-ft summaries", flush=True)
        return
    fields = ["translation", "annotation", "emotion", "background", "artistic_features", "appreciation"]
    before = [t["bertscore_per_field"][f]["F1"] for f in fields]
    after = [tf["bertscore_per_field"][f]["F1"] for f in fields]
    delta = [a - b for a, b in zip(after, before)]

    x = np.arange(len(fields))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    w = 0.36
    ax1.bar(x - w/2, before, w, label="teacher-7B (微调前)", color="#4C72B0")
    ax1.bar(x + w/2, after, w, label="teacher-7B-finetuned (微调后)", color="#DD8452")
    ax1.set_xticks(x)
    ax1.set_xticklabels(fields, rotation=20)
    ax1.set_ylim(0, 1.0)
    ax1.set_ylabel("BERTScore F1 (OOD)")
    ax1.set_title("微调前后 F1（OOD 集）")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    colors = ["#C44E52" if d < 0 else "#55A868" for d in delta]
    ax2.bar(x, delta, color=colors)
    for i, d in enumerate(delta):
        ax2.text(i, d + (0.003 if d > 0 else -0.005), f"{d:+.3f}",
                 ha="center", va="bottom" if d > 0 else "top", fontsize=9)
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(fields, rotation=20)
    ax2.set_ylabel("Δ F1 (after - before)")
    ax2.set_title("Δ F1 — 红柱=过拟合下降，绿柱=提升")
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle("Plot 7 · EXP1 · 教师模型 LoRA 微调前后对比（OOD）")
    fig.tight_layout()
    out = PLOTS_DIR / "plot7_exp1_teacher_ft.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  wrote {out}", flush=True)


def plot8_exp3_rag_ablation():
    p = EVAL_DIR / "exp3_rag_ablation_summary.json"
    if not p.exists():
        print(f"  skip plot8: missing {p}", flush=True)
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    labels = ["no_rag", "with_rag"]
    bs = [data["no_rag"]["bertscore_macro_F1"], data["with_rag"]["bertscore_macro_F1"]]
    js = [data["no_rag"]["json_validity"], data["with_rag"]["json_validity"]]
    gen = [data["no_rag"]["avg_gen_ms"] / 1000, data["with_rag"]["avg_gen_ms"] / 1000]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, vals, ylabel, title, fmt, color in [
        (axes[0], bs, "BERTScore F1", "BERTScore F1 (越高越好)", "{:.3f}", "#4C72B0"),
        (axes[1], js, "JSON valid", "JSON 解析成功率", "{:.2f}", "#DD8452"),
        (axes[2], gen, "avg gen seconds", "平均生成耗时 (s)", "{:.2f}", "#55A868"),
    ]:
        bars = ax.bar(labels, vals, color=color)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, v + 0.005, fmt.format(v),
                    ha="center", fontsize=10)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(f"Plot 8 · EXP3 · 有无 RAG 对比 (n_poems={data['n_poems']})")
    fig.tight_layout()
    out = PLOTS_DIR / "plot8_exp3_rag_ablation.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  wrote {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", default="eval", help="包含 *.json 的目录")
    ap.add_argument("--plots_dir", default="eval/plots", help="输出图像目录")
    args = ap.parse_args()
    global EVAL_DIR, PLOTS_DIR
    EVAL_DIR = Path(args.eval_dir)
    PLOTS_DIR = Path(args.plots_dir)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    setup_cjk_font()
    print(f"==== generating plots into {PLOTS_DIR} ====", flush=True)
    plot1_bertscore_main()
    plot2_per_field_heatmap()
    plot3_latency_throughput()
    plot4_vram()
    plot5_judge_radar()
    plot6_rag_recall()
    plot7_exp1_teacher_ft()
    plot8_exp3_rag_ablation()
    print(f"==== done. listing {PLOTS_DIR}: ====", flush=True)
    for f in sorted(PLOTS_DIR.iterdir()):
        print(f"  {f.name}  ({f.stat().st_size/1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
