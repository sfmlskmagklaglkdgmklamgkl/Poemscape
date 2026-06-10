# -*- coding: utf-8 -*-
"""Aggregate all eval summaries + latency + judge into the final headline table."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

MODEL_ORDER = ["teacher-7B", "base-1.5B", "distilled-1.5B", "base-0.5B", "distilled-0.5B"]


def load_json(p: Path):
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", default="eval")
    ap.add_argument("--out_md", default="eval/final_matrix.md")
    ap.add_argument("--out_csv", default="eval/final_matrix.csv")
    args = ap.parse_args()

    eval_dir = Path(args.eval_dir)
    latency = {x["tag"]: x for x in (load_json(eval_dir / "latency.json") or [])}
    judges = {}
    for tag in MODEL_ORDER:
        j = load_json(eval_dir / f"judge_{tag}.json")
        if j:
            judges[tag] = j

    rows = []
    for tag in MODEL_ORDER:
        row = {"tag": tag}
        for st in ["val", "ood_test"]:
            s = load_json(eval_dir / f"{tag}_{st}_summary.json")
            if s:
                row[f"bertscore_F1_{st}"] = s["bertscore_macro"]["F1"]
                row[f"json_validity_{st}"] = s["json_validity"]
        if tag in latency:
            row["first_token_ms"] = latency[tag]["first_token_ms_mean"]
            row["total_ms"] = latency[tag]["total_ms_mean"]
            row["tok_per_sec"] = latency[tag]["tok_per_sec_mean"]
            row["vram_gb"] = latency[tag]["peak_vram_gb_max"]
        if tag in judges:
            row["llm_judge_norm"] = judges[tag]["overall_norm"]
        rows.append(row)

    cols = ["tag", "bertscore_F1_val", "bertscore_F1_ood_test",
            "json_validity_val", "json_validity_ood_test",
            "llm_judge_norm", "first_token_ms", "total_ms", "tok_per_sec", "vram_gb"]
    headers = ["Model", "BERTScore F1\n(val)", "BERTScore F1\n(OOD)",
               "JSON valid\n(val)", "JSON valid\n(OOD)",
               "LLM-judge\nnorm", "First-token\n(ms)", "Total\n(ms)", "tok/s", "VRAM\n(GB)"]
    md = ["| " + " | ".join(h.replace("\n", " ") for h in headers) + " |",
          "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        line = []
        for c, h in zip(cols, headers):
            v = r.get(c)
            if v is None:
                line.append("—")
            elif isinstance(v, float):
                if "validity" in c or "norm" in c or c.startswith("bertscore"):
                    line.append(f"{v:.3f}")
                elif "ms" in c:
                    line.append(f"{v:.0f}")
                elif c == "tok_per_sec":
                    line.append(f"{v:.1f}")
                elif c == "vram_gb":
                    line.append(f"{v:.1f}")
                else:
                    line.append(f"{v}")
            else:
                line.append(str(v))
        md.append("| " + " | ".join(line) + " |")
    Path(args.out_md).write_text("\n".join(md) + "\n", encoding="utf-8")

    with Path(args.out_csv).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([r.get(c, "") for c in cols])

    print(open(args.out_md, encoding="utf-8").read())
    print(f"-> {args.out_md} + {args.out_csv}")


if __name__ == "__main__":
    main()
