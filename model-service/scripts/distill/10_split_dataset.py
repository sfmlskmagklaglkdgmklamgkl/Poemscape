# -*- coding: utf-8 -*-
"""Split enrichment_outputs into train/val (898/100)."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))  # so we can `from distill.common import ...`
from distill.common import REQUIRED_FIELDS, build_prompt_from_poem, read_jsonl, response_to_json_string, write_jsonl


def load_candidates_by_id(path: Path) -> dict[str, dict]:
    """Return {poem_id: candidate_row} so we can look up the poem text for prompts."""
    out = {}
    for r in read_jsonl(path):
        pid = str(r.get("poem_id", "")).strip()
        if pid:
            out[pid] = r
    return out


def make_pair(teacher_row: dict, candidates: dict[str, dict]) -> dict | None:
    """Combine teacher's 7-field output with the original poem to produce (prompt, response)."""
    pid = str(teacher_row.get("poem_id", "")).strip()
    poem = candidates.get(pid)
    if not poem:
        return None
    prompt = build_prompt_from_poem(poem)
    # response = canonical JSON of teacher's 7 fields
    response = response_to_json_string(teacher_row)
    return {
        "poem_id": pid,
        "title": poem.get("title"),
        "prompt": prompt,
        "response": response,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher_outputs", default="data/processed/enrichment_outputs.jsonl")
    ap.add_argument("--candidates", default="data/processed/enrichment_candidates.jsonl")
    ap.add_argument("--out_dir", default="data/processed/distill")
    ap.add_argument("--val_size", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    teacher_rows = [r for r in read_jsonl(args.teacher_outputs) if not r.get("parse_error")]
    candidates = load_candidates_by_id(Path(args.candidates))

    pairs = []
    skipped = 0
    for tr in teacher_rows:
        p = make_pair(tr, candidates)
        if p is None:
            skipped += 1
            continue
        pairs.append(p)
    print(f"teacher parse_ok: {len(teacher_rows)}  paired: {len(pairs)}  skipped: {skipped}")

    rng = random.Random(args.seed)
    rng.shuffle(pairs)

    val = pairs[: args.val_size]
    train = pairs[args.val_size :]

    out_dir = Path(args.out_dir)
    n_tr = write_jsonl(out_dir / "train.jsonl", train)
    n_va = write_jsonl(out_dir / "val.jsonl", val)
    print(f"train: {n_tr} -> {out_dir/'train.jsonl'}")
    print(f"val  : {n_va} -> {out_dir/'val.jsonl'}")


if __name__ == "__main__":
    main()
