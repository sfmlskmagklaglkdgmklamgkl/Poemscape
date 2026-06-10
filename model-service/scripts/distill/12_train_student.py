# -*- coding: utf-8 -*-
"""SFT + LoRA distillation of a Qwen2.5 student.

Usage:
    python 12_train_student.py --student 1.5B [--smoke]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

sys.path.insert(0, str(Path(__file__).parent.parent))
from distill.common import read_jsonl


STUDENT_PATHS = {
    "1.5B": "/root/autodl-tmp/project_root/models/Qwen2.5-1.5B-Instruct",
    "0.5B": "/root/autodl-tmp/project_root/models/Qwen2.5-0.5B-Instruct",
    "7B":   "/root/autodl-tmp/project_root/models/Qwen2.5-7B-Instruct",
}

OUT_DIRS = {
    "1.5B": "/root/autodl-tmp/project_root/models/student-1.5B-poetry-lora",
    "0.5B": "/root/autodl-tmp/project_root/models/student-0.5B-poetry-lora",
    "7B":   "/root/autodl-tmp/project_root/models/teacher-7B-finetuned-lora",
}


def to_messages(row: dict) -> dict:
    return {
        "messages": [
            {"role": "system",
             "content": "你是严谨的古典诗词教学专家。必须只输出合法 JSON 对象，不要输出 Markdown，不要输出额外解释。"},
            {"role": "user", "content": row["prompt"]},
            {"role": "assistant", "content": row["response"]},
        ]
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", choices=list(STUDENT_PATHS.keys()), required=True)
    ap.add_argument("--train", default="/root/autodl-tmp/project_root/data/processed/distill/train.jsonl")
    ap.add_argument("--val", default="/root/autodl-tmp/project_root/data/processed/distill/val.jsonl")
    ap.add_argument("--out", default=None, help="override output dir")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true", help="50 samples, max_steps=10")
    args = ap.parse_args()

    base_path = STUDENT_PATHS[args.student]
    out_dir = args.out or OUT_DIRS[args.student]

    train_rows = [to_messages(r) for r in read_jsonl(args.train)]
    val_rows = [to_messages(r) for r in read_jsonl(args.val)]
    if args.smoke:
        train_rows = train_rows[:50]
        val_rows = val_rows[:10]
    print(f"train: {len(train_rows)}  val: {len(val_rows)}", flush=True)

    train_ds = Dataset.from_list(train_rows)
    val_ds = Dataset.from_list(val_rows)

    print(f"loading base: {base_path}", flush=True)
    tok = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base_path, dtype=torch.bfloat16, device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # TRL 1.4: SFTConfig accepts `max_length` (not `max_seq_length`),
    # `completion_only_loss` is supported, `eval_strategy` is supported.
    sft_cfg = SFTConfig(
        output_dir=out_dir,
        num_train_epochs=args.epochs if not args.smoke else 1,
        max_steps=10 if args.smoke else -1,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        bf16=True,
        optim="adamw_torch",
        logging_steps=10 if not args.smoke else 1,
        eval_strategy="steps",
        eval_steps=50 if not args.smoke else 5,
        save_strategy="steps",
        save_steps=50 if not args.smoke else 5,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=args.seed,
        max_length=args.max_len,
        packing=False,
        # Only compute loss on the assistant response part:
        completion_only_loss=True,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tok,
    )
    trainer.train()
    trainer.save_model(out_dir)
    tok.save_pretrained(out_dir)
    print(f"saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
