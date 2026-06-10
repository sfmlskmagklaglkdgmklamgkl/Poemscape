# 使用教程 · AutoDL 端逐步操作手册

**目标读者**：拿到本项目交付（脚本 + 模型 + 数据），需要在 AutoDL 实例上**验收 / 复现**每一项实验的人。

**前置假设**：你已经在 AutoDL 上启动了带 RTX 5090 D（32 GiB）的 Ubuntu 22.04 实例，且 `/root/autodl-tmp/project_root/` 下含完整产物（scripts/、data/、models/、eval/）。

---

## 0. 登录 AutoDL 实例

在你本地机器上：

```bash
ssh -p 38890 root@connect.example.seetacloud.com
# 密码：<AUTODL_SSH_PASSWORD>
```

登录后，所有操作都在 `/root/autodl-tmp/project_root/` 进行：

```bash
cd /root/autodl-tmp/project_root
ls
# 应看到：data/  eval/  models/  scripts/  README.md
```

**统一的 Python 解释器**：

```bash
which python
# 应输出 /root/miniconda3/bin/python（base env，conda envs 下没有任何环境）
```

如果系统 `python` 不在 PATH 中，所有命令请显式用 `/root/miniconda3/bin/python`。下文为简化都写 `python`，请按需替换。

---

## 1. 环境检查（30 秒）

确认 ML 栈完整：

```bash
python -c "
import sys, torch, transformers, peft, trl, datasets, bert_score
print(f'python: {sys.version.split()[0]}')
print(f'torch:        {torch.__version__}  cuda={torch.cuda.is_available()}')
print(f'transformers: {transformers.__version__}')
print(f'peft:         {peft.__version__}')
print(f'trl:          {trl.__version__}')
print(f'bert_score:   {bert_score.__version__}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
"
```

**预期输出**（关键行）：

```
python: 3.12.3
torch:        2.8.0+cu128  cuda=True
transformers: 5.8.0
peft:         0.19.1
trl:          1.4.0
bert_score:   0.3.12
GPU: NVIDIA GeForce RTX 5090 D
```

如果某个模块 MISSING：

```bash
pip install -q trl peft bert-score sentencepiece accelerate
```

---

## 2. 目录结构总览

```
/root/autodl-tmp/project_root/
├── README.md                                      # 原始数据流水线说明
├── data/
│   ├── raw/                                       # 原始唐宋诗 JSON（已繁→简转换）
│   ├── processed/                                 # 清洗 + 增强中间产物
│   │   ├── poems_clean.jsonl                      # 311k 首干净诗
│   │   ├── authors_clean.jsonl                    # 12k 作者
│   │   ├── enrichment_candidates.jsonl            # 1000 待教师增强候选
│   │   ├── enrichment_prompts.jsonl               # 1000 教师 prompt
│   │   ├── enrichment_outputs.jsonl               # 1000 教师 7 字段输出
│   │   ├── poems_enriched.jsonl                   # 含 7 字段的 poems
│   │   ├── rag_base_chunks.jsonl                  # RAG 基础 chunks
│   │   ├── rag_chunks.jsonl                       # 最终 RAG chunks (1.79 GB)
│   │   ├── rag_eval_questions.jsonl               # 200 RAG eval 问题
│   │   ├── statistics.json                        # 语料统计
│   │   └── distill/                               # ★ 本课题蒸馏专用数据
│   │       ├── train.jsonl                        # 898 训练样本
│   │       ├── val.jsonl                          # 100 验证（in-distribution）
│   │       └── ood_test.jsonl                     # 50 OOD 测试（30 唐 + 20 宋）
│   └── index/                                     # FAISS 索引
│       ├── faiss.index                            # 7.3 GB
│       ├── chunks_meta.jsonl                      # 1.79 GB
│       └── index_config.json
├── models/
│   ├── Qwen2.5-7B-Instruct/                       # 教师模型 base（14 GB）
│   ├── Qwen2.5-1.5B-Instruct/                     # 学生 1.5B base（3 GB）
│   ├── Qwen2.5-0.5B-Instruct/                     # 学生 0.5B base（1 GB）
│   ├── student-1.5B-poetry-lora/                  # ★ 蒸馏后 1.5B LoRA adapter
│   ├── student-0.5B-poetry-lora/                  # ★ 蒸馏后 0.5B LoRA adapter
│   ├── teacher-7B-finetuned-lora/                 # ★ EXP1 教师微调 LoRA adapter
│   ├── bge-small-zh-v1.5/                         # ★ RAG embedding 模型
│   └── bert-base-chinese/                         # ★ BERTScore 评分器
├── scripts/
│   ├── 00_inspect_dataset.py                      # 数据检视
│   ├── 00b_convert_raw_traditional_to_simplified.py
│   ├── 00c_check_simplified_conversion.py
│   ├── 01_prepare_base_corpus.py                  # 清洗 + 切分
│   ├── 02_make_enrichment_prompts.py              # 生成教师 prompt
│   ├── 02b_run_local_teacher.py                   # 本地教师推理
│   ├── 03_merge_enrichment_outputs.py             # 合并增强结果
│   ├── 04_build_rag_chunks.py                     # 生成 RAG chunks
│   ├── 05_build_faiss_index.py                    # 建 FAISS 索引
│   ├── 06_query_rag_index.py                      # 检索测试
│   └── distill/                                   # ★ 本课题蒸馏专用脚本
│       ├── common.py                              # 共享工具（schema/IO/prompt）
│       ├── 10_split_dataset.py                    # train/val 切分
│       ├── 11_make_ood_test.py                    # 采样 OOD + 教师标注
│       ├── 12_train_student.py                    # SFT + LoRA 训练入口
│       ├── 13_eval_student.py                     # BERTScore + JSON 评估
│       ├── 14_aggregate_eval.py                   # 头版表聚合
│       ├── 15_bench_latency.py                    # 速度+显存基准
│       ├── 16_llm_judge.py                        # 成对 A/B 盲评
│       ├── 90_rag_sanity.py                       # RAG 200 题 Recall@K
│       ├── 91_e2e_demo.py                         # 端到端 RAG+学生 demo
│       ├── 92_rag_ablation.py                     # 有无 RAG 消融
│       ├── 93_exp2_reports.py                     # EXP2 报告生成
│       └── 94_exp1_reports.py                     # EXP1 报告生成
├── eval/                                          # ★ 所有产出报告（25 份）
│   ├── final_matrix.md + .csv                     # 头版 5 模型对比表
│   ├── latency.json                               # 5 模型速度+显存
│   ├── rag_sanity_summary.json                    # 200 题 Recall@K
│   ├── demo_runs.md                               # 10 demo 问答带检索片段
│   ├── exp1_teacher_finetune_quant.md / qual.md   # 教师微调前后
│   ├── exp2_student_baselines_quant.md / qual.md  # 学生 vs 通用基线
│   ├── exp3_rag_ablation_summary.json / qual.md   # 有无 RAG
│   ├── judge_distilled-{1.5B,0.5B}.json           # LLM-judge 结果
│   └── <model>_<set>_summary.json / .jsonl        # 每模型每集逐条预测+聚合
└── docs/                                          # ★ 本套验收文档
    ├── USAGE_GUIDE.md                             # 本文件
    ├── TECHNICAL_DESIGN.md                        # 技术原理 + 设计流程
    └── EXPERIMENT_REPORT.md                       # 整合实验报告
```

---

## 3. 快速验收：跑 4 个核心命令看主结果（5 分钟）

如果你只想**最快确认所有实验都跑过且数据完好**，跑这 4 条：

```bash
# (1) 查看头版 5 模型对比表
cat eval/final_matrix.md

# (2) 查看 EXP1 教师微调前后
cat eval/exp1_teacher_finetune_quant.md

# (3) 查看 EXP2 学生 vs 基线
cat eval/exp2_student_baselines_quant.md

# (4) 查看 EXP3 有无 RAG
cat eval/exp3_rag_ablation_summary.json
```

如果都能看到合理的表格 / JSON，**实验数据完整可信**。

如要查看每个实验的并排定性输出（哪首诗哪个模型怎么答），看：

```bash
cat eval/exp1_teacher_finetune_qual.md     # 教师微调前后并排
cat eval/exp2_student_baselines_qual.md    # 4 个学生 / 教师模型并排
cat eval/exp3_rag_ablation_qual.md         # 有无 RAG 并排
cat eval/demo_runs.md                       # 10 个用户问题端到端 demo
```

---

## 4. 从头复现整个数据流水线（可跳过 —— 已经跑过一次）

> **跳过条件**：`data/index/faiss.index`、`data/processed/poems_enriched.jsonl` 都存在且非空。
>
> **重跑场景**：你想从原始 JSON 重新清洗 / 建索引 / 重新生成训练集。
>
> ⚠️ 完整复现会覆盖现有产物。建议先 `cp -r data/processed data/processed.backup`。

按编号顺序执行：

```bash
cd /root/autodl-tmp/project_root

# 0. 数据检视
python scripts/00_inspect_dataset.py

# 0b/0c. （可选）繁→简转换检查
python scripts/00b_convert_raw_traditional_to_simplified.py
python scripts/00c_check_simplified_conversion.py

# 1. 清洗 + 切分 + 生成 RAG 基础 chunks + 200 道 eval 问题
python scripts/01_prepare_base_corpus.py

# 2. 生成教师 prompts（默认 limit=1000）
python scripts/02_make_enrichment_prompts.py --limit 1000

# 2b. 本地教师推理（耗时 30 min ~ 数小时，取决于条数）
python scripts/02b_run_local_teacher.py

# 3. 合并教师增强字段
python scripts/03_merge_enrichment_outputs.py

# 4. 生成最终 RAG chunks
python scripts/04_build_rag_chunks.py

# 5. 建 FAISS 索引
python scripts/05_build_faiss_index.py

# 6. 检索测试
python scripts/06_query_rag_index.py --query "李白的诗表达了什么情感？" --top_k 5
```

每步都会打印产物路径。常见耗时：步骤 1（~3 min）/ 2b（30 min ~ 数小时）/ 5（~10 min 含 3.5M chunks 编码）。

---

## 5. 蒸馏数据准备 —— 切训练集 / 造 OOD

> **跳过条件**：`data/processed/distill/{train,val,ood_test}.jsonl` 都存在。

### 5.1 切 train/val (~10 秒)

```bash
python scripts/distill/10_split_dataset.py
# 默认参数等价于：--val_size 100 --seed 42
```

**输出**：
- `data/processed/distill/train.jsonl`（898 条）
- `data/processed/distill/val.jsonl`（100 条）

**预期 stdout**：
```
teacher parse_ok: 998  paired: 998  skipped: 0
train: 898 -> data/processed/distill/train.jsonl
val  : 100 -> data/processed/distill/val.jsonl
```

### 5.2 造 OOD 测试集（教师对 50 首未见诗标注，~1-25 min）

```bash
# Smoke 测：只跑 3 首验证脚本逻辑（~2 min）
python scripts/distill/11_make_ood_test.py --smoke --out data/processed/distill/ood_smoke.jsonl

# 全量：30 唐 + 20 宋 = 50 首（5090 上 1-25 min）
python scripts/distill/11_make_ood_test.py
```

**关键参数**：
- `--n_tang 30 --n_song 20` 控制朝代数量
- `--seed 2026` 控制采样可复现
- `--max_new_tokens 1200` 控制教师输出长度上限

**输出**：`data/processed/distill/ood_test.jsonl`（50 条 parse_ok 标注）

---

## 6. 训练学生 / 微调教师

### 6.1 训练 1.5B 学生（5090 上约 5-6 分钟）

```bash
# Smoke：10 步看是否能跑通（~2 min）
python scripts/distill/12_train_student.py --student 1.5B --smoke --out /tmp/smoke_1.5B

# 全量：3 epoch（~5-6 min）
python scripts/distill/12_train_student.py --student 1.5B
```

**关键参数（默认值，全部可覆盖）**：
- `--lr 2e-4 --epochs 3 --batch 4 --accum 4 --max_len 2048`
- `--lora_r 16 --lora_alpha 32 --lora_dropout 0.05`
- `--seed 42`
- `--out 路径`：覆盖默认输出目录（默认 `models/student-1.5B-poetry-lora`）

**输出**：`models/student-1.5B-poetry-lora/`，含 `adapter_model.safetensors` + tokenizer。

### 6.2 训练 0.5B 学生（约 2-3 分钟）

```bash
python scripts/distill/12_train_student.py --student 0.5B
```

输出 `models/student-0.5B-poetry-lora/`。

### 6.3 微调 7B 教师（EXP1 用，约 15-16 分钟）

```bash
python scripts/distill/12_train_student.py --student 7B --lr 1e-4 --batch 2 --accum 8
```

注意：7B 用更小学习率 `lr=1e-4`（防过拟），batch=2/accum=8（防 OOM）。

输出 `models/teacher-7B-finetuned-lora/`。

### 6.4 长时训练用 nohup 避免 SSH 掉线

如果你 SSH 不稳定，所有训练用 nohup：

```bash
nohup python scripts/distill/12_train_student.py --student 1.5B > /tmp/train_1.5B.log 2>&1 &
tail -f /tmp/train_1.5B.log
# Ctrl+C 退出 tail，训练继续在后台跑
```

---

## 7. 评估单个模型

`13_eval_student.py` 是单模型单测试集评估器。每次调用产出 3 个文件：
- `eval/<tag>_<set>.jsonl` — 逐条预测
- `eval/<tag>_<set>_summary.json` — 聚合指标

### 7.1 评估教师（不带 adapter）

```bash
python scripts/distill/13_eval_student.py \
    --base models/Qwen2.5-7B-Instruct \
    --test_set data/processed/distill/val.jsonl \
    --out_preds eval/teacher-7B_val.jsonl \
    --out_summary eval/teacher-7B_val_summary.json \
    --tag teacher-7B
```

### 7.2 评估蒸馏学生（带 adapter）

```bash
python scripts/distill/13_eval_student.py \
    --base models/Qwen2.5-1.5B-Instruct \
    --adapter models/student-1.5B-poetry-lora \
    --test_set data/processed/distill/ood_test.jsonl \
    --out_preds eval/distilled-1.5B_ood_test.jsonl \
    --out_summary eval/distilled-1.5B_ood_test_summary.json \
    --tag distilled-1.5B
```

### 7.3 批量评估全部 5 模型 × 2 集（写法）

可参考 `/tmp/run_all_eval.sh`（如已存在），或手动写循环：

```bash
PY=/root/miniconda3/bin/python

run() {
  local TAG=$1; local BASE=$2; local ADAPTER=$3; local SET=$4
  local ADAPTER_ARG=""
  [ -n "$ADAPTER" ] && ADAPTER_ARG="--adapter $ADAPTER"
  $PY scripts/distill/13_eval_student.py \
    --base $BASE $ADAPTER_ARG \
    --test_set data/processed/distill/${SET}.jsonl \
    --out_preds eval/${TAG}_${SET}.jsonl \
    --out_summary eval/${TAG}_${SET}_summary.json \
    --tag $TAG
}

for SET in val ood_test; do
  run teacher-7B           models/Qwen2.5-7B-Instruct    ""                                       $SET
  run base-1.5B            models/Qwen2.5-1.5B-Instruct  ""                                       $SET
  run distilled-1.5B       models/Qwen2.5-1.5B-Instruct  models/student-1.5B-poetry-lora          $SET
  run base-0.5B            models/Qwen2.5-0.5B-Instruct  ""                                       $SET
  run distilled-0.5B       models/Qwen2.5-0.5B-Instruct  models/student-0.5B-poetry-lora          $SET
  # EXP1 教师微调后：
  run teacher-7B-finetuned models/Qwen2.5-7B-Instruct    models/teacher-7B-finetuned-lora         $SET
done
```

全量约 50-60 分钟。

---

## 8. 速度 + 显存基准 (~10-30 分钟)

```bash
python scripts/distill/15_bench_latency.py
# 默认：--n_items 10 --n_reps 3
```

**输出**：`eval/latency.json`（5 模型 × {first_token_ms / total_ms / tok/s / peak_vram_gb}）

**预期产物（5 模型示例）**：

```json
[
  {"tag": "teacher-7B",      "first_token_ms_mean": 62,  "tok_per_sec_mean": 74, "peak_vram_gb_max": 14.4},
  {"tag": "distilled-1.5B",  "first_token_ms_mean": 25,  "tok_per_sec_mean": 55, "peak_vram_gb_max": 3.0},
  {"tag": "distilled-0.5B",  "first_token_ms_mean": 19,  "tok_per_sec_mean": 69, "peak_vram_gb_max": 1.0},
  ...
]
```

---

## 9. LLM-as-judge 成对盲评 (~5 分钟 × 2)

需要先有 `eval/teacher-7B_ood_test.jsonl` 与 `eval/distilled-<size>_ood_test.jsonl`。

```bash
# 1.5B 学生 vs 教师
python scripts/distill/16_llm_judge.py \
    --teacher_preds eval/teacher-7B_ood_test.jsonl \
    --student_preds eval/distilled-1.5B_ood_test.jsonl \
    --student_tag distilled-1.5B \
    --out eval/judge_distilled-1.5B.json

# 0.5B 学生 vs 教师
python scripts/distill/16_llm_judge.py \
    --teacher_preds eval/teacher-7B_ood_test.jsonl \
    --student_preds eval/distilled-0.5B_ood_test.jsonl \
    --student_tag distilled-0.5B \
    --out eval/judge_distilled-0.5B.json
```

**关键参数**：
- `--n 30`：评测题数（默认 30）
- 每对题位置交换一次（学生当 A、当 B 各一次）以抗位置偏置

**输出**：
- `eval/judge_<student_tag>.json` — 6 维聚合统计
- `eval/judge_<student_tag>.pairs.jsonl` — 60 次裁判判定的逐条记录

---

## 10. 头版表聚合 (~1 秒)

```bash
python scripts/distill/14_aggregate_eval.py
```

读取 `eval/*_summary.json` + `eval/latency.json` + `eval/judge_*.json`，输出：
- `eval/final_matrix.md`（5 行 × 10 列的 markdown 表）
- `eval/final_matrix.csv`

可直接 `cat` 查看。

---

## 11. EXP1 消融 · 教师微调前后

**前置**：已有 `eval/teacher-7B_{val,ood_test}_summary.json` 与 `eval/teacher-7B-finetuned_{val,ood_test}_summary.json`。

```bash
python scripts/distill/94_exp1_reports.py
```

**输出**：
- `eval/exp1_teacher_finetune_quant.md`（含微调前后对比表 + 逐字段 BERTScore）
- `eval/exp1_teacher_finetune_qual.md`（6 首并排展示）

参数：`--n_qual 6` 控制定性展示几首诗。

---

## 12. EXP2 消融 · 学生 vs 更小/更大通用基线

**前置**：所有 5 模型的 `eval/<tag>_{val,ood_test}_summary.json` 都存在。

```bash
python scripts/distill/93_exp2_reports.py
```

**输出**：
- `eval/exp2_student_baselines_quant.md`（4 行对比表 + 逐字段 + LLM-judge）
- `eval/exp2_student_baselines_qual.md`（6 首 × 4 模型并排）

---

## 13. EXP3 消融 · 有无 RAG (~10-15 分钟)

```bash
python scripts/distill/92_rag_ablation.py --n 20 --top_k 4
```

**关键参数**：
- `--n 20` OOD 中取前 20 首做对比
- `--top_k 4` 每首检索 4 个相关 chunks
- `--base / --adapter` 使用哪个学生（默认 distilled-1.5B）

**输出**：
- `eval/exp3_rag_ablation_summary.json`（量化对比）
- `eval/exp3_rag_ablation_qual.md`（前 5 例并排：无 RAG / 有 RAG / 教师参考）

---

## 14. RAG 检索质量 sanity (~30-60 秒)

```bash
python scripts/distill/90_rag_sanity.py
```

对 200 道 rag_eval_questions 检索 top-50，计算 Recall@K（K = 1/3/5/10/20）。

**输出**：`eval/rag_sanity_summary.json`，stdout 打印按 task_type 分桶的命中率表。

---

## 15. 端到端 demo (~3-5 分钟)

```bash
python scripts/distill/91_e2e_demo.py
```

**默认行为**：10 个示例用户问题 → BGE 编码 → FAISS top-4 检索 → distilled-1.5B 生成 → 7 字段 JSON 输出。

**输出**：`eval/demo_runs.md`（每题：用户问题 + top-3 检索片段 + 学生模型 JSON 输出）

可改 `DEMO_QUESTIONS` 列表（脚本顶部）测自己的问题。

---

## 16. 单次手动查询（交互式 demo 雏形）

最朴素的单次查询示例（Python 脚本）：

```python
# /root/autodl-tmp/project_root/scripts/distill/manual_query.py
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from distill.common import build_prompt_from_poem, extract_json
import torch, faiss, json
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Load everything once
encoder = SentenceTransformer("models/bge-small-zh-v1.5")
index = faiss.read_index("data/index/faiss.index")
chunks = [json.loads(l) for l in open("data/index/chunks_meta.jsonl", encoding="utf-8") if l.strip()]
tok = AutoTokenizer.from_pretrained("models/student-1.5B-poetry-lora", trust_remote_code=True)
base = AutoModelForCausalLM.from_pretrained("models/Qwen2.5-1.5B-Instruct", dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, "models/student-1.5B-poetry-lora").eval()

# 自由提问
poem = {"poem_id": "demo", "title": "静夜思", "author": "李白", "dynasty": "唐",
        "content": "床前明月光，疑是地上霜。举头望明月，低头思故乡。",
        "is_tang300": True, "tags": ["唐诗三百首"], "source_file_type": "tang300"}
prompt = build_prompt_from_poem(poem)

messages = [{"role": "system", "content": "你是严谨的古典诗词教学专家。必须只输出合法 JSON。"},
            {"role": "user", "content": prompt}]
text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tok([text], return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=800, temperature=0.1, top_p=0.9, do_sample=True)
raw = tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
print(json.dumps(extract_json(raw), ensure_ascii=False, indent=2))
```

把上面存到 `scripts/distill/manual_query.py`，然后：

```bash
python scripts/distill/manual_query.py
```

可灵活改 `poem` dict 测任意诗。

---

## 17. 常见问题排错

| 现象 | 原因 | 解决 |
|---|---|---|
| `Network is unreachable` huggingface.co | AutoDL 不通 HF | 已下好的本地模型在 `models/`。如缺新模型，用 `from modelscope import snapshot_download` |
| `OverflowError: int too big` 在 bert-score | transformers 5.x 与 bert-score 兼容 bug | 13_eval_student.py 已 monkey-patch，无需手动处理 |
| `dtype` warning / deprecation | transformers 5.8 弃用 `torch_dtype` | 所有脚本已用新 `dtype=`，忽略 warning 即可 |
| `max_seq_length` SFTConfig 报错 | TRL 1.4 改了 kwarg 名 | 12_train_student.py 已用 `max_length=` |
| 训练 OOM | 7B 训练 batch=4 占用过高 | 用 `--batch 2 --accum 8` |
| nohup 后 SSH 卡住 | 没接 stdin 重定向 | 启动加 `< /dev/null`：`nohup ... > log 2>&1 < /dev/null &` |

---

## 18. 把全部产物打包带走（下载到本地）

```bash
# 在 AutoDL 上：
cd /root/autodl-tmp/project_root
tar czf /tmp/delivery.tar.gz scripts/ eval/ docs/ data/processed/distill/ models/student-{1.5B,0.5B}-poetry-lora models/teacher-7B-finetuned-lora
# delivery.tar.gz ~30-50 MB（不含 base 模型）
```

然后在你本地：

```bash
scp -P 38890 root@connect.example.seetacloud.com:/tmp/delivery.tar.gz .
```

---

## 19. 如有问题

- **设计文档**：`docs/TECHNICAL_DESIGN.md`（技术原理 + 设计流程）
- **实验报告**：`docs/EXPERIMENT_REPORT.md`（整合实验数据 + 论文可用结论）
- **本课题的"做了什么 / 没做什么"全景**：仓库根目录 `MORNING_HANDOFF.md`
