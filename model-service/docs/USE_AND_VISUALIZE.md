# 模型使用与实验可视化手册（USE_AND_VISUALIZE）

> 给"计算机白痴"看的：每个命令都能直接复制粘贴。所有命令都默认你**已经在 AutoDL 上**，并已经 `cd /root/autodl-tmp/project_root`。

---

## 〇 · 准备：先进入工作目录

每次开终端只需要敲一次：

```bash
cd /root/autodl-tmp/project_root
```

确认一下能看到这些目录：

```bash
ls
# 应看到至少：scripts  models  data  eval  docs
```

---

## 一 · 用「单个模型」问一个问题（A1_ask_model.py）

### 1.1 最常用：问蒸馏 1.5B 主推模型

```bash
python scripts/distill/A1_ask_model.py \
    --model distilled-1.5B \
    --question "请解释李白《静夜思》的意思和情感。"
```

**输出**：终端会打印一个 7 字段的 JSON（translation / annotation / emotion / background / artistic_features / appreciation / poem_id），最后还会打印生成耗时和 tok/s。

### 1.2 加上 RAG 检索增强

让模型先从 357 万条诗词知识库里捞 4 个最相关的片段做参考：

```bash
python scripts/distill/A1_ask_model.py \
    --model distilled-1.5B \
    --question "李白《静夜思》表达了什么情感？" \
    --rag
```

### 1.3 换一个模型问

```bash
# 用 7B 大教师回答（吃 14 GB 显存，速度慢但质量最高）
python scripts/distill/A1_ask_model.py --model teacher-7B \
    --question "《登鹳雀楼》运用了什么艺术手法？" --rag

# 用 0.5B 极简学生（吃 1 GB 显存，速度快）
python scripts/distill/A1_ask_model.py --model distilled-0.5B \
    --question "杜甫《春望》是什么时候写的？"

# 用未微调的 1.5B 通用基线（对照组，可以体感蒸馏的提升）
python scripts/distill/A1_ask_model.py --model base-1.5B \
    --question "请解释《静夜思》的意思。"
```

### 1.4 全部支持的 `--model` 值

| 标签 | 解释 | 显存 |
|---|---|---|
| `teacher-7B` | 大教师 (Qwen2.5-7B-Instruct，未微调) | ≈14 GB |
| `teacher-7B-ft` | 教师 LoRA 微调版（EXP1 用，验证教师无需微调） | ≈14 GB |
| `base-1.5B` | 1.5B 通用基线（对照组） | ≈3 GB |
| `distilled-1.5B` | **★ 主推产品**：1.5B 蒸馏专家 | ≈3 GB |
| `base-0.5B` | 0.5B 通用基线（对照组） | ≈1 GB |
| `distilled-0.5B` | 0.5B 蒸馏专家（极简旗帜） | ≈1 GB |

### 1.5 想调参数怎么办（常规参数对比）

| 参数 | 作用 | 默认 | 想做什么调什么 |
|---|---|---|---|
| `--temperature` | 采样温度。越大越随机，越小越保守 | `0.1` | 想要更稳定可读 → 设 `0.0` 或 `0.05`；想看多样化输出 → 设 `0.7` |
| `--top_p` | 核采样阈值 | `0.9` | 一般不用动；想更窄 → 设 `0.5` |
| `--max_new_tokens` | 最多生成多少 token | `900` | 答案被截断 → 加到 `1500` |
| `--repetition_penalty` | 重复惩罚 | `1.05` | 输出重复啰嗦 → 设 `1.15` |
| `--top_k` | RAG 召回的诗词片段数 | `4` | 想给模型更多参考 → 设 `6`（很少需要 > 8）|
| `--raw` | 同时打印未解析的原始输出 | 关 | 想看原始字符串 → 加 `--raw` |

**示例**：稳定输出 + 更多生成长度 + 更多参考

```bash
python scripts/distill/A1_ask_model.py \
    --model distilled-1.5B \
    --question "请详细赏析杜甫《春望》。" \
    --rag --top_k 6 \
    --temperature 0.0 --max_new_tokens 1500
```

---

## 二 · 让「多个模型」回答同一个问题（A2_compare_models.py）

这个脚本会**自动加载-推理-释放**每个模型，所以即使 7B 也能在单卡 32 GB 上跑全套。

### 2.1 一行命令对比 6 个模型

```bash
python scripts/distill/A2_compare_models.py \
    --question "请解释李白《静夜思》。" \
    --models all
```

跑完后，`eval/compare_<时间戳>.md` 里会有：

- **速度/资源对比表**：6 模型 gen_ms / tok/s / 峰值显存 / JSON ok 一目了然
- **各模型答复**（按字段对齐）
- **同字段并排对比**（同一字段把 6 个模型的答案排成一行，最容易看出差异）

### 2.2 只对比想看的几个

```bash
# 只看蒸馏 vs 教师 三个
python scripts/distill/A2_compare_models.py \
    --question "《登鹳雀楼》表达了什么？" \
    --models teacher-7B distilled-1.5B distilled-0.5B

# 看蒸馏 vs 同尺寸基线（最能看出蒸馏的提升）
python scripts/distill/A2_compare_models.py \
    --question "孟浩然《春晓》表现了什么样的心境？" \
    --models base-1.5B distilled-1.5B base-0.5B distilled-0.5B
```

### 2.3 加 RAG 对比

```bash
python scripts/distill/A2_compare_models.py \
    --question "杜甫《春望》运用了什么对仗手法？" \
    --models teacher-7B distilled-1.5B base-1.5B \
    --rag
```

### 2.4 指定输出文件名

```bash
python scripts/distill/A2_compare_models.py \
    --question "..." --models all \
    --out eval/my_compare.md
```

### 2.5 看完结果

```bash
# 列出所有比较结果
ls eval/compare_*.md
# 用 less 翻看（按 q 退出）
less eval/compare_20260517_2030.md
```

---

## 三 · 一键生成实验图表（V1_make_plots.py）

把 `eval/*.json` 里所有数字画成 PNG 图，方便贴论文。

### 3.1 跑一次就够

```bash
python scripts/distill/V1_make_plots.py
```

会在 `eval/plots/` 下生成 **8 张图**：

| 文件 | 内容 | 论文里放哪里 |
|---|---|---|
| `plot1_bertscore_main.png` | 5 模型 BERTScore F1 主表柱状图 (val + OOD) | 主实验定量结果 |
| `plot2_per_field_heatmap.png` | 6 字段 × 5 模型 F1 热力图（OOD）| 逐字段细化分析 |
| `plot3_latency_throughput.png` | 首-token 延迟 + tok/s 柱状对比 | 部署成本分析 |
| `plot4_vram.png` | 峰值显存柱状图 | 部署成本分析 |
| `plot5_judge_radar.png` | LLM-judge 6 维雷达图（蒸馏 1.5B / 0.5B vs 教师 0.5 持平线）| 主观质量评估 |
| `plot6_rag_recall.png` | RAG Recall@K 折线（4 类问题）| 检索质量分析 |
| `plot7_exp1_teacher_ft.png` | EXP1 教师微调前后逐字段对比 + Δ | 消融实验 1 |
| `plot8_exp3_rag_ablation.png` | EXP3 有无 RAG 三联图 (F1 / JSON / gen_ms) | 消融实验 3 |

> **EXP2 不用单独画图**：plot1 + plot2 + plot5 已经把 EXP2 的所有结论都覆盖了。

### 3.2 想自定义输出路径

```bash
python scripts/distill/V1_make_plots.py \
    --eval_dir eval \
    --plots_dir /tmp/my_plots
```

### 3.3 中文字体问题

AutoDL Ubuntu 默认没有中文字体。如果图里中文显示成方块，**安装一次文泉驿字体**：

```bash
apt-get update && apt-get install -y fonts-wqy-zenhei
# 然后重跑：
python scripts/distill/V1_make_plots.py
```

脚本会自动检测并使用 Noto/WenQuanYi/SimHei 等任一可用 CJK 字体。

### 3.4 把图下载到本地

在你**本地电脑**（不是 AutoDL）打开 PowerShell：

```powershell
scp -P 38890 -r root@connect.example.seetacloud.com:/root/autodl-tmp/project_root/eval/plots .
```

会把 `plots/` 整个目录下载到当前文件夹。

---

## 四 · 常见使用场景的「黄金组合」

### 4.1 想给老师演示：5 分钟看完核心成果

```bash
cd /root/autodl-tmp/project_root

# 1. 看主表
cat eval/final_matrix.md

# 2. 看每个消融
cat eval/exp1_teacher_finetune_quant.md
cat eval/exp2_student_baselines_quant.md
cat eval/exp3_rag_ablation_summary.json

# 3. 生成图
python scripts/distill/V1_make_plots.py
ls eval/plots/
```

### 4.2 论文写作时：现挑一题试一遍

```bash
# 单模型快速试一题
python scripts/distill/A1_ask_model.py \
    --model distilled-1.5B --question "你写的诗在论文里的例题" --rag

# 一题 6 个模型并排（直接出 markdown 表格可贴论文）
python scripts/distill/A2_compare_models.py \
    --question "你写的诗在论文里的例题" --models all --rag
```

### 4.3 验证蒸馏是否真的有效（对照实验）

```bash
# 同一题，同尺寸 base vs distilled 二选一对比
python scripts/distill/A2_compare_models.py \
    --question "请解释杜甫《登高》。" \
    --models base-1.5B distilled-1.5B \
    --rag
```

打开生成的 markdown，去**同字段并排对比**那节，肉眼能看出 distilled 的输出更结构化、更贴近教师风格。

### 4.4 验证 RAG 真的有用

```bash
# 用 -rag 跑一遍
python scripts/distill/A1_ask_model.py --model distilled-1.5B \
    --question "孟浩然《宿建德江》表达了什么情感？" --rag

# 同一题不开 RAG 再跑一遍
python scripts/distill/A1_ask_model.py --model distilled-1.5B \
    --question "孟浩然《宿建德江》表达了什么情感？"
```

肉眼比较两次输出的 `background` 和 `annotation` 字段，开 RAG 后会多很多具体细节。

---

## 五 · 常见报错与排查

| 报错 / 现象 | 原因 | 解决 |
|---|---|---|
| `CUDA out of memory` 加载 7B 时 | 别的进程占着显存 | `nvidia-smi`，找到 PID，`kill <pid>` |
| `OSError: ... not a directory` | 模型路径打错 | 检查 `ls /root/autodl-tmp/project_root/models/` 名字 |
| 图里中文显示方块 | 没有中文字体 | `apt-get install -y fonts-wqy-zenhei` 重跑 |
| 加载非常慢 | 第一次从磁盘 IO，正常 | 后续会快 |
| `JSON 解析失败` | 偶发，base 模型尤其常见 | 把 `--temperature` 降到 `0.0` 重跑 |
| `faiss.read_index` 报错 | 索引被改动 / 未生成 | 看 `docs/USAGE_GUIDE.md` § 重建索引 |
| FAISS 检索很慢（第一次）| 357 万向量加载到内存 | 第一次约 30-60s，之后会快 |

---

## 六 · 完整命令清单（一页备忘）

```bash
cd /root/autodl-tmp/project_root

# A1: 单模型单题
python scripts/distill/A1_ask_model.py --model distilled-1.5B --question "..."
python scripts/distill/A1_ask_model.py --model distilled-1.5B --question "..." --rag
python scripts/distill/A1_ask_model.py --model teacher-7B --question "..." --rag --top_k 5

# A2: 多模型对比
python scripts/distill/A2_compare_models.py --question "..." --models all
python scripts/distill/A2_compare_models.py --question "..." --models all --rag
python scripts/distill/A2_compare_models.py --question "..." \
    --models teacher-7B distilled-1.5B distilled-0.5B

# V1: 所有图表一次出
python scripts/distill/V1_make_plots.py

# 查看产物
ls eval/plots/
ls eval/compare_*.md

# 本地下载图表（在本地终端运行）
scp -P 38890 -r root@connect.example.seetacloud.com:/root/autodl-tmp/project_root/eval/plots .
```

---

## 七 · 还想再看更细的？

- 极通俗解释：`docs/PLAIN_EXPLANATION.md`
- 完整使用教程：`docs/USAGE_GUIDE.md`
- 技术原理：`docs/TECHNICAL_DESIGN.md`
- 实验报告：`docs/EXPERIMENT_REPORT.md`
