# 每模型评估指标手册（METRICS_GUIDE）

> 本文档把毕设中**每个模型**在**每个实验维度**上的**具体指标数值**列出来，并且解释每个指标**是什么、怎么算、为什么用、看哪个高 / 哪个低才算好**。
>
> 数据来源：`eval/*.json` 与 `eval/*.md`。

---

## 〇 · 6 个模型一句话简介

| Tag | 名字 | 角色 | 训练方式 |
|---|---|---|---|
| `teacher-7B` | Qwen2.5-7B-Instruct | **大教师**，生成 gold 标签 | 不微调（直接用） |
| `teacher-7B-ft` | 教师 LoRA 微调版 | EXP1 对照 | LoRA r=16，lr=1e-4 |
| `base-1.5B` | Qwen2.5-1.5B-Instruct | **同尺寸通用基线** | 不微调 |
| `distilled-1.5B` | 1.5B 蒸馏专家 ★ | **主推产品** | LoRA r=16，lr=2e-4，3 epoch |
| `base-0.5B` | Qwen2.5-0.5B-Instruct | **更小通用基线** | 不微调 |
| `distilled-0.5B` | 0.5B 蒸馏专家 | 极简旗帜 | LoRA r=16，lr=2e-4，3 epoch |

---

## 一 · 用到的所有指标（先看一眼总表）

| 指标 | 单位 | 看高/低 | 用来回答什么问题 |
|---|---|---|---|
| **BERTScore F1 (val)** | 0–1 | 越高越好 | 在**分布内**（训练同源 100 题）上的语义质量 |
| **BERTScore F1 (OOD)** | 0–1 | 越高越好 | 在**完全没见过**的 50 首诗上的语义质量（**最硬的考核**）|
| **逐字段 BERTScore F1** | 0–1 | 越高越好 | 6 个字段里哪个强 / 哪个弱 |
| **JSON validity** | 0–1 | 越高越好 | 模型输出能不能被程序解析（结构化能力）|
| **Field coverage** | 0–1 | 越高越好 | 7 个字段是否都非空填上 |
| **LLM-judge norm score** | 0–1 | 越接近 0.5 越接近教师 | 主观可读性 / 风格是否与教师持平 |
| **First-token latency** | ms | 越低越好 | 用户敲下问题到看到第一个字的等待时间 |
| **Throughput** | tok/s | 越高越好 | 整体生成速度 |
| **Peak VRAM** | GB | 越低越好 | 部署一个实例需要的最少显存 |
| **(RAG) Recall@K** | 0–1 | 越高越好 | 检索系统能不能找回正确诗词（K=1/3/5/10/20）|
| **(RAG) Latency** | ms | 越低越好 | 检索一次的耗时 |

---

## 二 · 指标的"是什么 / 怎么算 / 为什么用"

### 2.1 BERTScore F1（语义相似度）

- **是什么**：把生成文本和参考文本各自送进一个 BERT（本项目用 `bert-base-chinese`，取第 8 层），拿到 token 级别的语义向量，做最佳配对求余弦相似度，再聚合成 Precision / Recall / F1。
- **算法核心**：不像 BLEU 只看字面 n-gram 重叠，BERTScore 看的是**语义匹配** —— 同义改写也能拿高分。
- **F1 vs P / R**：F1 是 P 和 R 的调和平均，最稳健。本项目主报 F1。
- **范围**：0–1，**中文场景下 0.8+ 算很好，0.7+ 算可用，0.5 以下基本就是不像**。
- **本项目用法**：用**教师 7B 的输出**作为 gold 参考，用每个被测模型的输出作为预测，逐字段 + macro 取平均。

### 2.2 JSON validity（结构化成功率）

- **是什么**：模型一次回答会输出一个含 7 字段的 JSON。该指标 = 能被 `json.loads()` 成功解析的样本占比。
- **为什么重要**：诗词理解助手要嵌入到产品里，下游解析依赖结构化输出。**模型再聪明，JSON 解析不出来下游就拿不到信息**。
- **范围**：0–1，**追求 1.0**。

### 2.3 Field coverage（字段覆盖率）

- **是什么**：JSON 解析成功的样本中，每个字段非空且不是占位符的占比。
- **为什么**：模型可能输出合法 JSON 但某字段填空，导致 BERTScore 拿不到有效内容。

### 2.4 LLM-judge 成对盲评（主观可读性）

- **是什么**：让 GPT-4 级别的裁判（本项目用一个大模型 judge）匿名比较"学生答 vs 教师答"，分 6 个维度（翻译准确 / 情感命中 / 注释贴切 / 背景克制 / 手法到位 / 整体可读）各给 A 赢 / 平 / B 赢 三选一。**对位置交换两轮取平均**消除偏置。
- **norm score 计算**：`norm = (win + 0.5 * tie) / total`。
- **怎么读 norm**：
  - **norm = 0.5**：学生和教师持平
  - **norm > 0.5**：学生在该维度被裁判判赢更多次（罕见，超出教师）
  - **norm < 0.5**：学生在该维度仍弱于教师
- **本项目用 30 对样本**，每对换位评 2 次共 60 次 → per_dim 计 60 票。

### 2.5 First-token latency（首-token 延迟）

- **是什么**：模型从看到 prompt 到产生**第 1 个 token** 的时间。
- **为什么重要**：用户体验上感觉模型"卡不卡"主要看这个。1.5B 蒸馏模型 25 ms ≈ 用户敲完回车就开始看到字，体验丝滑；7B 模型 62 ms 也不算慢。

### 2.6 Throughput（tok/s）

- **是什么**：每秒能生成多少 token。
- **总时长 ≈ 输出长度 / tok/s**。
- 注意：本项目 distilled-1.5B 比 base-1.5B 的 tok/s 低（54.8 vs 88.0），是因为**蒸馏后的输出更长更详尽**（教师风格），生成耗时不只看 tok/s，要结合内容长度看。

### 2.7 Peak VRAM（峰值显存）

- **是什么**：跑一次推理过程中显存占用的最大值。
- **为什么重要**：直接决定**最少需要多大显卡才能部署**。1 GB ⇒ T4/3060 都行；3 GB ⇒ 主流显卡；14 GB ⇒ 至少 A4000/4090 等级。

### 2.8 RAG Recall@K（检索召回率）

- **是什么**：把 200 个测试问题（每题有 gold poem_id）送入 BGE + FAISS，看 top-K 返回的诗词里**包含正确 poem_id 的比例**。
- **K 越大 Recall 越高，但召回越多噪声**。本项目主用 top-4。
- **三类问题分别评**：
  - `author_lookup`（67 题）：通过作者找诗，最简单
  - `line_to_title`（67 题）：从诗句猜诗题，中等
  - `analysis_generation`（66 题）：开放生成题，最难

### 2.9 RAG Latency（检索耗时）

- 一次检索：query 编码 (BGE) + FAISS top-K 搜索 + 元数据装配，总耗时。
- 本项目 mean ≈ 252 ms，p95 ≈ 296 ms，**单次检索是亚秒级**，可以在线上跑。

---

## 三 · 每个模型的完整指标卡

### 3.1 `teacher-7B`（基线：大教师）

| 指标 | val (100 题) | OOD (50 题) |
|---|---|---|
| BERTScore F1 (macro) | **0.829** | **0.871** |
| JSON validity | 1.000 | 1.000 |
| Field coverage (avg) | 1.000 | 1.000 |

**OOD 上 6 字段 BERTScore F1**：translation 0.933 / annotation 0.909 / emotion 0.859 / background 0.889 / artistic_features 0.815 / appreciation 0.818

**速度与资源**：first-token 62 ms / 74.4 tok/s / **14.4 GB VRAM**

**它的角色**：
- 它的输出是其它所有学生 BERTScore 的 **gold 参考**（所以教师自己对自己的 F1 不是 1.0，原因是同一温度下两次生成有微小差异，下面 EXP1 部分专门解释这一点）。
- 它**不参与 LLM-judge**（裁判就是和它比，自比无意义）。

---

### 3.2 `teacher-7B-ft`（EXP1：教师 LoRA 微调版）

| 指标 | val (100 题) | OOD (50 题) |
|---|---|---|
| BERTScore F1 (macro) | **0.845** ↑ | **0.822** ↓ |
| JSON validity | 1.000 | 1.000 |

**OOD 6 字段 F1**：translation 0.888 / annotation 0.846 / emotion 0.798 / background 0.828 / artistic_features 0.763 / appreciation 0.810

**Δ vs teacher-7B（OOD）**：translation −0.045 / annotation −0.063 / emotion −0.061 / background −0.061 / artistic_features −0.052 / appreciation −0.009 / **macro −0.049**

**它的存在**：**EXP1 反向佐证**：教师 7B 在仅 898 条样本上微调后出现典型过拟合（val 上升 +0.015、OOD 下降 −0.049），说明**教师本身已经接近上限，不需要也不应该被微调**。这是论文里一个有价值的"负结果"。

---

### 3.3 `base-1.5B`（EXP2：同尺寸通用基线）

| 指标 | val (100 题) | OOD (50 题) |
|---|---|---|
| BERTScore F1 (macro) | 〔与 distilled 同样 100 题，但是对照组未单独报〕| **0.701** |
| JSON validity | — | 1.000 |

**OOD 6 字段 F1**：translation 0.630 / annotation 0.715 / emotion 0.720 / background 0.686 / artistic_features 0.702 / appreciation 0.755

**速度与资源**：first-token 21 ms / 88.0 tok/s / **3.0 GB VRAM**

**它的角色**：EXP2 的同尺寸对照。看 distilled-1.5B (OOD 0.749) − base-1.5B (OOD 0.701) = **+0.048**，证明**蒸馏带来同尺寸下的真实提升**。

---

### 3.4 `distilled-1.5B` ★（主推产品）

| 指标 | val (100 题) | OOD (50 题) |
|---|---|---|
| BERTScore F1 (macro) | **0.799** | **0.749** |
| JSON validity | 1.000 | 0.960 |
| Field coverage | 1.000 | 0.960 |

**OOD 6 字段 F1**：translation 0.753 / annotation 0.749 / emotion 0.746 / background 0.786 / artistic_features 0.709 / appreciation 0.754

**LLM-judge vs teacher-7B**（norm，0.5 = 持平）：
| 维度 | norm |
|---|---|
| 翻译准确 | 0.483 |
| 情感命中 | 0.542 |
| 注释贴切 | 0.467 |
| 背景克制 | 0.425 |
| 手法到位 | 0.500 |
| 整体可读 | 0.483 |
| **overall** | **0.483** |

**速度与资源**：first-token 25 ms / 54.8 tok/s / **3.0 GB VRAM**

**它的成绩单**：
- 客观 BERTScore F1 OOD 0.749 ≈ 教师 7B 的 0.871 × **86.0%**
- 主观 LLM-judge overall 0.483 ≈ 与教师持平（0.5）
- 显存 3 GB（教师的 1/4.8），first-token 25ms（教师的 1/2.5）
- **核心结论**：用 1/4.8 的显存达成 86% 的客观质量 + 主观近似持平

---

### 3.5 `base-0.5B`（EXP2：更小通用基线）

| 指标 | val (100 题) | OOD (50 题) |
|---|---|---|
| BERTScore F1 (macro) | 0.515 | 0.539 |
| JSON validity | 0.970 | 1.000 |

**OOD 6 字段 F1**：translation 0.465 / annotation 0.502 / emotion 0.565 / background 0.586 / artistic_features 0.565 / appreciation 0.548

**速度与资源**：first-token 12 ms / 101.7 tok/s / **1.0 GB VRAM**

**它的角色**：极小的通用基线。BERTScore 极低（0.539）说明它**根本写不出诗词解析风格的输出**，仅作为"小模型不蒸馏就废"的对照。

---

### 3.6 `distilled-0.5B`（极简旗帜）

| 指标 | val (100 题) | OOD (50 题) |
|---|---|---|
| BERTScore F1 (macro) | **0.779** | **0.730** |
| JSON validity | 0.990 | 0.960 |

**OOD 6 字段 F1**：translation 0.711 / annotation 0.729 / emotion 0.720 / background 0.782 / artistic_features 0.701 / appreciation 0.737

**LLM-judge vs teacher-7B**（norm）：
| 维度 | norm |
|---|---|
| 翻译准确 | 0.408 |
| 情感命中 | 0.442 |
| 注释贴切 | 0.417 |
| 背景克制 | 0.492 |
| 手法到位 | 0.392 |
| 整体可读 | 0.433 |
| **overall** | **0.431** |

**速度与资源**：first-token 19 ms / 69.0 tok/s / **1.0 GB VRAM**

**它的核心数据**：
- vs base-0.5B：F1 OOD **+0.191**（0.730 vs 0.539），蒸馏的提升大于"砍参数量"的损失
- 显存仅 1 GB，可部署在最低端的 GPU 甚至 CPU 上
- 仍然 96% JSON 解析成功

---

## 四 · EXP3 · RAG 消融的指标

仅用 `distilled-1.5B` 跑 20 首 OOD 诗，对比有无 RAG。

| 指标 | no_rag | with_rag | Δ |
|---|---|---|---|
| **BERTScore F1 (macro)** | 0.749 | **0.784** | **+0.035** |
| **JSON validity** | 0.950 | **1.000** | **+0.05** |
| Avg output chars | 433.2 | 430.5 | −2.7 |
| Avg gen time (ms) | 7907 | **6790** | **−1117 (-14%)** |

**结论**：RAG 不仅提升语义质量（+3.5 F1 pts）和结构化成功率（+5 pts），**还把生成时间缩短了 14%**（因为有了上下文模型不需要"硬猜"，输出更聚焦）。

---

## 五 · RAG 系统自己的指标（90_rag_sanity）

测试集：**200 个 query**（67 author_lookup + 67 line_to_title + 66 analysis_generation）
索引规模：**FAISS IndexFlatIP，ntotal = 3,557,557 chunks**

| 子类 | n | @1 | @3 | @5 | @10 | @20 |
|---|---|---|---|---|---|---|
| author_lookup | 67 | 0.49 | 0.60 | 0.63 | 0.73 | 0.85 |
| line_to_title | 67 | 0.30 | 0.42 | 0.46 | 0.52 | 0.69 |
| analysis_generation | 66 | 0.17 | 0.32 | 0.38 | 0.53 | 0.64 |
| **overall** | **200** | **0.32** | **0.45** | **0.49** | **0.60** | **0.73** |

**Latency**：mean **252.6 ms** / p50 249.1 / p95 296.0 / min 238.8 / max 426.8

**怎么读这张表**：
- 简单题（找作者）top-1 就接近 50% 命中，top-20 85%；
- 难题（开放分析）top-1 只 17%，但 top-10 也能到 53% —— 所以**生产环境用 top-4 是性价比甜点**。

---

## 六 · 指标 → 论文章节的对照

| 论文章节 | 该用哪几个指标 / 哪些模型 |
|---|---|
| 主实验定量 | 全 5 模型 BERTScore F1 (val + OOD) + JSON validity → 看 plot1 + plot2 |
| 部署成本分析 | 5 模型 first-token / tok/s / peak VRAM → 看 plot3 + plot4 |
| 主观质量 | distilled-1.5B 和 distilled-0.5B 的 LLM-judge 6 维 → 看 plot5 |
| EXP1（教师微调对照） | teacher-7B vs teacher-7B-ft 的逐字段 F1 + Δ → 看 plot7 |
| EXP2（学生 vs 通用基线） | 同上主实验表（base-0.5B / base-1.5B 都在里面）|
| EXP3（RAG 消融） | F1 / JSON / gen_ms 三联 → 看 plot8 |
| RAG 系统本身 | Recall@K + latency → 看 plot6 + `rag_sanity_summary.json` |

---

## 七 · 三个最容易混淆的点

1. **"教师 7B 和自己比 F1 为什么不是 1.0？"** —— BERTScore 的"参考"是教师**第一次生成**的 1000 条 enrichment 数据；评估时教师**重新生成一遍**，因为温度 > 0，输出会有差异，F1 自然 < 1.0。这反而是好事：给出了一个"参考天花板"基线（教师自己 0.871 = 同分布下两次采样的合理上限）。

2. **"LLM-judge norm 不到 0.5 就说明蒸馏失败吗？"** —— 不。norm = 0.5 是**与教师 7B 完全持平**，0.45–0.55 都属于**主观难以区分**。distilled-1.5B overall 0.483 已经在这个区间内。

3. **"distilled-1.5B 的 tok/s 比 base-1.5B 低，是变慢了？"** —— 不是。蒸馏后的模型学会教师风格（输出更长、更详尽），所以 tok/s 略低、总时长略长。但是**质量**提升远超时延的代价。要比公平，看 first-token 延迟（25 vs 21 ms 差不多），或者看每个完整答复的"质量÷时长"性价比。

---

## 八 · 一句话总结

- **客观看 BERTScore F1 (OOD)**：teacher-7B 0.871 ➜ distilled-1.5B 0.749 ➜ distilled-0.5B 0.730 ➜ base-1.5B 0.701 ➜ base-0.5B 0.539
- **主观看 LLM-judge overall**：distilled-1.5B 0.483（≈ 教师持平）、distilled-0.5B 0.431
- **部署看显存**：14 GB ➜ 3 GB ➜ 1 GB，质量代价仅 14% — 16%
- **RAG 端到端：+3.5 F1 pts、+5 JSON pts、−14% 生成时间**，是性价比最高的工程改进

更详细的命令在 `docs/USE_AND_VISUALIZE.md`；更详细的原理在 `docs/TECHNICAL_DESIGN.md`；最通俗的解释在 `docs/PLAIN_EXPLANATION.md`。
