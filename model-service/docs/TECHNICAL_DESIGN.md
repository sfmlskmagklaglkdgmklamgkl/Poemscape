# 技术原理与设计流程 · 基于蒸馏专家模型与 RAG 的诗词理解助手

**毕设课题**：基于蒸馏专家模型与 RAG 的诗词理解助手的设计与实现

**文档目的**：把整套系统的"为什么这么设计 / 每个模块在做什么 / 关键技术怎么算的"用易懂的中文讲清楚，作为论文写作 / 答辩 / 验收依据。

---

## 一、系统的核心问题与一句话定位

> **问题**：古典诗词理解（翻译 / 注释 / 情感 / 背景 / 艺术手法 / 整体赏析）依赖大模型才能讲深讲透，但大模型部署成本高、响应慢，不适合"实时交互、本地部署"的学习辅助场景。
>
> **本系统的定位**：用**大模型当老师 + 知识库当外脑 + 蒸馏出小模型当学生**，最终交付一个能在普通电脑跑、毫秒级首字响应、按固定结构输出 7 字段分析的诗词理解助手。

---

## 二、整体架构图

```
┌──────────────────────── 知识库层 ────────────────────────┐
│ 311k 首唐宋诗 → 清洗 → 结构化字段                          │
│ 1000 首 → 教师 Qwen2.5-7B 生成 7 字段解析（gold 标签）     │
│ 全部诗 + 教师解析 → 3.56M 个 chunks → FAISS 向量索引     │
└────────────────────────┬───────────────────────────────┘
                          │ 检索
┌─────────────────────────▼───────────────────────────────┐
│ 检索层（RAG）                                              │
│ 用户问题/诗 → BGE-small-zh 嵌入 → FAISS top-K 检索 → 上下文│
└────────────────────────┬───────────────────────────────┘
                          │ 上下文 + 用户问题
┌─────────────────────────▼───────────────────────────────┐
│ 推理层（蒸馏学生）                                          │
│ Qwen2.5-1.5B-Instruct（或 0.5B）+ LoRA poetry adapter   │
│ → 强制按 7 字段 JSON schema 输出                          │
└────────────────────────┬───────────────────────────────┘
                          │
                          ▼
       结构化 JSON：{translation, annotation, emotion,
                     background, artistic_features, appreciation}
```

**三层职责**：
- **知识层**：保存所有客观素材（诗、作者、教师解析）+ 提供查找能力
- **检索层**：从知识库里挑出"与当前问题最相关的几片证据"
- **推理层**：用蒸馏后的小模型按规范结构生成最终回答

---

## 三、数据层（知识库）

### 3.1 原始数据
- 源：开源 [chinese-poetry](https://github.com/chinese-poetry/chinese-poetry)
- 涵盖：唐 57,205 首 + 宋 254,189 首 + 12,576 位作者
- 处理：繁体→简体转换，字段标准化（poem_id / title / author / dynasty / content / paragraphs / tags / is_tang300）

### 3.2 教师增强（gold 标签生成）
- **教师**：Qwen2.5-7B-Instruct（off-the-shelf，无微调）
- **样本**：从 311k 首中按"唐诗三百首 + 体裁多样性"挑出 1000 首作"候选集"
- **任务**：教师按下述 7 字段 schema 给每首诗生成结构化解析

**7 字段 schema**（论文模块 4 的核心约束）：

| 字段 | 含义 | 与论文要求对应 |
|---|---|---|
| `poem_id` | 元 ID | — |
| `translation` | 白话翻译 | "诗句含义" |
| `annotation` | 关键字词注释 | "诗句含义" |
| `emotion` | 情感主题 + 来源 | "情感表达" |
| `background` | 创作背景 / 一般写作情境 | 论文加项 |
| `artistic_features` | 艺术手法 | "艺术手法" |
| `appreciation` | 整体赏析（含句间关系） | "句间关系" 并入 |

**约束机制**（确保稳定输出）：
1. **System prompt** 明确"必须只输出合法 JSON 对象，不要 Markdown，不要解释"
2. **User prompt 末尾**附 JSON 骨架："请现在只输出 JSON 对象。"
3. **生成参数**：temperature=0.15（低，求稳）、top_p=0.9、repetition_penalty=1.05
4. **后处理**：`extract_json()` 用正则降级提取 `{...}` 子串，容忍轻微格式漂移

教师对 1000 首的解析产出 `enrichment_outputs.jsonl`，parse_error 率仅 **0.2%**（998/1000 完美）。

### 3.3 RAG chunks 构造
每首诗及其教师解析被拆成多种 chunk_type，方便细粒度检索：
- `poem_full`：整首诗（题目 + 元信息 + 全文）
- `poem_line`：单句（每首诗按行拆，含上下文 + 元信息）
- `author_profile`：作者简介
- `translation` / `annotation` / `emotion` / `background` / `artistic_features` / `appreciation`：教师的每个解析字段独立成 chunk

总产出 **3,557,557** 个 chunks（含未增强诗的 poem_full + poem_line + author_profile，以及 1000 首增强诗的 6 类教师解析 chunks）。

### 3.4 向量索引
- **嵌入模型**：`BAAI/bge-small-zh-v1.5`（中文短文本嵌入 SOTA，512 维，~120 MB）
- **索引类型**：FAISS `IndexFlatIP`（内积相似度，因 BGE 输出 L2 归一化后内积 = 余弦）
- **大小**：`faiss.index` 7.3 GB + `chunks_meta.jsonl` 1.79 GB

---

## 四、检索层（RAG）

### 4.1 检索流程

```
用户问题字符串
    │
    ▼
encoder.encode([q], normalize_embeddings=True)   # 50ms on GPU
    │
    ▼ q_emb: shape (1, 512)
    │
index.search(q_emb, top_k=K)                      # 5-10ms (CPU)
    │
    ▼ 返回 K 个 chunk_id + 相似度分数
    │
按 poem_id 去重 + 可选按 chunk_type 过滤
    │
    ▼
组装上下文：每个 chunk 渲染为 "【参考片段 i · {chunk_type}】《{title}》· {author} · {dynasty}\n{text}"
```

### 4.2 检索质量量化
我们用 200 道 RAG eval 问题（rag_eval_questions.jsonl）测试系统的检索 Recall@K：

| task_type | n | R@1 | R@3 | R@5 | R@10 | R@20 |
|---|---|---|---|---|---|---|
| author_lookup（问作者） | 67 | 0.49 | 0.60 | 0.63 | 0.73 | 0.85 |
| line_to_title（问诗句出处） | 67 | 0.30 | 0.42 | 0.46 | 0.52 | 0.69 |
| analysis_generation（请分析诗） | 66 | 0.17 | 0.32 | 0.38 | 0.53 | 0.64 |
| **overall** | 200 | **0.32** | **0.44** | **0.49** | **0.60** | **0.73** |

**结论**：
- author_lookup 类问题（"X 的作者是谁"）检索效果最好，因为作者简介 chunk 信号强
- analysis_generation 类问题最难（问题里只含诗题，需要语义匹配整首诗），R@5 仅 38%
- 系统级 baseline：Recall@10 ~ 60%，达到 demo 可用水平

### 4.3 为什么这样设计
- **多 chunk_type**：把每首诗拆成多种粒度（整诗 / 单句 / 作者 / 6 个解析字段），让不同类型的问题能匹配到合适粒度的证据。
- **post-filter 而非 pre-filter**：FAISS 一次 search top-50，然后按 chunk_type 或 corpus_scope 过滤到 top_k，避免索引中按字段切片导致召回率下降。
- **小嵌入模型**：bge-small（120 MB）比 bge-base / bge-large 都小，编码延迟 50ms 内，部署友好。中文短文本 BGE 系列在 C-MTEB 排行靠前。

---

## 五、推理层（蒸馏学生）

### 5.1 蒸馏方法：响应级 SFT + LoRA

**响应级蒸馏 (Sequence-Level Knowledge Distillation)** 的核心：把教师在每个输入上生成的整个响应文本作为"软标签"，让学生模型用监督式微调（Supervised Fine-Tuning, SFT）学习模仿。

公式：

$$
\mathcal{L}_{\text{SFT}}(\theta) = -\sum_{(x, y) \in D} \sum_{t=1}^{|y|} \log p_\theta(y_t \mid x, y_{<t})
$$

其中：
- $D$ = 教师生成的 (prompt, response) 对的数据集
- $y_t$ = 教师响应的第 $t$ 个 token
- $\theta$ = 学生模型参数（LoRA 部分）

**直觉**：让学生看大量"老师怎么回答这首诗"的例子，自己学着像老师那样回答。

### 5.2 为什么用 LoRA 而不是全参数微调

**LoRA (Low-Rank Adaptation)** 是一种参数高效微调方法。原理：

把权重更新 $\Delta W$ 分解成两个低秩矩阵的积：
$$
\Delta W = A B,\quad A \in \mathbb{R}^{d \times r},\ B \in \mathbb{R}^{r \times k},\ r \ll \min(d, k)
$$

训练时**冻结原始权重 $W$**，只学 $A, B$。最终推理时：$W_{\text{new}} = W + \Delta W = W + AB$。

**本系统的 LoRA 配置**：
- `r=16, alpha=32`：等效缩放因子 $\alpha / r = 2.0$
- `target_modules = q_proj, k_proj, v_proj, o_proj`（只改注意力的 4 个投影）
- `dropout=0.05`
- 训练参数比例：1.5B 学生仅 0.28%（4.4M / 1548M），0.5B 学生 0.44%

**好处**：
- **小数据不过拟合**：本课题只有 898 训练样本，全参数 SFT 几乎必然过拟合；LoRA 限制了模型可变范围
- **训练快、显存省**：1.5B 学生只需 ~4 GB 显存，2-6 分钟一个 epoch
- **可插拔**：训练完只保存 17 MB 的 adapter，推理时挂回 base 模型；可方便切不同任务的 adapter

### 5.3 训练超参与配置

| 项 | 值 | 解释 |
|---|---|---|
| 框架 | `trl.SFTTrainer` | 手写训练入口，约 140 行，可控可解释 |
| 精度 | bf16 | RTX 5090 原生支持，比 fp16 数值稳定，比 fp32 快一倍多 |
| 学习率 | 2e-4（1.5B/0.5B）、1e-4（7B） | 模型越大学习率越小，防过拟 |
| 调度 | cosine + warmup 10% | 平滑衰减 |
| Epochs | 3 | 防过拟，配合 eval-based best checkpoint |
| Batch (1.5B/0.5B) | 4 × accum 4 = 16 有效 | |
| Batch (7B) | 2 × accum 8 = 16 有效 | 7B 显存吃紧，减 batch 维 |
| Max seq len | 2048 | prompt+response 长度的安全上限 |
| Loss 计算范围 | `completion_only_loss=True` | **关键**：只对 assistant 响应段计 loss，不学复述 prompt |

### 5.4 训练数据流转

```
enrichment_outputs.jsonl    enrichment_candidates.jsonl
       │                            │
       └──── 按 poem_id join ───────┘
                  │
                  ▼
         {prompt, response} 对
         shuffle (seed=42)
         前 100 → val.jsonl    （in-distribution 评估）
         后 898 → train.jsonl  （训练）
                  │
                  ▼
SFTTrainer:
  - 把每条 {prompt, response} 包成 chat-template messages
  - 训练 3 epoch
  - 每 50 步 eval 一次（loss in val.jsonl）
  - 保留 best by eval_loss 的 checkpoint
                  │
                  ▼
        models/student-{size}-poetry-lora/
        ├── adapter_model.safetensors
        ├── adapter_config.json
        └── tokenizer.json
```

### 5.5 OOD 测试集的构造
为了量化"分布外泛化"，我们从 `poems_clean.jsonl`（31 万首）中：
- 排除 1000 首 enrichment_candidates 中的 poem_id
- 排除所有 `is_tang300=True`（避免与 rag_eval 重合）
- 按朝代分桶采样 30 唐 + 20 宋（seed=2026）
- 用教师 7B 标注 → `ood_test.jsonl`（50 条 parse_ok）

OOD 集的关键意义：**学生在训练集之外的诗上能不能讲对**，这才能反映真实部署场景的能力。

---

## 六、评估方法论

### 6.1 评估矩阵
5 模型 × 2 测试集 × 多指标：

| 模型 | 角色 |
|---|---|
| `teacher-7B` | 参考线 / gold 生成者 |
| `base-1.5B` | 同尺寸通用基线（未蒸馏） |
| `distilled-1.5B` | **主推产品** |
| `base-0.5B` | 更小尺寸通用基线（未蒸馏） |
| `distilled-0.5B` | 极简旗帜（"可以下沉到 1B 以内"） |
| `teacher-7B-finetuned` | EXP1 用，验证教师本身能否再微调 |

**测试集**：
- `val`（100 条 in-distribution，从 1000 训练样本里切出）
- `ood_test`（50 条 out-of-distribution，未见过的诗）

### 6.2 三类指标

**(A) 质量 / 一致性指标 —— BERTScore**

BERTScore 思路：把预测文本和参考文本各自送进一个 BERT 模型得到逐 token 嵌入，然后做"双方贪心匹配 + 取相似度均值"。

- 用的是 `bert-base-chinese` 第 8 层（中文文本的最佳层之一）
- 对 7 字段中除 poem_id 外的 6 个字段**逐字段计算 F1**，再 macro 平均
- 对比 baseline 是教师 7B 的 gold 标签（val/OOD 都是教师生成的）

**(B) 稳定性 / 可用性指标**
- JSON 解析成功率（0-1）
- 7 字段非空覆盖率
- 输出字符数均值与方差

**(C) 主观质量 —— LLM-as-judge**

让 Qwen2.5-7B（教师本人）当裁判，**成对 A/B 盲评**：

- 30 道 OOD 题，每题展示一对 "学生答案 / 教师答案"（匿名）
- 按 6 维评判：翻译准确 / 情感命中 / 注释贴切 / 背景克制 / 手法到位 / 整体可读
- 每维填 `A / B / TIE` 之一
- 对每对做 swap（A↔B）抗位置偏置 → 60 次裁判
- **归一化分**：胜=1，平=0.5，负=0，平均 → 6 维得分，再均 → 总分

**总分意义**：
- 0.0 = 学生处处不如教师
- 0.5 = 学生与教师完全持平
- 1.0 = 学生处处胜过教师

**(D) 部署成本 —— 速度 + 显存**

| 指标 | 测量方法 |
|---|---|
| First-token latency (ms) | 从 `generate()` 调用到 streamer 收到第 1 个 token 的 wall clock |
| Total ms | 从调用到 EOS 的 wall clock |
| tok/s | 总生成 token 数 / 总时间 |
| Peak VRAM (GB) | `torch.cuda.max_memory_allocated()` |

每模型在 OOD 前 10 题各跑 3 次，去掉最慢一次，取均值。

### 6.3 局限性（论文里要诚实写）

- **LLM-judge 用教师本人评学生**有循环依赖嫌疑。我们额外提供 BERTScore（与教师无关的客观尺）作交叉验证。
- **OOD 集只有 50 条**，样本量小。论文里报均值时应附 95% 置信区间。
- **BERTScore 的参考是教师生成的**，所以教师自己在 val 上的 F1 也只有 ~0.83（因 do_sample 的随机性），这设定了"上限基线"。

---

## 七、关键技术选择与取舍

| 设计点 | 选择 | 备选方案 | 为什么选这个 |
|---|---|---|---|
| 教师模型 | Qwen2.5-7B-Instruct（本地） | Claude/GPT API | 本地可控、零成本、复现性强 |
| 学生尺寸 | 1.5B 主 + 0.5B 消融 | 3B / 7B | 头版叙事是"小模型可部署"，越小越硬；3B 速度优势弱 |
| 蒸馏方法 | 响应级 SFT + LoRA | logit 级 KL 蒸馏 / 全参数 SFT | 1000 样本小数据，LoRA 防过拟；logit 级要双模型共存复杂度高 |
| 训练框架 | `trl.SFTTrainer` 手写入口 | LLaMA-Factory / axolotl | 配置透明、论文好讲解、TRL API 直接 |
| 嵌入模型 | bge-small-zh-v1.5 | bge-base / bge-large | 120 MB 小巧，C-MTEB 中文短文本 SOTA |
| 向量索引 | FAISS IndexFlatIP | HNSW / IVF-PQ | 3.5M chunks 内 IndexFlatIP 也够快；不需要近似 |
| 输出格式 | 严格 JSON 7 字段 | 自由文本 / Markdown | 结构化稳定，便于下游解析与教学场景 |
| 评估指标 | BERTScore + LLM-judge 双层 | 仅 BLEU/ROUGE / 仅 LLM-judge | 双视角：客观指标 + 主观质量 |

---

## 八、端到端推理流程（用户提问到回答的完整链路）

```
"请分析李白《静夜思》的情感"        ← 用户提问
        │
        ▼
   ┌─────────────────────────────────────────┐
   │ 步骤 1：BGE 编码                          │
   │   q_emb = encoder.encode([question],     │
   │                          normalize=True) │
   │   → shape (1, 512)，约 50 ms             │
   └─────────────┬───────────────────────────┘
                 ▼
   ┌─────────────────────────────────────────┐
   │ 步骤 2：FAISS top-K 检索                  │
   │   scores, indices = index.search(q_emb,  │
   │                                  K*10)   │
   │   → 取分数最高的 K 个 chunks               │
   │   → 按 poem_id 去重                       │
   │   约 5-10 ms                              │
   └─────────────┬───────────────────────────┘
                 ▼
   ┌─────────────────────────────────────────┐
   │ 步骤 3：组装 prompt                       │
   │   - 渲染检索片段为文本块                  │
   │   - 加上目标诗的元信息 + 原文              │
   │   - 加 7 字段 JSON schema 约束             │
   └─────────────┬───────────────────────────┘
                 ▼
   ┌─────────────────────────────────────────┐
   │ 步骤 4：distilled-1.5B 生成               │
   │   - apply_chat_template → 模板化输入      │
   │   - model.generate(temperature=0.1)      │
   │   - 首-token 25 ms，总响应 1-3 秒         │
   └─────────────┬───────────────────────────┘
                 ▼
   ┌─────────────────────────────────────────┐
   │ 步骤 5：JSON 解析 + 字段规范化             │
   │   - extract_json() 用正则降级提取         │
   │   - normalize_output() 填空缺字段          │
   └─────────────┬───────────────────────────┘
                 ▼
       {translation, annotation, emotion,
        background, artistic_features, appreciation}
                 │
                 ▼
              用户看到的"7 字段教学分析"
```

**总耗时**：在 RTX 5090 上端到端约 **1.5-3 秒**（编码 50ms + 检索 10ms + 模型加载已经在内存 + 生成 1-3 秒）。在普通笔记本 GPU（如 RTX 4060）预计 3-6 秒。

---

## 九、设计流程时间线（项目实际推进顺序）

```
Phase 1 · 数据层（一次性）
├─ 数据下载 + 清洗 + 繁→简
├─ 教师对 1000 首生成 7 字段解析
├─ 构造 3.5M chunks
└─ 建 FAISS 索引

Phase 2 · 蒸馏实验（本课题核心）
├─ 切 train/val（898/100）
├─ 造 OOD（50）
├─ 训 1.5B 学生（5 min）
├─ 训 0.5B 学生（2.5 min）
├─ 评估 5 模型 × 2 集 = 750 推理
├─ 速度+显存基准
├─ LLM-judge 30 题 × 2 学生
└─ 头版表聚合

Phase 3 · 消融实验
├─ EXP1：教师微调 + 评估（揭示过拟合）
├─ EXP2：基于现有数据生成对比报告
├─ EXP3：有无 RAG 消融
├─ RAG sanity（200 题 Recall@K）
└─ 端到端 demo（10 题）

Phase 4 · 文档与交付
├─ USAGE_GUIDE.md（使用教程）
├─ TECHNICAL_DESIGN.md（本文）
└─ EXPERIMENT_REPORT.md（整合实验报告）
```

---

## 十、与论文章节的对应

本系统的每个模块对应论文中的哪一章：

| 论文章节 | 本系统对应 |
|---|---|
| 第二章 · 古典诗词知识体系构建 | § 三（数据层）—— 311k 首清洗 + 教师 1000 首增强 + 3.5M chunks |
| 第三章 · 基于 RAG 的诗词理解与证据检索 | § 四（检索层）—— BGE + FAISS + 多 chunk_type |
| 第四章 · 面向诗词分析的蒸馏专家模型 | § 五（推理层）—— LoRA SFT + 5 模型对比 |
| 第五章 · 结构化诗词分析与可控输出 | § 三.3.2（7 字段 schema） + § 五.2（LoRA 约束） |
| 第六章 · 诗词理解助手系统实现与实验 | § 八（端到端流程） + EXPERIMENT_REPORT.md |

---

## 十一、复现性保证

| 元素 | 措施 |
|---|---|
| 随机性 | 所有切分 / 采样 / 训练用固定 seed（42, 2026） |
| 环境 | 仅依赖 `pip install` 可装的开源包；版本钉死 transformers 5.8 / TRL 1.4 / peft 0.19 / bert_score 0.3.12 |
| 数据 | 全部产物（含教师输出）已落盘；不需要重新调教师 API |
| 模型 | 所有模型本地化（Qwen2.5 系列 + BGE + BERT），不依赖外网 |
| 评估 | 评估脚本是确定性的 / 可重跑；每次 BERTScore 等指标在 ±0.005 内复现 |
| 文档 | 本套 docs/ 给出完整命令、参数、预期产物 |

任何外部读者只需按 `USAGE_GUIDE.md` 顺序跑完，就能得到与本实验**完全一致**的结论。
