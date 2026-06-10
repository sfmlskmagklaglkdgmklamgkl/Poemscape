注意：每一次启动32b的时候，请开启conda activate poetry-teacher，这个环境。

# 唐诗理解助手 RAG 数据处理流水线

本脚本集用于把当前基础诗词 JSON 数据处理成毕业设计可用的 RAG 知识库数据。

## 推荐目录

```text
project_root/
├─ data/
│  ├─ raw/                 # 放原始 json 文件，或直接放 tang.zip
│  ├─ processed/           # 输出清洗、增强、切片数据
│  └─ index/               # 输出 FAISS 向量索引
├─ scripts/
└─ requirements.txt
```

## 运行顺序

```bash
# 0. 检查数据结构，确认是否缺少 poet.tang.*.json
python scripts/00_inspect_dataset.py

# 1. 清洗基础诗词库，并生成基础 RAG chunks、待增强候选集、测试问题
python scripts/01_prepare_base_corpus.py

# 2. 生成教师模型补充字段的 prompt 文件
python scripts/02_make_enrichment_prompts.py --limit 1000

# 3. 使用你选择的教师模型批量回答 prompts/enrichment_prompts.jsonl
#    产物保存为 data/processed/enrichment_outputs.jsonl
#    注意：本脚本集不绑定具体 API，避免泄露 key，也便于你替换成本地大模型。

# 4. 合并教师模型补充字段，生成 poems_enriched.jsonl
python scripts/03_merge_enrichment_outputs.py

# 5. 根据增强数据生成最终 RAG chunks
python scripts/04_build_rag_chunks.py

# 6. 构建 FAISS 向量索引
python scripts/05_build_faiss_index.py

# 7. 检索测试
python scripts/06_query_rag_index.py --query "李白的诗表达了什么情感？" --top_k 5
```

## 当前数据风险

如果 `00_inspect_dataset.py` 显示没有 `poet.tang.*.json`，则当前诗歌正文不构成严格意义上的“全唐诗核心语料”。这种情况下建议：

1. 补充 `poet.tang.*.json` 作为核心全唐诗语料；或者
2. 在论文中把当前数据描述为“古典诗词/唐诗体裁扩展语料”，不要直接写成“全唐诗核心语料”。




