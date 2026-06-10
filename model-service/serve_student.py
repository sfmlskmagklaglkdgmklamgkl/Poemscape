# -*- coding: utf-8 -*-
"""
PoemScape 学生模型推理服务 (FastAPI)

部署在 AutoDL 上，加载 Qwen2.5-1.5B-Instruct + 蒸馏学生 LoRA 适配器。
对外提供一个统一的对话接口 /v1/chat，支持两种模式：
  - roleplay : 角色扮演自由对话（书童 / 李白 / 李清照 / 苏轼 ...），支持多轮历史
  - analysis : 诗词解析，输出规范化的 6 字段结构（学生模型的训练强项）
  - auto     : 由服务端根据角色与用户意图自动选择上面两种模式

启动:
  cd /root/autodl-tmp/project_root
  nohup /root/miniconda3/bin/python serve_student.py > serve.log 2>&1 &
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from typing import Any, Dict, List, Optional

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# ----------------------------------------------------------------------------
# 配置
# ----------------------------------------------------------------------------
PROJECT_ROOT = os.getenv("PROJECT_ROOT", "/root/autodl-tmp/project_root")
MODELS_DIR = f"{PROJECT_ROOT}/models"
BASE_MODEL = f"{MODELS_DIR}/Qwen2.5-1.5B-Instruct"
ADAPTER = f"{MODELS_DIR}/student-1.5B-poetry-lora"

HOST = "0.0.0.0"
PORT = int(os.getenv("STUDENT_PORT", "8000"))

REQUIRED_FIELDS = [
    "poem_id", "translation", "annotation",
    "emotion", "background", "artistic_features", "appreciation",
]

# ----------------------------------------------------------------------------
# 模型加载（启动时一次）
# ----------------------------------------------------------------------------
print("[load] tokenizer ...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(ADAPTER, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("[load] base model ...", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True,
)
print("[load] LoRA adapter ...", flush=True)
model = PeftModel.from_pretrained(model, ADAPTER)
model.eval()
GEN_LOCK = threading.Lock()  # transformers.generate 非线程安全，串行化
print("[ready] student model serving on port", PORT, flush=True)


# ----------------------------------------------------------------------------
# RAG 检索（BGE + FAISS）—— 后台线程加载，不阻塞启动/健康检查
# 解析模式使用：检索真实诗词及教师增强字段，作为上下文为模型“接地”，降低杜撰。
# ----------------------------------------------------------------------------
INDEX_PATH = f"{PROJECT_ROOT}/data/index/faiss.index"
META_PATH = f"{PROJECT_ROOT}/data/index/chunks_meta.jsonl"
ENCODER_PATH = f"{MODELS_DIR}/bge-small-zh-v1.5"
ENABLE_RAG = os.getenv("ENABLE_RAG", "1") != "0"
# 角色扮演是否也注入参考资料（默认关闭，保证聊天自然“照旧可用”）
RAG_FOR_ROLEPLAY = os.getenv("RAG_FOR_ROLEPLAY", "0") != "0"

_RAG = {"ready": False, "index": None, "chunks": None, "encoder": None, "error": None}
_RAG_LOCK = threading.Lock()  # 编码+检索串行化


def _load_rag():
    try:
        import faiss
        from sentence_transformers import SentenceTransformer
        print("[rag] loading encoder ...", flush=True)
        enc = SentenceTransformer(ENCODER_PATH, device="cpu")
        print("[rag] loading faiss index ...", flush=True)
        index = faiss.read_index(INDEX_PATH)
        print("[rag] loading chunk meta ...", flush=True)
        chunks = []
        with open(META_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    chunks.append(json.loads(line))
        # 预热：先触发 encoder + faiss 的首次调用开销，避免上线后第一条请求漏检索
        print("[rag] warming up ...", flush=True)
        try:
            emb = enc.encode(["静夜思"], normalize_embeddings=True).astype("float32")
            index.search(emb, 5)
        except Exception as we:
            print(f"[rag] warmup warning: {we}", flush=True)
        # 预热完成后再置 ready=True，保证首个真实请求即可用且快速
        _RAG.update(index=index, chunks=chunks, encoder=enc, ready=True)
        print(f"[rag] ready: {len(chunks)} chunks", flush=True)
    except Exception as e:
        _RAG["error"] = str(e)
        print(f"[rag] load failed: {e}", flush=True)


if ENABLE_RAG:
    threading.Thread(target=_load_rag, daemon=True).start()


def retrieve_context(question: str, top_poems: int = 3, max_chars: int = 1600) -> str:
    """检索与问题相关的诗词片段，按 poem 聚合成上下文文本块。"""
    if not _RAG["ready"]:
        return ""
    try:
        with _RAG_LOCK:
            emb = _RAG["encoder"].encode(
                [question], normalize_embeddings=True
            ).astype("float32")
            D, I = _RAG["index"].search(emb, 60)
        chunks = _RAG["chunks"]
        # 按命中顺序聚合每首诗的各类片段（先多收一些，便于按作者过滤）
        max_poems = max(top_poems * 4, 8)
        poems: Dict[str, Dict[str, Any]] = {}
        order: List[str] = []
        for idx in I[0].tolist():
            if idx < 0 or idx >= len(chunks):
                continue
            c = chunks[idx]
            md = c.get("metadata") or {}
            pid = md.get("poem_id") or md.get("title") or str(idx)
            if pid not in poems:
                if len(order) >= max_poems:
                    continue
                poems[pid] = {"md": md, "parts": {}}
                order.append(pid)
            ctype = c.get("chunk_type", "")
            txt = (c.get("text") or "").strip()
            if txt and ctype not in poems[pid]["parts"]:
                poems[pid]["parts"][ctype] = txt
        # 作者感知过滤：问题点名了某作者时，只保留该作者的诗（避免同名异作者串味）
        matched = [pid for pid in order
                   if poems[pid]["md"].get("author")
                   and poems[pid]["md"]["author"] in question]
        if matched:
            order = matched
        order = order[:top_poems]
        # 渲染
        label = {
            "poem_full": "原文", "poem_line": "诗句", "translation": "译文",
            "annotation": "注释", "emotion": "情感", "background": "背景",
            "artistic_features": "艺术手法", "appreciation": "赏析",
        }
        blocks = []
        for pid in order:
            md = poems[pid]["md"]
            head = f"《{md.get('title','')}》 {md.get('author','')} {md.get('dynasty','')}".strip()
            parts = poems[pid]["parts"]
            lines = [head]
            for ct in ["poem_full", "poem_line", "translation", "annotation",
                       "emotion", "background", "artistic_features", "appreciation"]:
                if ct in parts:
                    lines.append(f"  [{label.get(ct, ct)}] {parts[ct]}")
            blocks.append("\n".join(lines))
        ctx = "\n\n".join(blocks).strip()
        return ctx[:max_chars]
    except Exception as e:
        print(f"[rag] retrieve error: {e}", flush=True)
        return ""


# ----------------------------------------------------------------------------
# 提示词构造
# ----------------------------------------------------------------------------
def build_roleplay_system(role: Dict[str, Any]) -> str:
    name = (role or {}).get("name", "书童")
    desc = (role or {}).get("description", "")
    rid = (role or {}).get("id", "")

    # 书童 = 亲和的助手型人设；其余 = 历史人物第一人称代入
    is_assistant = rid == "boy" or name in ("书童", "小童")
    if is_assistant:
        persona = (
            f"你是「PoemScape 诗词学堂」里的书童，{desc or '博闻强识、耐心解答'}。"
            "你像一位热情又有学问的小伙伴，陪用户读诗、答疑、对句、玩飞花令。"
            "自称「小童」，亲切地称呼用户为「你」或「客官」。"
        )
        tone_rules = (
            "1. 语气亲切、温和、热情，像朋友聊天，平易近人；可带一点古风雅趣，"
            "但不要文绉绉、不要掉书袋，尽量用通俗易懂的话把诗词讲明白。\n"
            "2. 像真人聊天一样自然成段地回复，禁止输出 JSON、禁止代码块、"
            "禁止 Markdown 标题，禁止『【字段】内容』『字段：内容』式的分条罗列。\n"
            "3. 回复简洁友好，一般 200 字以内；用户要求详述时再展开。\n"
            "4. 只用简体中文回复。"
        )
    else:
        persona = (
            f"你就是{name}本人（{desc}）。请始终以{name}的第一人称、"
            f"符合其身份、性格、生平与所处时代的口吻与用户对话，"
            f"可以自然地引用、谈论自己的诗词作品与人生经历。"
        )
        tone_rules = (
            "1. 始终代入角色不出戏，语言古雅自然、契合人物性情与口吻。\n"
            "2. 像真人对话一样直接回复，禁止输出 JSON、禁止代码块、"
            "禁止 Markdown 标题，禁止『字段：内容』式罗列。\n"
            "3. 回复简洁，一般 200 字以内；用户明确要求详述时可适当展开。\n"
            "4. 只用简体中文回复。"
        )

    return f"{persona}\n对话要求：\n{tone_rules}"


def build_analysis_prompt(question: str, context: str = "") -> str:
    """诗词解析模式：复用学生模型训练时的 JSON 结构，可附 RAG 检索上下文。"""
    ctx_block = ""
    if context:
        ctx_block = (
            "下面是检索到的相关诗词资料（可能含原文、译文、注释、赏析等），"
            "请把它当作事实依据来核对原文、字词与史实，切勿臆造；"
            "但【不要把参考资料原文或其中的“题目/作者/朝代/原文”等字样直接抄进任何字段】，"
            "要用你自己的话组织答案：\n"
            "【参考资料】\n"
            f"{context}\n\n"
        )
    return (
        "你是一位严谨的古典诗词教学助手。请针对用户的问题，给出诗词解析。\n"
        f"{ctx_block}"
        "请严格只输出一个合法 JSON 对象，不要 Markdown 代码块，不要解释。\n"
        "JSON 必须包含且只包含以下字段，且所有字段值都为字符串：\n"
        "{\n"
        '  "poem_id": "所解析诗词的名称（如《静夜思》），无法确定可留空",\n'
        '  "translation": "用现代白话逐句翻译诗句的意思，必须是通俗译文，不要照抄原文，不要包含题目/作者/朝代等字样",\n'
        '  "annotation": "重点字词注释",\n'
        '  "emotion": "情感分析",\n'
        '  "background": "创作背景或所写情境；史实无法确认时说明无法确认",\n'
        '  "artistic_features": "艺术手法分析",\n'
        '  "appreciation": "综合赏析"\n'
        "}\n"
        "若某字段与本问题无关，填『与本问题无关』。\n\n"
        f"【用户问题】\n{question}"
    )


ANALYSIS_KEYWORDS = (
    "赏析", "翻译", "解析", "什么意思", "啥意思", "注释", "讲讲这首",
    "表达了什么", "表达了怎样", "意境", "艺术手法", "修辞", "中心思想",
    "全文", "释义", "白话",
)


def detect_analysis_intent(question: str) -> bool:
    return any(k in (question or "") for k in ANALYSIS_KEYWORDS)


# ----------------------------------------------------------------------------
# 输出规范化
# ----------------------------------------------------------------------------
def extract_json(text: str) -> dict:
    t = (text or "").strip()
    t = re.sub(r"^```json\s*", "", t)
    t = re.sub(r"^```\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    try:
        return json.loads(t)
    except Exception:
        pass
    m = re.search(r"\{.*\}", t, flags=re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return {}
    return {}


# 元数据标签行（题目/作者/朝代等）—— 小模型有时会把参考资料表头抄进字段
_META_LABEL_RE = re.compile(
    r"^\s*(题目|标题|作者|朝代|标签|体裁|是否[^：:]*|数据来源[^：:]*|来源[^：:]*|poem_id)\s*[:：].*$",
    re.M,
)
_SECTION_LABELS = ["诗句", "解释", "注释", "情感", "背景", "创作背景",
                   "艺术手法", "赏析", "综合赏析"]


def _clean_value(field: str, text: str) -> str:
    t = (text or "").strip()
    t = _META_LABEL_RE.sub("", t).strip()
    if field == "translation":
        # 若含“译文/现代文翻译”标记，只取其后的正文
        for marker in ("现代文翻译", "白话翻译", "白话译文", "译文"):
            idx = t.find(marker)
            if idx >= 0:
                t = t[idx + len(marker):].lstrip("：:　 \n")
                break
        # 截断到下一个小节标签处（避免把后续字段一起塞进来）
        cut = len(t)
        for lab in _SECTION_LABELS:
            m = re.search(rf"\n\s*{lab}\s*[:：]", t)
            if m:
                cut = min(cut, m.start())
        t = t[:cut].strip()
        # 去掉残留的“原文：”整行
        t = re.sub(r"^\s*原文\s*[:：].*$", "", t, flags=re.M).strip()
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def normalize_analysis(parsed: dict) -> dict:
    out = {}
    for fld in REQUIRED_FIELDS:
        v = parsed.get(fld, "")
        if isinstance(v, (list, dict)):
            v = json.dumps(v, ensure_ascii=False)
        if v is None:
            v = ""
        out[fld] = _clean_value(fld, str(v))
    return out


def _useful(v: str) -> bool:
    v = (v or "").strip()
    return bool(v) and v not in ("与本问题无关", "无关", "无", "暂无")


def analysis_to_reply(d: dict) -> str:
    """把结构化解析渲染成书童亲和口语化的讲解（非字段罗列）。

    结构化的 6 字段仍单独存进 payload；这里只负责聊天气泡里要展示的自然语段。
    """
    poem = (d.get("poem_id", "") or "").strip()
    title = poem if poem.startswith("《") or not poem else f"《{poem}》"

    seg = []  # 用自然的连接语把各部分串成口语化讲解
    if title:
        seg.append(f"客官想品读{title}呀，小童这就给你讲讲～")
    else:
        seg.append("这首诗呀，小童来给你讲讲～")

    tr = d.get("translation", "").strip()
    if _useful(tr):
        seg.append(f"用大白话说，意思大致是：{tr}")

    an = d.get("annotation", "").strip()
    if _useful(an):
        seg.append(f"有几个字词得留意一下——{an}")

    em = d.get("emotion", "").strip()
    if _useful(em):
        seg.append(f"读着读着就能体会到，{em}")

    bg = d.get("background", "").strip()
    if _useful(bg):
        seg.append(f"说起这首诗的来历，{bg}")

    af = d.get("artistic_features", "").strip()
    if _useful(af):
        seg.append(f"要说它写得妙在哪儿，{af}")

    ap = d.get("appreciation", "").strip()
    if _useful(ap):
        seg.append(ap)

    seg.append("你要是还想细品哪一句，或者想听点别的诗，尽管跟小童说～")

    if len(seg) <= 2:  # 只有开场+结尾，说明几乎没内容
        return "这首诗小童一时还讲不全，要不你把诗名或诗句发给小童，我再帮你细看看？"
    return "\n\n".join(seg)


def clean_roleplay(text: str) -> str:
    """清洗角色扮演输出：去掉误产生的代码块/JSON 残留与多余空白。"""
    t = (text or "").strip()
    t = re.sub(r"```[a-zA-Z]*\n?", "", t)
    t = t.replace("```", "").strip()
    # 若模型整段塌缩成 JSON，则尝试抽取 appreciation/translation 作为回复
    if t.startswith("{") and t.endswith("}"):
        j = extract_json(t)
        if j:
            for k in ("appreciation", "translation", "emotion"):
                if j.get(k):
                    return str(j[k]).strip()
    return t


# ----------------------------------------------------------------------------
# 生成
# ----------------------------------------------------------------------------
def generate(messages: List[Dict[str, str]], max_new_tokens: int,
             temperature: float, top_p: float = 0.9,
             repetition_penalty: float = 1.05) -> Dict[str, Any]:
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    with GEN_LOCK:
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=temperature > 0,
                repetition_penalty=repetition_penalty,
                pad_token_id=tokenizer.pad_token_id,
            )
        dt = time.perf_counter() - t0
    n_new = out.shape[1] - inputs.input_ids.shape[1]
    raw = tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return {"raw": raw, "elapsed_ms": int(dt * 1000), "new_tokens": int(n_new)}


# ----------------------------------------------------------------------------
# API
# ----------------------------------------------------------------------------
class Msg(BaseModel):
    role: str          # "user" | "assistant"
    content: str


class ChatRequest(BaseModel):
    query: str
    mode: str = "auto"                       # auto | roleplay | analysis
    role: Optional[Dict[str, Any]] = None    # {id,name,description,greeting}
    history: List[Msg] = []                  # 既往多轮（不含本次 query）
    max_new_tokens: Optional[int] = None
    temperature: Optional[float] = None
    max_history: int = 10                    # 最多携带的历史条数
    use_rag: Optional[bool] = None           # 是否启用 RAG（None=按模式默认）
    top_k: int = 3                           # RAG 召回的诗词数


app = FastAPI(title="PoemScape Student Model", version="1.0")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "base_model": "Qwen2.5-1.5B-Instruct",
        "adapter": "student-1.5B-poetry-lora",
        "device": str(model.device),
        "rag": {
            "enabled": ENABLE_RAG,
            "ready": _RAG["ready"],
            "chunks": len(_RAG["chunks"]) if _RAG["chunks"] else 0,
            "error": _RAG["error"],
        },
    }


@app.post("/v1/chat")
def chat(req: ChatRequest):
    query = (req.query or "").strip()
    if not query:
        return {"error": "query 不能为空"}

    role = req.role or {"id": "boy", "name": "书童", "description": "博闻强识，耐心解答"}
    rid = role.get("id", "boy")

    # ---- 选择模式 ----
    mode = req.mode or "auto"
    if mode == "auto":
        # 仅书童在出现明显解析意图时走结构化解析；扮演的诗人始终保持人设对话
        if rid == "boy" and detect_analysis_intent(query):
            mode = "analysis"
        else:
            mode = "roleplay"

    # ============ 解析模式 ============
    if mode == "analysis":
        # RAG：解析模式默认启用，检索真实诗词资料接地
        use_rag = req.use_rag if req.use_rag is not None else True
        context = retrieve_context(query, top_poems=req.top_k) if use_rag else ""
        messages = [
            {"role": "system", "content": "你是一位严谨的古典诗词教学助手，只输出合法 JSON。"},
            {"role": "user", "content": build_analysis_prompt(query, context)},
        ]
        g = generate(
            messages,
            max_new_tokens=req.max_new_tokens or 768,
            temperature=req.temperature if req.temperature is not None else 0.2,
        )
        parsed = normalize_analysis(extract_json(g["raw"]))
        json_ok = any(parsed.get(f) for f in REQUIRED_FIELDS[1:])
        if not json_ok:
            # 解析失败兜底：退回角色扮演式回答
            return _roleplay(query, role, req)
        reply = analysis_to_reply(parsed)
        return {
            "reply": reply,
            "mode": "analysis",
            "structured": parsed,
            "rag_used": bool(context),
            "stats": {k: g[k] for k in ("elapsed_ms", "new_tokens")},
        }

    # ============ 角色扮演模式 ============
    return _roleplay(query, role, req)


def _roleplay(query: str, role: Dict[str, Any], req: ChatRequest):
    system = build_roleplay_system(role)
    # 角色扮演 RAG：默认关闭以保持聊天自然；可经环境变量或请求显式开启
    use_rag = req.use_rag if req.use_rag is not None else RAG_FOR_ROLEPLAY
    if use_rag:
        ctx = retrieve_context(query, top_poems=req.top_k)
        if ctx:
            system += (
                "\n\n以下是可供参考的诗词资料，若有助于回答可据此确保引用准确，"
                "但务必保持人设、自然口语，不要照搬原文格式：\n" + ctx
            )
    messages = [{"role": "system", "content": system}]
    # 携带最近 N 条历史
    hist = req.history[-req.max_history:] if req.history else []
    for m in hist:
        r = "assistant" if m.role in ("ai", "assistant") else "user"
        if (m.content or "").strip():
            messages.append({"role": r, "content": m.content})
    messages.append({"role": "user", "content": query})

    g = generate(
        messages,
        max_new_tokens=req.max_new_tokens or 512,
        temperature=req.temperature if req.temperature is not None else 0.7,
    )
    reply = clean_roleplay(g["raw"])
    return {
        "reply": reply,
        "mode": "roleplay",
        "structured": None,
        "stats": {k: g[k] for k in ("elapsed_ms", "new_tokens")},
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
