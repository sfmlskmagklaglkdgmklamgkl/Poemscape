# -*- coding: utf-8 -*-
"""完整功能测试：连通性 + 各接口输入输出。结果写入 _full_test_result.json。"""
import json
import requests

BASE = "http://127.0.0.1:5000"
R = {}


def post(path, body):
    return requests.post(f"{BASE}{path}", json=body, timeout=130).json()


def get(path, params=None):
    return requests.get(f"{BASE}{path}", params=params, timeout=30).json()


# ============ 0. 连通性：模型服务 health（经 SSH 隧道）============
import student_model
R["0_model_health"] = student_model.health()

# ============ 1. 角色列表 ============
R["1_roles"] = get("/api/roles")

# ============ 2. 新建会话（书童 / 李白）============
s_boy = post("/api/sessions", {"roleId": "boy"})
s_li = post("/api/sessions", {"roleId": "libai"})
R["2_new_session_boy"] = s_boy
R["2_new_session_libai"] = s_li
sid_boy, sid_li = s_boy["id"], s_li["id"]

# ============ 3. 对话：书童普通问候（roleplay）============
R["3_boy_greeting"] = {
    "input": {"session_id": sid_boy, "role_id": "boy", "content": "你好，你是谁？能帮我做什么？"},
    "output": post("/api/chat", {"session_id": sid_boy, "role_id": "boy", "content": "你好，你是谁？能帮我做什么？"}),
}

# ============ 4. 对话：书童诗词解析（analysis + RAG）============
q = "帮我赏析一下杜甫的《春望》"
R["4_boy_analysis_rag"] = {"input": {"content": q}, "output": post("/api/chat", {"session_id": sid_boy, "role_id": "boy", "content": q})}

# ============ 5. 角色扮演：李白 ============
q = "太白先生，给我讲讲你为何如此爱酒？"
R["5_libai_roleplay"] = {"input": {"content": q}, "output": post("/api/chat", {"session_id": sid_li, "role_id": "libai", "content": q})}

# ============ 6. 多轮记忆：李白记住名字 ============
post("/api/chat", {"session_id": sid_li, "role_id": "libai", "content": "对了，我姓冯，单名一个昊字。"})
q = "你还记得我姓什么吗？"
R["6_libai_memory"] = {"input": {"content": q, "前置": "先告知姓冯名昊"}, "output": post("/api/chat", {"session_id": sid_li, "role_id": "libai", "content": q})}

# ============ 7. 飞花令多轮 ============
s_li2 = post("/api/sessions", {"roleId": "libai"})
sid_li2 = s_li2["id"]
post("/api/chat", {"session_id": sid_li2, "role_id": "libai", "content": "我们来玩飞花令，以『花』字为令，你先来。"})
q = "感时花溅泪，恨别鸟惊心。"
R["7_feihualing"] = {"input": {"content": q}, "output": post("/api/chat", {"session_id": sid_li2, "role_id": "libai", "content": q})}

# ============ 8. 李清照 / 苏轼 人设 ============
s_lqz = post("/api/sessions", {"roleId": "liqingzhao"})
s_ss = post("/api/sessions", {"roleId": "sushi"})
R["8_liqingzhao"] = {"input": {"content": "你最近在愁些什么？"}, "output": post("/api/chat", {"session_id": s_lqz["id"], "role_id": "liqingzhao", "content": "你最近在愁些什么？"})}
R["8_sushi"] = {"input": {"content": "东坡先生，听说你很会做菜？"}, "output": post("/api/chat", {"session_id": s_ss["id"], "role_id": "sushi", "content": "东坡先生，听说你很会做菜？"})}

# ============ 9. 历史记录读回（含解析 payload）============
R["9_messages_boy"] = get("/api/messages", {"session_id": sid_boy})

# ============ 10. 会话列表 ============
R["10_sessions_list"] = get("/api/sessions")

# ============ 11. 删除会话 ============
R["11_delete_session"] = {"input": {"id": s_ss["id"]}, "output": requests.delete(f"{BASE}/api/sessions/{s_ss['id']}").json()}

# ============ 12. 非对话接口连通性抽查 ============
try:
    d = get("/api/data", {"category": "shi"})
    R["12_api_data"] = {"authors_count": len(d.get("authors", [])), "poems_count": len(d.get("poems", []))}
except Exception as e:
    R["12_api_data"] = {"error": str(e)}

with open("_full_test_result.json", "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=2)
print("FULL TEST DONE")
