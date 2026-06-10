# -*- coding: utf-8 -*-
"""端到端测试：模拟小程序调用本地 Flask /api/chat。"""
import json, time, requests

BASE = "http://127.0.0.1:5000"
out = {}

# 1. 新建会话（书童）
r = requests.post(f"{BASE}/api/sessions", json={"roleId": "boy"}).json()
sid_boy = r["id"]
out["new_session_boy"] = r

# 2. 书童普通对话
r = requests.post(f"{BASE}/api/chat", json={
    "session_id": sid_boy, "role_id": "boy", "content": "你好呀，你能做什么？"
}).json()
out["boy_turn1"] = r

# 3. 书童诗词解析（应触发 analysis 模式 + payload）
r = requests.post(f"{BASE}/api/chat", json={
    "session_id": sid_boy, "role_id": "boy", "content": "帮我赏析一下李白的《静夜思》"
}).json()
out["boy_analysis"] = r

# 4. 新建会话（李白）多轮历史记忆
r = requests.post(f"{BASE}/api/sessions", json={"roleId": "libai"}).json()
sid_li = r["id"]
out["new_session_libai"] = r

requests.post(f"{BASE}/api/chat", json={
    "session_id": sid_li, "role_id": "libai", "content": "太白先生，我叫小冯，幸会！"
}).json()
r = requests.post(f"{BASE}/api/chat", json={
    "session_id": sid_li, "role_id": "libai", "content": "你还记得我叫什么名字吗？"
}).json()
out["libai_memory"] = r

# 5. 读取历史记录接口，确认落库
r = requests.get(f"{BASE}/api/messages", params={"session_id": sid_boy}).json()
out["messages_boy"] = r

with open("_e2e_result.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("E2E OK")
