# -*- coding: utf-8 -*-
"""
PoemScape 学生模型客户端

职责：
  1. 维持一条到 AutoDL 的 SSH 端口转发隧道（本地 127.0.0.1:LOCAL_PORT -> 远端模型服务）。
     —— 这样本地后端 behind.py 只需访问 http://127.0.0.1:LOCAL_PORT 即可调用部署在
        AutoDL 上的学生模型，无需公网暴露端口。
  2. 提供 chat() 客户端函数，封装请求/超时/降级。

隧道在第一次调用时按需启动，断开后自动重连。

依赖：paramiko、requests（均已在环境中）。
"""
from __future__ import annotations

import os
import select
import socket
import threading
import time
import warnings
from socketserver import BaseRequestHandler, ThreadingTCPServer
from typing import Any, Dict, List, Optional

warnings.filterwarnings("ignore")
import paramiko
import requests
from dotenv import load_dotenv
from autodl_config import get_ssh_config

# ----------------------------------------------------------------------------
# 配置（与 AutoDL 实例一致；如实例重置导致端口/密码变化，改这里）
# ----------------------------------------------------------------------------
load_dotenv()

SSH_HOST, SSH_PORT, SSH_USER, SSH_PWD = get_ssh_config()

REMOTE_HOST = os.getenv("AUTODL_MODEL_HOST", "127.0.0.1")
REMOTE_PORT = int(os.getenv("AUTODL_MODEL_PORT", "8000"))
LOCAL_PORT = int(os.getenv("LOCAL_MODEL_PORT", "18000"))
API_BASE = f"http://127.0.0.1:{LOCAL_PORT}"

REQUEST_TIMEOUT = int(os.getenv("MODEL_REQUEST_TIMEOUT", "120"))

# ----------------------------------------------------------------------------
# SSH 隧道
# ----------------------------------------------------------------------------
_tunnel_lock = threading.Lock()
_transport: Optional[paramiko.Transport] = None
_server: Optional[ThreadingTCPServer] = None
_server_thread: Optional[threading.Thread] = None


class _ForwardHandler(BaseRequestHandler):
    def handle(self):
        try:
            chan = self.server.ssh_transport.open_channel(
                "direct-tcpip",
                (REMOTE_HOST, REMOTE_PORT),
                self.request.getpeername(),
            )
        except Exception:
            return
        if chan is None:
            return
        try:
            while True:
                r, _, _ = select.select([self.request, chan], [], [], 5)
                if self.request in r:
                    data = self.request.recv(4096)
                    if not data:
                        break
                    chan.sendall(data)
                if chan in r:
                    data = chan.recv(4096)
                    if not data:
                        break
                    self.request.sendall(data)
        except Exception:
            pass
        finally:
            try:
                chan.close()
            except Exception:
                pass
            try:
                self.request.close()
            except Exception:
                pass


def _transport_alive() -> bool:
    return _transport is not None and _transport.is_active()


def _start_tunnel():
    """（重新）建立 SSH 隧道与本地转发监听。"""
    global _transport, _server, _server_thread

    if not SSH_HOST or not SSH_PWD:
        raise RuntimeError(
            "Missing AutoDL credentials. Copy .env.example to .env and fill it in."
        )

    # 关闭旧的
    try:
        if _server is not None:
            _server.shutdown()
            _server.server_close()
    except Exception:
        pass
    _server = None
    try:
        if _transport is not None:
            _transport.close()
    except Exception:
        pass
    _transport = None

    # 建立 SSH transport
    sock = socket.create_connection((SSH_HOST, SSH_PORT), timeout=30)
    t = paramiko.Transport(sock)
    t.banner_timeout = 30
    t.start_client(timeout=30)
    t.auth_password(SSH_USER, SSH_PWD)
    t.set_keepalive(30)
    _transport = t

    # 本地转发服务器
    class _Server(ThreadingTCPServer):
        daemon_threads = True
        allow_reuse_address = True

    srv = _Server(("127.0.0.1", LOCAL_PORT), _ForwardHandler)
    srv.ssh_transport = t
    _server = srv
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    _server_thread = th


def ensure_tunnel():
    """确保隧道可用；不可用则（重）建。线程安全。"""
    with _tunnel_lock:
        if _transport_alive() and _server is not None:
            return
        last = None
        for i in range(3):
            try:
                _start_tunnel()
                time.sleep(0.5)
                return
            except Exception as e:
                last = e
                time.sleep(1 + i)
        raise RuntimeError(f"无法建立到 AutoDL 的 SSH 隧道: {last}")


def health() -> Dict[str, Any]:
    ensure_tunnel()
    return requests.get(f"{API_BASE}/health", timeout=10).json()


# ----------------------------------------------------------------------------
# 对话客户端
# ----------------------------------------------------------------------------
def chat(
    query: str,
    role: Optional[Dict[str, Any]] = None,
    history: Optional[List[Dict[str, str]]] = None,
    mode: str = "auto",
    max_new_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
) -> Dict[str, Any]:
    """
    调用学生模型对话。

    参数:
        query   : 本次用户输入
        role    : {"id","name","description","greeting"} 角色信息
        history : [{"role":"user"/"ai"/"assistant","content":...}, ...] 既往多轮
        mode    : "auto" | "roleplay" | "analysis"

    返回:
        {
          "reply": str,                 # 给用户展示的文本
          "mode": "roleplay"|"analysis",
          "structured": dict | None,    # 解析模式下的 6 字段结构，可存入 payload
          "stats": {...}
        }
    """
    payload = {
        "query": query,
        "mode": mode,
        "role": role or {"id": "boy", "name": "书童", "description": "博闻强识，耐心解答"},
        "history": history or [],
    }
    if max_new_tokens is not None:
        payload["max_new_tokens"] = max_new_tokens
    if temperature is not None:
        payload["temperature"] = temperature

    last_err = None
    for attempt in range(2):  # 隧道可能刚断，重连后再试一次
        try:
            ensure_tunnel()
            resp = requests.post(
                f"{API_BASE}/v1/chat", json=payload, timeout=REQUEST_TIMEOUT
            )
            resp.raise_for_status()
            data = resp.json()
            if "error" in data:
                raise RuntimeError(data["error"])
            return data
        except Exception as e:
            last_err = e
            # 触发重连
            global _transport
            try:
                if _transport:
                    _transport.close()
            except Exception:
                pass
            _transport = None
            time.sleep(1)

    raise RuntimeError(f"学生模型调用失败: {last_err}")


if __name__ == "__main__":
    import json
    print("health:", json.dumps(health(), ensure_ascii=False))
    r = chat("你好，你是谁？", role={"id": "boy", "name": "书童", "description": "博闻强识"})
    print(json.dumps(r, ensure_ascii=False, indent=2))
