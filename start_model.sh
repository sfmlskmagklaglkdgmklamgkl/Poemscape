#!/bin/bash
# PoemScape 学生模型服务一键(重)启动脚本
# 用法: bash /root/autodl-tmp/project_root/start_model.sh
set -u
ROOT=/root/autodl-tmp/project_root
PY=/root/miniconda3/bin/python
LOG=$ROOT/serve.log
PORT=8000

cd "$ROOT" || exit 1

# 已在运行则直接退出（用端口判断，避免误杀）
if curl -s -m 3 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
  echo "[start_model] service already running on :${PORT}"
  curl -s -m 3 "http://127.0.0.1:${PORT}/health"; echo
  exit 0
fi

echo "[start_model] launching serve_student.py ..."
setsid "$PY" "$ROOT/serve_student.py" > "$LOG" 2>&1 </dev/null &
echo "[start_model] pid started, waiting for model load ..."

# 等待最多 180s 直到 /health ok（模型加载较慢）
for i in $(seq 1 90); do
  sleep 2
  if curl -s -m 3 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "[start_model] service is UP after ~$((i*2))s"
    curl -s -m 3 "http://127.0.0.1:${PORT}/health"; echo
    echo "--- last log lines ---"
    tail -n 8 "$LOG"
    exit 0
  fi
done

echo "[start_model] TIMEOUT waiting for service. last log:"
tail -n 40 "$LOG"
exit 1
