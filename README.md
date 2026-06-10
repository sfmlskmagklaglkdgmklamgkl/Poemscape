# Poemscape

Poemscape 是一个诗词学习系统，由 UniApp 小程序前端、本地 Flask/MySQL
后端，以及部署在 AutoDL 上的诗词大模型服务组成。

## 能否克隆后直接启动？

对于已经具备完整 AutoDL 模型环境的使用者，可以在克隆仓库、配置 `.env`、
准备 MySQL 数据库并打开 AutoDL 实例后，通过一条命令启动 AutoDL 模型服务和
本地 Flask 后端：

```bash
python start_system.py
```

但仅克隆本仓库并填写 `.env` **不足以在一台全新 AutoDL 实例上运行系统**。
GitHub 仓库不包含约 32 GB 的模型权重、数据集和 RAG 索引。新的 AutoDL 实例
需要先准备这些资源。

`start_system.py` 会自动完成：

1. 使用 `.env` 中的 SSH 信息连接 AutoDL。
2. 在 AutoDL 上运行 `start_model.sh`，启动模型服务。
3. 启动本地 Flask 后端。
4. 后端收到模型请求时，自动建立 SSH 隧道访问 AutoDL 模型服务。

它不会自动安装 MySQL、导入数据库，也不会自动打开小程序开发工具。

## 系统架构

```text
UniApp 小程序前端
        |
        | HTTP: 127.0.0.1:5000
        v
本地 Flask 后端  <---->  本地 MySQL
        |
        | SSH 隧道
        v
AutoDL FastAPI 模型服务
        |
        +---- Qwen2.5-1.5B-Instruct
        +---- Student LoRA
        +---- BGE + FAISS RAG
```

## 仓库结构

```text
Poemscape/
├── 前端代码/poem/          # UniApp 小程序源码
├── model-service/          # AutoDL 模型服务、训练脚本和文档
├── behind.py               # 本地 Flask 后端
├── student_model.py        # SSH 隧道与模型 API 客户端
├── start_system.py         # 启动 AutoDL 模型服务和本地后端
├── poemscape.sql           # MySQL 表结构和演示基础数据
├── requirements.txt        # 本地 Python 依赖
└── .env.example            # 环境变量模板，不含真实密码
```

## 前置条件

本地电脑需要：

- Python 3.10 或更高版本
- MySQL 8.x
- Git
- HBuilderX，或适合目标平台的小程序开发工具
- 能够通过 SSH 连接到 AutoDL

AutoDL 实例需要：

- 已开机，并且 SSH 登录信息有效
- NVIDIA GPU 和可用的 CUDA/PyTorch 环境
- `/root/miniconda3/bin/python`
- 完整的项目目录、模型、数据和 RAG 索引

## 快速启动：已有完整 AutoDL 环境

### 1. 克隆仓库

```bash
git clone https://github.com/sfmlskmagklaglkdgmklamgkl/Poemscape.git
cd Poemscape
```

### 2. 安装本地 Python 依赖

建议先创建虚拟环境。

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS/Linux：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. 创建并填写 `.env`

Windows PowerShell：

```powershell
Copy-Item .env.example .env
```

macOS/Linux：

```bash
cp .env.example .env
```

编辑 `.env`，至少填写以下内容：

```env
# 直接粘贴 AutoDL 控制台显示的 SSH 命令
AUTODL_SSH_COMMAND=ssh -p 12345 root@connect.example.seetacloud.com
AUTODL_SSH_PASSWORD=your_autodl_password
AUTODL_PROJECT_ROOT=/root/autodl-tmp/project_root

# 本地 MySQL
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=root
MYSQL_PASSWORD=your_mysql_password
MYSQL_DATABASE=poemscape
```

其余端口通常无需修改：

```env
AUTODL_MODEL_HOST=127.0.0.1
AUTODL_MODEL_PORT=8000
LOCAL_MODEL_PORT=18000
BACKEND_HOST=0.0.0.0
BACKEND_PORT=5000
FLASK_DEBUG=0
```

`.env` 已被 `.gitignore` 忽略。不要将它提交到 GitHub，也不要公开真实密码。

### 4. 创建并导入 MySQL 数据库

确保 MySQL 服务已经启动。

```sql
CREATE DATABASE poemscape
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_0900_ai_ci;
```

然后在项目根目录导入 SQL。

Windows PowerShell：

```powershell
mysql -u root -p poemscape < poemscape.sql
```

如果 PowerShell 不支持该重定向写法，可使用：

```powershell
cmd /c "mysql -u root -p poemscape < poemscape.sql"
```

macOS/Linux：

```bash
mysql -u root -p poemscape < poemscape.sql
```

输入的 MySQL 密码应与 `.env` 中的 `MYSQL_PASSWORD` 一致。

### 5. 打开 AutoDL 实例

在 AutoDL 控制台启动实例，并确认控制台显示的 SSH 地址、端口和密码与 `.env`
一致。AutoDL 每次更换实例或重置连接信息后，都可能需要更新 `.env`。

### 6. 启动模型服务和本地后端

在项目根目录运行：

```bash
python start_system.py
```

正常情况下会先看到 AutoDL 模型加载日志，随后本地 Flask 后端监听：

```text
http://127.0.0.1:5000
```

首次加载模型可能需要数分钟。请保持该终端窗口运行。

### 7. 启动小程序前端

使用 HBuilderX 打开：

```text
前端代码/poem/
```

然后运行到浏览器、模拟器或目标小程序平台。

前端当前默认请求：

```text
http://127.0.0.1:5000/api
```

在电脑浏览器或模拟器中运行时可以直接使用。使用手机真机调试时，手机中的
`127.0.0.1` 指向手机自身，必须将前端源码中的后端地址改为电脑局域网 IP，
例如：

```text
http://192.168.1.20:5000/api
```

同时确保手机和电脑处于同一局域网，并允许防火墙访问 TCP `5000` 端口。

## 验证系统是否启动成功

建议按顺序检查，能更快定位问题。

### 1. 验证 AutoDL SSH

复制 `.env` 中的 SSH 命令，在终端直接运行：

```bash
ssh -p 12345 root@connect.example.seetacloud.com
```

能够登录说明 SSH 地址、端口和密码有效。

### 2. 验证 AutoDL 模型服务

登录 AutoDL 后运行：

```bash
curl http://127.0.0.1:8000/health
```

正常响应中应包含：

```json
{"status":"ok"}
```

### 3. 验证本地数据库与后端

运行 `python start_system.py` 后，在另一个终端执行：

```bash
curl http://127.0.0.1:5000/api/roles
```

返回角色列表说明 Flask 和 MySQL 连接正常。

### 4. 验证完整模型链路

先创建一个会话：

```bash
curl -X POST http://127.0.0.1:5000/api/sessions \
  -H "Content-Type: application/json" \
  -d "{\"roleId\":\"boy\"}"
```

再使用返回的会话 ID 调用聊天接口：

```bash
curl -X POST http://127.0.0.1:5000/api/chat \
  -H "Content-Type: application/json" \
  -d "{\"session_id\":1,\"role_id\":\"boy\",\"content\":\"你好\"}"
```

能够返回模型回复，说明前端所依赖的完整链路已经可用。

## 全新 AutoDL 实例部署

本仓库只包含模型服务与训练代码，不包含模型权重、原始数据、处理后数据和
FAISS 索引。全新 AutoDL 实例必须自行准备以下结构：

```text
/root/autodl-tmp/project_root/
├── serve_student.py
├── start_model.sh
├── models/
│   ├── Qwen2.5-1.5B-Instruct/
│   ├── student-1.5B-poetry-lora/
│   └── bge-small-zh-v1.5/
└── data/
    └── index/
        ├── faiss.index
        └── chunks_meta.jsonl
```

将仓库中的 `model-service/serve_student.py` 和
`model-service/start_model.sh` 放到 `AUTODL_PROJECT_ROOT`。模型和数据资源需
从合法来源下载或通过 `model-service/scripts/` 重新生成。

模型服务依赖主要包括：

```bash
pip install -r model-service/requirements.txt
```

请根据 AutoDL 镜像的 CUDA 版本单独安装兼容的 `torch`，并根据需要安装
`faiss-gpu`。不要盲目覆盖 AutoDL 镜像中已经可用的 PyTorch/CUDA 环境。

模型权重、数据集和索引总量约 32 GB，不适合直接存入普通 GitHub 仓库。

## 常见问题

### `Unable to connect` 或 SSH 超时

- 确认 AutoDL 实例已经开机。
- 重新复制 AutoDL 控制台中的 SSH 命令和密码到 `.env`。
- 检查本地网络、代理或防火墙。
- AutoDL SSH 端口发生变化时，更新 `AUTODL_SSH_COMMAND`。

### `Missing AutoDL credentials`

项目根目录不存在 `.env`，或未填写 `AUTODL_SSH_COMMAND` /
`AUTODL_SSH_PASSWORD`。

### MySQL 连接失败

- 确认 MySQL 服务已启动。
- 确认已经创建并导入 `poemscape` 数据库。
- 核对 `.env` 中的 MySQL 地址、端口、用户名和密码。
- 确认 MySQL 用户有访问 `poemscape` 的权限。

### AutoDL 模型服务启动但模型请求失败

- 在 AutoDL 上检查 `/root/autodl-tmp/project_root/serve.log`。
- 确认模型与 LoRA 目录完整。
- 确认 `data/index/faiss.index` 和 `chunks_meta.jsonl` 存在。
- 使用 `curl http://127.0.0.1:8000/health` 检查服务状态。

### 手机真机无法请求本地后端

- 不要使用手机中的 `127.0.0.1`。
- 将前端后端地址改成电脑局域网 IP。
- 保证手机和电脑位于同一网络。
- 开放电脑防火墙的 TCP `5000` 端口。

## 安全说明

- 不要提交 `.env`。
- 不要把 AutoDL、MySQL 或其他服务密码写入源码。
- 不要上传模型权重、用户数据、聊天记录、数据库备份或签名文件。
- 密码曾被公开或发送到不受信任位置时，应立即更换。

## 更多模型文档

训练、蒸馏、评估、RAG 构建和实验说明位于：

```text
model-service/docs/
```
