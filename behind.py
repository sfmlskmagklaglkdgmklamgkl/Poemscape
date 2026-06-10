from flask import Flask, request, jsonify
from flask_cors import CORS
import mysql.connector
from datetime import date, datetime
import json
import time
import os
import requests
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
# 允许跨域，因为UniApp前端运行在不同端口或真机上
CORS(app)

# 数据库配置 (请根据实际情况修改)
db_config = {
    'host': os.getenv('MYSQL_HOST', 'localhost'),
    'port': int(os.getenv('MYSQL_PORT', '3306')),
    'user': os.getenv('MYSQL_USER', 'root'),
    'password': os.getenv('MYSQL_PASSWORD', ''),
    'database': os.getenv('MYSQL_DATABASE', 'poemscape')
}


# ==========================================
# 工具函数
# ==========================================

def get_db_connection():
    """获取数据库连接"""
    return mysql.connector.connect(**db_config)


def call_llm_api_mock(system_prompt, user_input):
    """
    [模拟函数] 模拟大模型回复
    如果你接入了真实的 API，这个函数可以替换或删除
    """
    time.sleep(0.8)  # 模拟网络延迟，让前端有"思考中"的效果

    # 简单的关键词匹配逻辑，模拟不同回复
    if "酒" in user_input:
        return "金樽清酒斗十千，玉盘珍羞直万钱。客官，再来一杯如何？"
    elif "诗" in user_input:
        return "笔落惊风雨，诗成泣鬼神。既然客官有雅兴，小生便献丑了。"
    elif "月" in user_input:
        return "举杯邀明月，对影成三人。今夜月色正好，岂可无诗？"
    else:
        # 默认回复
        return f"关于“{user_input}”，这确实是个有趣的话题。{system_prompt}"


# ==============================================================================
#  模块 1: 首页功能
#  功能：获取推荐数据、切换收藏状态
# ==============================================================================

@app.route('/api/data', methods=['GET'])
def get_data():
    """
    获取首页数据接口
    参数:  category (url参数, 默认 'shi') - 分类:  shi, ci, qu
    """
    category = request.args.get('category', 'shi')

    conn = get_db_connection()
    try:
        with conn.cursor(dictionary=True) as cursor:
            # 1. 获取该分类下的所有作者
            cursor.execute("SELECT name, dynasty, avatar FROM authors WHERE category = %s", (category,))
            authors = cursor.fetchall()

            # 2. 获取该分类下的所有诗词 (按ID顺序)
            cursor.execute("""
                SELECT id, category, tags, title, dynasty, author, content, bg_char, is_bookmarked 
                FROM poems 
                WHERE category = %s 
                ORDER BY id ASC
            """, (category,))
            poems = cursor.fetchall()

            # --- 数据清洗与格式转换 ---
            for poem in poems:
                # 数据库中的 content 是 JSON 字符串，需要转为 Python 列表
                if poem['content']:
                    try:
                        poem['content'] = json.loads(poem['content'])
                    except:
                        poem['content'] = []

                # tags 字符串 "边塞,怀古" -> 列表 ['边塞', '怀古']
                if poem['tags']:
                    poem['tags'] = poem['tags'].split(',')
                else:
                    poem['tags'] = []

                # is_bookmarked 数字 0/1 -> 布尔值 False/True
                poem['is_bookmarked'] = bool(poem['is_bookmarked'])

            return jsonify({
                'authors': authors,
                'poems': poems
            })
    except Exception as e:
        print(f"Error in get_data: {e}")
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()


@app.route('/api/bookmark', methods=['POST'])
def toggle_bookmark():
    """
    切换收藏状态接口
    参数: id (json body) - 诗词的 ID
    """
    data = request.json
    poem_id = data.get('id')

    conn = get_db_connection()
    try:
        with conn.cursor(dictionary=True) as cursor:
            # 在 True(1) 和 False(0) 之间切换状态
            sql = "UPDATE poems SET is_bookmarked = NOT is_bookmarked WHERE id = %s"
            cursor.execute(sql, (poem_id,))
            conn.commit()

            # 获取更新后的状态返回给前端
            cursor.execute("SELECT is_bookmarked FROM poems WHERE id = %s", (poem_id,))
            result = cursor.fetchone()
            new_status = bool(result['is_bookmarked'])

            return jsonify({'success': True, 'is_bookmarked': new_status})
    except Exception as e:
        print(f"Error in toggle_bookmark: {e}")
        return jsonify({'success': False}), 500
    finally:
        conn.close()


# ==============================================================================
#  模块 2: 搜索功能
#  功能：根据关键词搜索作者和诗词
# ==============================================================================

@app.route('/api/search', methods=['GET'])
def search():
    """
    搜索接口
    参数: q (url参数) - 搜索关键词
    """
    keyword = request.args.get('q', '').strip()
    if not keyword:
        return jsonify({'authors': [], 'poems': []})

    conn = get_db_connection()
    try:
        with conn.cursor(dictionary=True) as cursor:
            search_pattern = f"%{keyword}%"

            # 1. 查询作者 (匹配名字 或 朝代)
            sql_author = """
                SELECT id, name, dynasty, avatar, category 
                FROM authors 
                WHERE name LIKE %s OR dynasty LIKE %s
            """
            cursor.execute(sql_author, (search_pattern, search_pattern))
            authors = cursor.fetchall()

            # 为作者添加前端展示用的 desc 字段 (动态生成)
            for author in authors:
                author['desc'] = f"【{author['dynasty']}】著名{author['category']}人，作品流传千古。"

            # 2. 查询诗词 (匹配标题 或 作者 或 内容)
            sql_poem = """
                SELECT id, category, tags, title, dynasty, author, content, bg_char 
                FROM poems 
                WHERE title LIKE %s OR author LIKE %s OR content LIKE %s
            """
            cursor.execute(sql_poem, (search_pattern, search_pattern, search_pattern))
            poems = cursor.fetchall()

            # --- 数据清洗 ---
            for poem in poems:
                if poem['tags']:
                    poem['tags'] = poem['tags'].split(',')
                else:
                    poem['tags'] = []

                if isinstance(poem['content'], str):
                    try:
                        poem['content'] = json.loads(poem['content'])
                    except:
                        poem['content'] = []

            return jsonify({
                'authors': authors,
                'poems': poems
            })
    finally:
        conn.close()


# ==============================================================================
#  模块 3: AI 对话功能
#  功能：角色列表、会话管理、消息历史、大模型调用
# ==============================================================================

# ------------------------------------------------------------------
# 学生模型集成（替换原 Dify）
# 模型部署在 AutoDL 上（Qwen2.5-1.5B + 蒸馏 LoRA），由 student_model.py
# 通过 SSH 隧道访问。支持「角色扮演」与「诗词解析」双模式，并自带多轮历史。
# ------------------------------------------------------------------
import student_model

# 调用学生模型时携带的最大历史条数（user + ai 合计）
MAX_HISTORY_MESSAGES = 10


def fetch_role(cursor, role_id):
    """从 ai_roles 读取角色人设，供模型构造系统提示；缺失时兜底为书童。"""
    try:
        cursor.execute(
            "SELECT id, name, description, greeting FROM ai_roles WHERE id = %s",
            (role_id,),
        )
        row = cursor.fetchone()
        if row:
            return row
    except Exception as e:
        print(f"fetch_role error: {e}")
    return {"id": role_id, "name": "书童", "description": "博闻强识，耐心解答", "greeting": ""}


def fetch_history(cursor, session_id, limit=MAX_HISTORY_MESSAGES):
    """读取该会话最近的多轮消息，转成模型所需格式（按时间正序）。"""
    cursor.execute(
        "SELECT role, content FROM chat_messages "
        "WHERE session_id = %s ORDER BY id DESC LIMIT %s",
        (session_id, limit),
    )
    rows = cursor.fetchall()
    rows.reverse()  # DESC 取最近若干条后，反转为时间正序
    history = []
    for r in rows:
        content = (r.get("content") or "").strip()
        if not content:
            continue
        history.append({
            "role": "assistant" if r["role"] == "ai" else "user",
            "content": content,
        })
    return history


def call_student_chat(query, role, history):
    """调用学生模型，返回 (reply_text, structured_or_None)。

    structured 仅在「诗词解析」模式下非空，是规范化后的 6 字段字典，
    可写入 chat_messages.payload 供前端做卡片渲染。
    """
    result = student_model.chat(query=query, role=role, history=history, mode="auto")
    reply = (result.get("reply") or "").strip()
    structured = result.get("structured")
    if not reply:
        raise RuntimeError(f"学生模型返回空回复: {result}")
    return reply, structured



# ==============================================================================

@app.route('/api/roles', methods=['GET'])
def get_roles():
    """获取所有 AI 角色配置"""
    conn = get_db_connection()
    try:
        with conn.cursor(dictionary=True) as cursor:
            cursor.execute("SELECT * FROM ai_roles")
            roles = cursor.fetchall()
            # 将 suggestions 字段从 JSON 字符串转为列表
            for r in roles:
                if r['suggestions']:
                    r['suggestions'] = json.loads(r['suggestions'])
            return jsonify(roles)
    finally:
        conn.close()


@app.route('/api/sessions', methods=['GET'])
def get_sessions():
    """获取会话列表 (按更新时间倒序)"""
    conn = get_db_connection()
    try:
        with conn.cursor(dictionary=True) as cursor:
            sql = """
                SELECT s.id, s.title, s.role_id, s.updated_at, r.name as role_name 
                FROM chat_sessions s
                LEFT JOIN ai_roles r ON s.role_id = r.id
                ORDER BY s.updated_at DESC
            """
            cursor.execute(sql)
            sessions = cursor.fetchall()
            # 简单格式化时间
            for s in sessions:
                s['date'] = s['updated_at'].strftime("%m-%d %H:%M")
            return jsonify(sessions)
    finally:
        conn.close()


@app.route('/api/sessions', methods=['POST'])
def create_session():
    """创建新会话"""
    data = request.json
    role_id = data.get('roleId', 'boy')

    conn = get_db_connection()
    try:
        with conn.cursor(dictionary=True) as cursor:
            # 1. 创建会话记录
            cursor.execute("INSERT INTO chat_sessions (role_id, title) VALUES (%s, %s)", (role_id, '新对话'))
            conn.commit()
            session_id = cursor.lastrowid

            # 2. 获取角色开场白
            cursor.execute("SELECT greeting FROM ai_roles WHERE id = %s", (role_id,))
            role = cursor.fetchone()
            greeting = role['greeting'] if role else "你好"

            # 3. 自动写入第一条 AI 开场白消息
            cursor.execute("INSERT INTO chat_messages (session_id, role, content) VALUES (%s, 'ai', %s)",
                           (session_id, greeting))
            conn.commit()

            return jsonify({'id': session_id, 'title': '新对话', 'roleId': role_id, 'greeting': greeting})
    finally:
        conn.close()


@app.route('/api/sessions/<int:session_id>', methods=['DELETE'])
def delete_session(session_id):
    """删除指定会话"""
    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute("DELETE FROM chat_sessions WHERE id = %s", (session_id,))
            conn.commit()
            return jsonify({'success': True})
    finally:
        conn.close()


@app.route('/api/messages', methods=['GET'])
def get_messages():
    """获取指定会话的历史消息"""
    session_id = request.args.get('session_id')
    conn = get_db_connection()
    try:
        with conn.cursor(dictionary=True) as cursor:
            cursor.execute("SELECT * FROM chat_messages WHERE session_id = %s ORDER BY id ASC", (session_id,))
            messages = cursor.fetchall()
            # 如果有 payload (如卡片数据)，解析 JSON
            for msg in messages:
                if msg['payload']:
                    msg['payload'] = json.loads(msg['payload'])
            return jsonify(messages)
    finally:
        conn.close()


@app.route('/api/chat', methods=['POST'])
def chat_process():
    """
    核心聊天接口:
    接收用户消息 -> 确保 session 存在 -> 调用 Dify Workflow -> 返回 AI 回复
    """
    data = request.json or {}
    session_id = data.get('session_id')
    user_text = data.get('content')
    role_id = data.get('role_id') or 'boy'  # 兜底角色

    if not user_text:
        return jsonify({'error': 'content 不能为空'}), 400

    # ---------- ① session_id 类型兜底 ----------
    try:
        session_id = int(session_id)
    except (TypeError, ValueError):
        session_id = None

    conn = get_db_connection()
    try:
        with conn.cursor(dictionary=True) as cursor:

            # ---------- ② 确保 session 一定存在 ----------
            dify_conversation_id = None

            if session_id:
                cursor.execute(
                    "SELECT id, dify_conversation_id FROM chat_sessions WHERE id = %s",
                    (session_id,)
                )
                session_row = cursor.fetchone()
            else:
                session_row = None

            # 如果 session 不存在，则自动创建
            if not session_row:
                cursor.execute(
                    "INSERT INTO chat_sessions (role_id, title) VALUES (%s, %s)",
                    (role_id, '新对话')
                )
                conn.commit()
                session_id = cursor.lastrowid
                dify_conversation_id = None
            else:
                dify_conversation_id = session_row.get('dify_conversation_id')

            # ---------- ③ 读取角色人设 + 历史（必须在写入本轮用户消息之前） ----------
            role = fetch_role(cursor, role_id)
            history = fetch_history(cursor, session_id)

            # ---------- ④ 保存用户消息（此时 session_id 一定合法） ----------
            cursor.execute(
                "INSERT INTO chat_messages (session_id, role, content) VALUES (%s, 'user', %s)",
                (session_id, user_text)
            )

            # 更新时间
            cursor.execute(
                "UPDATE chat_sessions SET updated_at = CURRENT_TIMESTAMP WHERE id = %s",
                (session_id,)
            )

            # ---------- ⑤ 调用学生模型（角色扮演 / 诗词解析，自带多轮记忆） ----------
            ai_reply_content, structured = call_student_chat(user_text, role, history)

            # ---------- ⑥ 保存 AI 回复（解析结果写入 payload，前端可做卡片渲染） ----------
            if structured:
                cursor.execute(
                    "INSERT INTO chat_messages (session_id, role, type, content, payload) "
                    "VALUES (%s, 'ai', 'analysis', %s, %s)",
                    (session_id, ai_reply_content, json.dumps(structured, ensure_ascii=False))
                )
            else:
                cursor.execute(
                    "INSERT INTO chat_messages (session_id, role, content) VALUES (%s, 'ai', %s)",
                    (session_id, ai_reply_content)
                )

            conn.commit()

            # 返回 session_id（前端可选择是否使用）
            return jsonify({
                'reply': ai_reply_content,
                'session_id': session_id,
                'mode': 'analysis' if structured else 'roleplay',
                'structured': structured
            })

    except Exception as e:
        print(f"Chat Error: {e}")
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()



# ==============================================================================
#  模块 4: 用户系统功能
#  功能：注册/登录、用户信息、签到、排行榜、成就
# ==============================================================================

@app.route('/api/login', methods=['POST'])
def login():
    """用户注册/登录"""
    data = request.json
    username = data.get('username')
    password = data.get('password')  # 实际项目中请对比Hash

    conn = get_db_connection()
    try:
        with conn.cursor(dictionary=True) as cursor:
            # 简单的登录逻辑
            cursor.execute("SELECT * FROM users WHERE username = %s AND password_hash = %s", (username, password))
            user = cursor.fetchone()

            if not user:
                # 如果不存在则自动注册 (简化逻辑)
                cursor.execute("INSERT INTO users (username, password_hash, study_points) VALUES (%s, %s, 0)",
                               (username, password))
                conn.commit()
                user_id = cursor.lastrowid
                user = {'id': user_id, 'username': username, 'study_points': 0, 'avatar_url': 'default.png'}

            return jsonify({'code': 200, 'msg': '登录成功', 'data': user})
    finally:
        conn.close()


@app.route('/api/user_info/<int:user_id>', methods=['GET'])
def get_user_info(user_id):
    """获取用户详情 (包含排名)"""
    conn = get_db_connection()
    try:
        with conn.cursor(dictionary=True) as cursor:
            # 获取基本信息
            cursor.execute("SELECT id, username, study_points, avatar_url FROM users WHERE id = %s", (user_id,))
            user = cursor.fetchone()

            if not user:
                return jsonify({'code': 404, 'msg': '用户不存在'}), 404

            # 计算排名 (比我点数多的人数 + 1)
            cursor.execute("SELECT COUNT(*) as rank_num FROM users WHERE study_points > %s", (user['study_points'],))
            rank_data = cursor.fetchone()
            my_rank = rank_data['rank_num'] + 1

            # 检查今日是否签到
            today = date.today()
            cursor.execute("SELECT id FROM check_ins WHERE user_id = %s AND check_in_date = %s", (user_id, today))
            is_checked_in = cursor.fetchone() is not None

            user['rank'] = my_rank
            user['is_checked_in'] = is_checked_in

            return jsonify({'code': 200, 'data': user})
    finally:
        conn.close()


@app.route('/api/checkin', methods=['POST'])
def checkin():
    """每日签到"""
    data = request.json
    user_id = data.get('user_id')
    today = date.today()

    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            # 插入签到记录
            cursor.execute("INSERT INTO check_ins (user_id, check_in_date) VALUES (%s, %s)", (user_id, today))
            # 增加学习点数 (例如签到+10分)
            cursor.execute("UPDATE users SET study_points = study_points + 10 WHERE id = %s", (user_id,))
            conn.commit()
            return jsonify({'code': 200, 'msg': '签到成功，积分+10'})
    except mysql.connector.Error as err:
        return jsonify({'code': 400, 'msg': '今日已签到或错误'}), 400
    finally:
        conn.close()


@app.route('/api/leaderboard', methods=['GET'])
def get_leaderboard():
    """获取排行榜 (Top 10)"""
    conn = get_db_connection()
    try:
        with conn.cursor(dictionary=True) as cursor:
            cursor.execute("SELECT username, study_points, avatar_url FROM users ORDER BY study_points DESC LIMIT 10")
            leaders = cursor.fetchall()
            return jsonify({'code': 200, 'data': leaders})
    finally:
        conn.close()


@app.route('/api/achievements/<int:user_id>', methods=['GET'])
def get_achievements(user_id):
    """获取我的成就"""
    conn = get_db_connection()
    try:
        with conn.cursor(dictionary=True) as cursor:
            # 联表查询：查出所有成就，并标记该用户是否获得
            query = """
            SELECT a.*, 
                   CASE WHEN ua.id IS NOT NULL THEN 1 ELSE 0 END as is_unlocked
            FROM achievements a
            LEFT JOIN user_achievements ua ON a.id = ua.achievement_id AND ua.user_id = %s
            """
            cursor.execute(query, (user_id,))
            achievements = cursor.fetchall()
            return jsonify({'code': 200, 'data': achievements})
    finally:
        conn.close()


@app.route('/api/checkin/history', methods=['GET'])
def get_checkin_history():
    """获取签到历史"""
    user_id = request.args.get('user_id')
    month = request.args.get('month')  # 前端传入当前月份，如 '12'

    conn = get_db_connection()
    try:
        with conn.cursor(dictionary=True) as cursor:
            # 1. 获取该用户本月的所有签到日期
            query = """
                SELECT DAY(check_in_date) as day_num 
                FROM check_ins 
                WHERE user_id = %s AND MONTH(check_in_date) = %s
            """
            cursor.execute(query, (user_id, month))
            records = cursor.fetchall()

            # 转换为简单数组 [1, 5, 12, 13]
            dates = [row['day_num'] for row in records]

            # 2. 计算连续签到天数
            cursor.execute("SELECT COUNT(*) as total FROM check_ins WHERE user_id = %s", (user_id,))
            total_data = cursor.fetchone()
            streak = total_data['total']

            return jsonify({'code': 200, 'data': {'dates': dates, 'streak': streak}})
    finally:
        conn.close()


# ==============================================================================
#  模块 5: 学习计划功能
#  功能：获取/添加/修改/删除计划
# ==============================================================================
#
# @app.route('/api/plans', methods=['GET'])
# def get_plans():
#     """获取今日计划列表"""
#     user_id = request.args.get('user_id')
#     conn = get_db_connection()
#     try:
#         with conn.cursor(dictionary=True) as cursor:
#             # 获取该用户的所有计划 (按时间倒序)
#             query = "SELECT * FROM study_plans WHERE user_id = %s ORDER BY created_at DESC"
#             cursor.execute(query, (user_id,))
#             plans = cursor.fetchall()
#
#             # 格式化时间，处理 datetime 对象
#             for p in plans:
#                 if isinstance(p['created_at'], (date, datetime)):
#                     p['created_at'] = p['created_at'].strftime('%Y-%m-%d %H:%M:%S')
#
#             return jsonify({'code': 200, 'data': plans})
#     finally:
#         conn.close()
#
#
# @app.route('/api/plans', methods=['POST'])
# def add_plan():
#     """添加新计划"""
#     data = request.json
#     user_id = data.get('user_id')
#     title = data.get('title')
#
#     if not title:
#         return jsonify({'code': 400, 'msg': '内容不能为空'})
#
#     conn = get_db_connection()
#     try:
#         with conn.cursor() as cursor:
#             cursor.execute("INSERT INTO study_plans (user_id, title, is_completed) VALUES (%s, %s, 0)",
#                            (user_id, title))
#             conn.commit()
#             new_id = cursor.lastrowid
#             return jsonify({'code': 200, 'data': {'id': new_id}, 'msg': '添加成功'})
#     finally:
#         conn.close()
#
#
# @app.route('/api/plans/<int:plan_id>/toggle', methods=['POST'])
# def toggle_plan(plan_id):
#     """切换计划完成状态"""
#     conn = get_db_connection()
#     try:
#         with conn.cursor() as cursor:
#             # 先查询当前状态并取反
#             cursor.execute("UPDATE study_plans SET is_completed = NOT is_completed WHERE id = %s", (plan_id,))
#             conn.commit()
#             return jsonify({'code': 200, 'msg': '状态更新成功'})
#     finally:
#         conn.close()
#
#
# @app.route('/api/plans/<int:plan_id>', methods=['DELETE'])
# def delete_plan(plan_id):
#     """删除计划"""
#     conn = get_db_connection()
#     try:
#         with conn.cursor() as cursor:
#             cursor.execute("DELETE FROM study_plans WHERE id = %s", (plan_id,))
#             conn.commit()
#             return jsonify({'code': 200, 'msg': '删除成功'})
#     finally:
#         conn.close()
# --- 1. 获取任务列表 ---
@app.route('/api/plans', methods=['GET'])
def get_plans():
    """获取今日计划列表 (查 study_tasks 表)"""
    user_id = request.args.get('user_id')

    if not user_id:
        return jsonify({'code': 400, 'msg': '缺少 user_id 参数'})

    conn = get_db_connection()
    try:
        with conn.cursor(dictionary=True) as cursor:
            # 【修改点】表名改为 study_tasks
            query = "SELECT * FROM study_tasks WHERE user_id = %s ORDER BY created_at DESC"
            cursor.execute(query, (user_id,))
            tasks = cursor.fetchall()

            # 格式化时间，处理 datetime 对象
            for t in tasks:
                if isinstance(t['created_at'], (date, datetime)):
                    t['created_at'] = t['created_at'].strftime('%Y-%m-%d %H:%M:%S')

            return jsonify({'code': 200, 'data': tasks})
    except Exception as e:
        print(f"Error getting plans: {e}")
        return jsonify({'code': 500, 'msg': '服务器内部错误'})
    finally:
        conn.close()


# --- 2. 添加新任务 ---
@app.route('/api/plans', methods=['POST'])
def add_plan():
    """添加新计划 (存入 study_tasks 表)"""
    data = request.json
    user_id = data.get('user_id')
    title = data.get('title')

    if not title:
        return jsonify({'code': 400, 'msg': '内容不能为空'})
    if not user_id:
        return jsonify({'code': 400, 'msg': '用户未登录'})

    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            # 【修改点】表名改为 study_tasks，明确插入 user_id
            cursor.execute(
                "INSERT INTO study_tasks (user_id, title, is_completed) VALUES (%s, %s, 0)",
                (user_id, title)
            )
            conn.commit()
            new_id = cursor.lastrowid
            return jsonify({'code': 200, 'data': {'id': new_id}, 'msg': '添加成功'})
    except Exception as e:
        print(f"Error adding plan: {e}")
        conn.rollback()
        return jsonify({'code': 500, 'msg': str(e)})
    finally:
        conn.close()


# --- 3. 切换任务状态 ---
@app.route('/api/plans/<int:plan_id>/toggle', methods=['POST'])
def toggle_plan(plan_id):
    """切换计划完成状态"""
    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            # 【修改点】表名改为 study_tasks
            cursor.execute(
                "UPDATE study_tasks SET is_completed = NOT is_completed WHERE id = %s",
                (plan_id,)
            )
            conn.commit()
            return jsonify({'code': 200, 'msg': '状态更新成功'})
    except Exception as e:
        print(f"Error toggling plan: {e}")
        conn.rollback()
        return jsonify({'code': 500, 'msg': '操作失败'})
    finally:
        conn.close()


# --- 4. 删除任务 ---
@app.route('/api/plans/<int:plan_id>', methods=['DELETE'])
def delete_plan(plan_id):
    """删除计划"""
    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            # 【修改点】表名改为 study_tasks
            cursor.execute("DELETE FROM study_tasks WHERE id = %s", (plan_id,))
            conn.commit()
            return jsonify({'code': 200, 'msg': '删除成功'})
    except Exception as e:
        print(f"Error deleting plan: {e}")
        conn.rollback()
        return jsonify({'code': 500, 'msg': '删除失败'})
    finally:
        conn.close()

# ==============================================================================
#  模块 6: 仪表盘和学习功能
#  功能：首页仪表盘、学习进度、打卡、诗词搜索
# ==============================================================================

@app.route('/api/dashboard', methods=['GET'])
def get_dashboard():
    """获取首页仪表盘数据"""
    user_id = request.args.get('user_id', 1)
    conn = get_db_connection()
    try:
        with conn.cursor(dictionary=True) as cursor:
            # 1. 获取用户统计 (坚持天数)
            cursor.execute("SELECT streak_days FROM user_stats WHERE user_id = %s", (user_id,))
            stats = cursor.fetchone()

            # 2. 获取所有计划及其进度
            sql_plans = """
                SELECT 
                    sp.id, sp.title, sp.level, sp.icon_name, sp.color_hex, sp.total_count,
                    COUNT(up.poem_id) as progress,
                    (sp.total_count - COUNT(up.poem_id)) as remaining
                FROM study_plans sp
                LEFT JOIN user_progress up ON sp.id = up. plan_id AND up.user_id = %s AND up.status = 2
                GROUP BY sp.id
            """
            cursor.execute(sql_plans, (user_id,))
            plans = cursor.fetchall()

            # 3. 获取每日默写任务
            today = date.today()
            sql_daily = """
                SELECT dt.question_part, dt.answer_part, p.title, p.author
                FROM daily_tasks dt
                JOIN poems_lbz p ON dt.poem_id = p.id
                WHERE dt.date = %s
            """
            cursor.execute(sql_daily, (today,))
            daily_task = cursor.fetchone()

            # 构造每日任务是否完成的状态
            daily_completed = False
            if stats and stats.get('last_checkin_date') == today:
                daily_completed = True

            return jsonify({
                'code': 200,
                'data': {
                    'streak_days': stats['streak_days'] if stats else 0,
                    'plans': plans,
                    'daily_task': daily_task,
                    'daily_completed': daily_completed
                }
            })
    finally:
        conn.close()


@app.route('/api/study/start', methods=['GET'])
def start_study():
    """获取当前计划下，还未掌握的诗词"""
    plan_id = request.args.get('plan_id', 1)
    user_id = request.args.get('user_id', 1)

    conn = get_db_connection()
    try:
        with conn.cursor(dictionary=True) as cursor:
            sql = """
                SELECT p.id, p.title, p.author, p.dynasty, p.content
                FROM plan_poems pp
                JOIN poems_lbz p ON pp.poem_id = p.id
                LEFT JOIN user_progress up ON pp.poem_id = up.poem_id AND up.user_id = %s
                WHERE pp.plan_id = %s AND (up.status IS NULL OR up.status < 2)
                ORDER BY pp.order_index ASC
                LIMIT 5
            """
            cursor.execute(sql, (user_id, plan_id))
            poems = cursor.fetchall()

            # 处理content格式，如果数据库存的是字符串，前端需要数组
            for poem in poems:
                if isinstance(poem['content'], str):
                    poem['content'] = poem['content'].split('\n')

            return jsonify({'code': 200, 'data': poems})
    finally:
        conn.close()


@app.route('/api/study/complete', methods=['POST'])
def complete_study():
    """提交学习进度 (我已掌握)"""
    data = request.json
    user_id = data.get('user_id', 1)
    poem_id = data.get('poem_id')
    plan_id = data.get('plan_id')

    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            # 更新或插入进度记录
            sql = """
                INSERT INTO user_progress (user_id, plan_id, poem_id, status, last_study_time)
                VALUES (%s, %s, %s, 2, NOW())
                ON DUPLICATE KEY UPDATE status = 2, last_study_time = NOW()
            """
            cursor.execute(sql, (user_id, plan_id, poem_id))
            conn.commit()
            return jsonify({'code': 200, 'message': 'Progress updated'})
    finally:
        conn.close()


@app.route('/api/daily/checkin', methods=['POST'])
def daily_checkin():
    """每日打卡"""
    user_id = request.json.get('user_id', 1)
    today = date.today()

    conn = get_db_connection()
    try:
        with conn.cursor(dictionary=True) as cursor:
            # 检查今天是否已打卡
            cursor.execute("SELECT last_checkin_date FROM user_stats WHERE user_id = %s", (user_id,))
            stat = cursor.fetchone()

            if stat and stat['last_checkin_date'] != today:
                # 更新天数
                sql = "UPDATE user_stats SET streak_days = streak_days + 1, last_checkin_date = %s WHERE user_id = %s"
                cursor.execute(sql, (today, user_id))
                conn.commit()
                return jsonify({'code': 200, 'message': 'Checkin successful', 'new_streak': True})

            return jsonify({'code': 200, 'message': 'Already checked in', 'new_streak': False})
    finally:
        conn.close()


@app.route('/api/library/search', methods=['GET'])
def search_library():
    """搜索诗词：支持标题、作者、内容搜索"""
    keyword = request.args.get('keyword', '').strip()
    conn = get_db_connection()
    try:
        with conn.cursor(dictionary=True) as cursor:
            if keyword:
                sql = """
                    SELECT id, title, author, dynasty 
                    FROM poems_lbz 
                    WHERE title LIKE %s OR author LIKE %s OR content LIKE %s
                    LIMIT 50
                """
                param = f'%{keyword}%'
                cursor.execute(sql, (param, param, param))
            else:
                # 默认返回前20条，或者热门推荐
                sql = "SELECT id, title, author, dynasty FROM poems_lbz LIMIT 20"
                cursor.execute(sql)

            result = cursor.fetchall()
            return jsonify({'code': 200, 'data': result})
    finally:
        conn.close()


@app.route('/api/library/detail/<int:poem_id>', methods=['GET'])
def get_library_detail(poem_id):
    """获取单首诗的完整释义信息"""
    conn = get_db_connection()
    try:
        with conn.cursor(dictionary=True) as cursor:
            sql = """
                SELECT id, title, author, dynasty, content, translation, annotation, appreciation 
                FROM poems_lbz 
                WHERE id = %s
            """
            cursor.execute(sql, (poem_id,))
            result = cursor.fetchone()

            if result:
                # 格式化 content 为数组，方便前端渲染
                if isinstance(result['content'], str):
                    result['content'] = result['content'].split('\n')
                return jsonify({'code': 200, 'data': result})
            else:
                return jsonify({'code': 404, 'message': 'Poem not found'}), 404
    finally:
        conn.close()


# ==========================================
# 应用启动
# ==========================================

if __name__ == '__main__':
    app.run(
        host=os.getenv("BACKEND_HOST", "0.0.0.0"),
        port=int(os.getenv("BACKEND_PORT", "5000")),
        debug=os.getenv("FLASK_DEBUG", "0") == "1",
    )
