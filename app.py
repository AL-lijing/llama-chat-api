import os
import logging
import time
import threading
import re
from queue import Queue
import psutil
from flask import Flask, request, jsonify, Response
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from llama_cpp import Llama
import gc
import hashlib
import json
import tiktoken
import bleach
import signal
import sys
import atexit
from datetime import datetime

# ============================================================
# 日志配置
# ============================================================
logging.basicConfig(
 level=logging.INFO,
 format='%(asctime)s %(levelname)s %(message)s',
 handlers=[
 logging.FileHandler('api.log'),
 logging.StreamHandler()
 ]
)
logger = logging.getLogger(__name__)

# ============================================================
# Flask 初始化
# ============================================================
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024 # 16MB 请求体限制
CORS(app)

limiter = Limiter(
 app,
 key_func=get_remote_address,
 default_limits=["100 per hour"]
)

# ============================================================
# 全局变量
# ============================================================
model_lock = threading.Lock()
request_queue = Queue(maxsize=5)
request_count = 0
_shutting_down = False
_cleanup_stop = threading.Event()

# ============================================================
# 工具函数
# ============================================================
def remove_from_queue():
 """从请求队列移除（全局函数，避免重复定义）"""
 try:
 request_queue.get_nowait()
 except:
 pass

# ============================================================
# 配置类
# ============================================================
class Config:
 def __init__(self):
 # 模型配置
 self.MODEL_PATH = os.getenv('MODEL_PATH', './models/llama-2-7b-chat.ggmlv3.q4_0.bin')
 self.MODEL_NAME = os.getenv('MODEL_NAME', os.path.basename(self.MODEL_PATH))
 self.MAX_GPU_LAYERS = int(os.getenv('MAX_GPU_LAYERS', 35))
 self.MAX_THREADS = int(os.getenv('MAX_THREADS', os.cpu_count()))

 # 上下文配置
 self.MAX_CONTEXT_LENGTH = int(os.getenv('MAX_CONTEXT_LENGTH', 32768))
 self.MAX_OUTPUT_TOKENS = int(os.getenv('MAX_OUTPUT_TOKENS', 1024))
 self.SESSION_TTL = int(os.getenv('SESSION_TTL', 3600))
 self.SUMMARY_THRESHOLD = float(os.getenv('SUMMARY_THRESHOLD', 0.6))

 # 性能配置
 self.INFERENCE_TIMEOUT = int(os.getenv('INFERENCE_TIMEOUT', 120))
 self.REQUEST_QUEUE_SIZE = int(os.getenv('REQUEST_QUEUE_SIZE', 10))

 # 安全配置
 self.RATE_LIMIT_REQUESTS = int(os.getenv('RATE_LIMIT_REQUESTS', 10))
 self.RATE_LIMIT_WINDOW = int(os.getenv('RATE_LIMIT_WINDOW', 60))
 self.MAX_REQUEST_SIZE_MB = int(os.getenv('MAX_REQUEST_SIZE_MB', 16))

 # 功能开关
 self.STREAMING_ENABLED = os.getenv('STREAMING_ENABLED', 'true').lower() == 'true'
 self.OPENAI_COMPATIBLE = os.getenv('OPENAI_COMPATIBLE', 'true').lower() == 'true'

 def validate(self):
 """启动时验证配置"""
 errors = []

 if not os.path.exists(self.MODEL_PATH):
 errors.append(f"模型文件不存在: {self.MODEL_PATH}")

 if not 0 < self.SUMMARY_THRESHOLD < 1:
 errors.append(f"SUMMARY_THRESHOLD 必须在 0 到 1 之间，当前值: {self.SUMMARY_THRESHOLD}")

 if self.MAX_CONTEXT_LENGTH < 512:
 errors.append(f"MAX_CONTEXT_LENGTH 过小: {self.MAX_CONTEXT_LENGTH}")

 if self.SESSION_TTL < 60:
 errors.append(f"SESSION_TTL 过小: {self.SESSION_TTL}秒")

 if errors:
 for error in errors:
 logger.error(f"配置错误: {error}")
 raise ValueError(f"配置验证失败: {'; '.join(errors)}")

 logger.info("配置验证通过")

config = Config()

# 更新 Flask 的请求体大小限制
app.config['MAX_CONTENT_LENGTH'] = config.MAX_REQUEST_SIZE_MB * 1024 * 1024

# ============================================================
# Token 编码器
# ============================================================
try:
 ENCODER = tiktoken.encoding_for_model("gpt-3.5-turbo")
except:
 ENCODER = tiktoken.get_encoding("cl100k_base")

def count_tokens(text):
 """精确计算token数量"""
 return len(ENCODER.encode(text))

def truncate_by_tokens(text, max_tokens):
 """按token数量截断"""
 tokens = ENCODER.encode(text)
 if len(tokens) <= max_tokens:
 return text
 truncated_tokens = tokens[-max_tokens:]
 return ENCODER.decode(truncated_tokens)

# ============================================================
# 性能监控
# ============================================================
class PerformanceMonitor:
 def __init__(self):
 self.request_times = []
 self.error_count = 0
 self.start_time = time.time()

 def log_request(self, duration, success=True):
 self.request_times.append(duration)
 if not success:
 self.error_count += 1
 # 只保留最近1000条，防止内存泄漏
 if len(self.request_times) > 1000:
 self.request_times = self.request_times[-1000:]

 def get_metrics(self):
 if not self.request_times:
 avg_time = 0
 else:
 recent = self.request_times[-100:]
 avg_time = sum(recent) / len(recent)

 uptime = time.time() - self.start_time
 error_rate = self.error_count / max(len(self.request_times), 1)

 return {
 'avg_response_time': round(avg_time, 2),
 'error_rate': round(error_rate, 4),
 'uptime_seconds': int(uptime),
 'total_requests': len(self.request_times)
 }

monitor = PerformanceMonitor()

# ============================================================
# 内存优化器
# ============================================================
class MemoryOptimizer:
 def __init__(self, max_memory_gb=8.0):
 self.max_memory_gb = max_memory_gb
 self.model_unload_threshold = max_memory_gb * 0.8

 def check_memory(self):
 memory = psutil.virtual_memory()
 available_gb = memory.available / (1024**3)

 if available_gb < (self.max_memory_gb - self.model_unload_threshold):
 logger.warning(f"内存不足: {available_gb:.2f}GB 可用")
 return False
 return True

 def force_gc(self):
 gc.collect()

memory_optimizer = MemoryOptimizer(max_memory_gb=8.0)

# ============================================================
# 会话管理器
# ============================================================
class SessionManager:
 def __init__(self, max_context_tokens=32768, summary_threshold=0.6, session_ttl=3600):
 self.sessions = {}
 self.max_context_tokens = max_context_tokens
 self.summary_threshold = summary_threshold
 self.session_ttl = session_ttl
 self._lock = threading.Lock()
 # 复用全局 ENCODER，不重复创建
 self.tokenizer = ENCODER

 def get_session(self, session_id):
 with self._lock:
 session_data = self.sessions.get(session_id)
 if session_data:
 if time.time() - session_data.get('last_accessed', 0) > self.session_ttl:
 self.delete_session(session_id)
 return None
 session_data['last_accessed'] = time.time()
 return session_data

 def set_session(self, session_id, data):
 with self._lock:
 if 'last_accessed' not in data:
 data['last_accessed'] = time.time()
 if 'created_at' not in data:
 data['created_at'] = time.time()
 self.sessions[session_id] = data

 def delete_session(self, session_id):
 with self._lock:
 if session_id in self.sessions:
 del self.sessions[session_id]

 def get_token_count(self, text):
 return len(self.tokenizer.encode(text))

 def compress_session_history(self, session_id, llm_instance):
 session_data = self.get_session(session_id)
 if not session_data:
 return

 history = session_data.get('history', '')
 current_tokens = self.get_token_count(history)
 max_allowed_tokens = int(self.max_context_tokens * self.summary_threshold)

 if current_tokens <= max_allowed_tokens:
 return

 summary_prompt = f"""请将以下对话历史总结为简短的要点，保留关键信息：

{history}

摘要:"""

 try:
 with model_lock:
 summary_response = llm_instance(
 summary_prompt,
 max_tokens=512,
 temperature=0.3,
 top_p=0.9,
 stop=["\n\n", "摘要:", "总结:", "对话结束"],
 echo=False
 )

 if 'choices' in summary_response and len(summary_response['choices']) > 0:
 summary_text = summary_response['choices'][0].get('text', '').strip()
 session_data['history'] = f"[对话摘要]: {summary_text}\n[后续对话开始]\n"
 session_data['last_summarized'] = time.time()

 new_tokens = self.get_token_count(session_data['history'])
 logger.info(f"会话 {session_id} 压缩完成: {current_tokens} → {new_tokens} tokens")

 except Exception as e:
 logger.warning(f"会话 {session_id} 压缩失败: {e}")
 # 降级：保留最后20行
 lines = history.split('\n')
 preserved_lines = lines[-20:]
 session_data['history'] = '\n'.join(preserved_lines)

 def add_to_session(self, session_id, user_input, assistant_response, llm_instance):
 session_data = self.get_session(session_id)
 if not session_data:
 session_data = {
 'history': '',
 'created_at': time.time(),
 'last_accessed': time.time()
 }

 current_history = session_data['history']
 new_entry = f"User: {user_input}\nAssistant: {assistant_response}\n"
 potential_history = current_history + new_entry

 if self.get_token_count(potential_history) > int(self.max_context_tokens * self.summary_threshold):
 self.compress_session_history(session_id, llm_instance)
 # 重新获取（压缩后的数据）
 session_data = self.get_session(session_id)

 session_data['history'] = session_data['history'] + new_entry
 session_data['last_accessed'] = time.time()
 self.set_session(session_id, session_data)

 def cleanup_expired_sessions(self):
 current_time = time.time()
 expired_sessions = []

 for session_id, session_data in list(self.sessions.items()):
 if current_time - session_data.get('last_accessed', 0) > self.session_ttl:
 expired_sessions.append(session_id)

 for session_id in expired_sessions:
 del self.sessions[session_id]
 logger.info(f"清理过期会话: {session_id}")

 return len(expired_sessions)

# 创建会话管理器（所有参数都从config传入）
session_manager = SessionManager(
 max_context_tokens=config.MAX_CONTEXT_LENGTH,
 summary_threshold=config.SUMMARY_THRESHOLD,
 session_ttl=config.SESSION_TTL
)

# ============================================================
# 后台清理线程
# ============================================================
def background_cleanup():
 """后台线程，定期清理过期会话"""
 while not _cleanup_stop.is_set():
 try:
 cleanup_interval = max(config.SESSION_TTL // 2, 300)
 _cleanup_stop.wait(timeout=cleanup_interval)

 if _cleanup_stop.is_set():
 break

 expired_count = session_manager.cleanup_expired_sessions()
 if expired_count > 0:
 logger.info(f"后台清理了 {expired_count} 个过期会话")

 gc.collect()

 except Exception as e:
 logger.error(f"后台清理异常: {e}")

cleanup_thread = threading.Thread(target=background_cleanup, daemon=True, name="cleanup-thread")
cleanup_thread.start()

# ============================================================
# 模型初始化
# ============================================================
def init_model():
 logger.info("正在加载模型...")
 logger.info(f"模型路径: {config.MODEL_PATH}")
 logger.info(f"GPU层数: {config.MAX_GPU_LAYERS}, 线程数: {config.MAX_THREADS}")
 logger.info(f"上下文长度: {config.MAX_CONTEXT_LENGTH}")

 llm = Llama(
 model_path=config.MODEL_PATH,
 n_ctx=config.MAX_CONTEXT_LENGTH,
 n_threads=config.MAX_THREADS,
 n_gpu_layers=config.MAX_GPU_LAYERS,
 verbose=False
 )
 logger.info("模型加载成功")
 return llm

try:
 llm = init_model()
except Exception as e:
 logger.error(f"模型加载失败: {e}")
 raise

# ============================================================
# 输入清理
# ============================================================
DANGEROUS_PATTERNS = [
 r'<script.*?>.*?</script>',
 r'on\w+\s*=',
 r'javascript:',
 r'data:',
]

def sanitize_input(user_input):
 """清理用户输入"""
 clean_input = bleach.clean(user_input)
 for pattern in DANGEROUS_PATTERNS:
 clean_input = re.sub(pattern, '', clean_input, flags=re.IGNORECASE)
 return clean_input.strip()

# ============================================================
# 通用安全停止词
# ============================================================
DEFAULT_STOP_TOKENS = ["<|endoftext|>", "<|end|>", "</s>"]

# ============================================================
# 工具函数
# ============================================================
def generate_session_id(client_info):
 """生成会话ID"""
 seed = f"{client_info}_{int(time.time())}"
 return hashlib.md5(seed.encode()).hexdigest()[:12]

def truncate_context(context, max_length, strategy='smart'):
 """截断上下文"""
 if len(context) <= max_length:
 return context

 if strategy == 'tail':
 return context[-max_length:]
 elif strategy == 'smart':
 lines = context.split('\n')
 current_length = 0
 result_lines = []

 for line in reversed(lines):
 if current_length + len(line) + 1 <= max_length:
 result_lines.insert(0, line)
 current_length += len(line) + 1
 else:
 break

 return '\n'.join(result_lines)
 else:
 return context[-max_length:]

def build_context_with_history(session_id, current_prompt, max_context_length):
 """构建包含历史记录的上下文"""
 session_data = session_manager.get_session(session_id)
 history = session_data.get('history', '') if session_data else ''

 full_context = f"{history}\nUser: {current_prompt}\nAssistant: "

 if len(full_context) > max_context_length:
 remaining_length = max_context_length - len(current_prompt) - 20
 if remaining_length > 0:
 truncated_history = truncate_context(history, remaining_length, 'smart')
 full_context = f"{truncated_history}\nUser: {current_prompt}\nAssistant: "
 else:
 full_context = f"User: {current_prompt}\nAssistant: "

 return full_context

def safe_model_call(prompt, max_tokens, temperature, top_p, stop, stream=False):
 """安全的模型调用，带重试和内存检查"""
 if not memory_optimizer.check_memory():
 logger.warning("推理前内存不足，尝试释放...")
 memory_optimizer.force_gc()

 for attempt in range(3):
 try:
 with model_lock:
 if stream:
 return llm.create_completion(
 prompt=prompt,
 max_tokens=max_tokens,
 temperature=temperature,
 top_p=top_p,
 stop=stop,
 echo=False,
 stream=True
 )
 else:
 return llm(
 prompt,
 max_tokens=max_tokens,
 temperature=temperature,
 top_p=top_p,
 stop=stop,
 echo=False
 )
 except Exception as e:
 logger.warning(f"模型调用失败 (尝试 {attempt + 1}/3): {e}")
 if attempt == 2:
 raise
 time.sleep(1)
 return None

def check_system_resources():
 """检查系统资源"""
 cpu_percent = psutil.cpu_percent(interval=1)
 memory = psutil.virtual_memory()

 gpu_info = []
 try:
 import subprocess
 result = subprocess.run(
 ['nvidia-smi', '--query-gpu=name,memory.used,memory.total,utilization.gpu',
 '--format=csv,noheader,nounits'],
 capture_output=True, text=True
 )
 if result.returncode == 0:
 for line in result.stdout.strip().split('\n'):
 if line:
 parts = [p.strip() for p in line.split(',')]
 if len(parts) >= 4:
 gpu_info.append({
 'name': parts[0],
 'memory_used_mb': int(parts[1]),
 'memory_total_mb': int(parts[2]),
 'gpu_utilization_percent': int(parts[3])
 })
 except FileNotFoundError:
 pass # nvidia-smi 不可用，正常
 except Exception as e:
 logger.warning(f"GPU信息获取失败: {e}")

 return {
 'cpu_percent': cpu_percent,
 'memory_percent': memory.percent,
 'available_memory_gb': memory.available / (1024**3),
 'gpus': gpu_info
 }

def extract_assistant_reply(full_text):
 """从完整响应中提取助手回复"""
 if "Assistant:" in full_text:
 return full_text.split("Assistant:")[-1].strip()
 return full_text.strip()


# ============================================================
# OpenAI 兼容 API
# ============================================================
@app.route('/v1/chat/completions', methods=['POST'])
@limiter.limit(f"{config.RATE_LIMIT_REQUESTS} per {config.RATE_LIMIT_WINDOW} seconds")
def openai_chat_completions():
 """OpenAI兼容的聊天完成接口"""
 global request_count
 start_time = time.time()

 try:
 if request_queue.qsize() >= request_queue.maxsize:
 return jsonify({'error': {'message': '服务器繁忙', 'type': 'server_error', 'code': 503}}), 503

 request_queue.put(request.remote_addr, block=False)

 if not request.is_json:
 return jsonify({'error': {'message': 'Content-Type 必须为 application/json', 'type': 'invalid_request_error'}}), 400

 data = request.get_json()
 messages = data.get('messages', [])
 model_name = data.get('model', config.MODEL_NAME)
 max_tokens = min(int(data.get('max_tokens', 100)), config.MAX_OUTPUT_TOKENS)
 temperature = max(0.1, min(1.0, float(data.get('temperature', 0.7))))
 top_p = max(0.1, min(1.0, float(data.get('top_p', 0.9))))
 stream = data.get('stream', False) and config.STREAMING_ENABLED
 stop = data.get('stop', DEFAULT_STOP_TOKENS)

 # 构建对话文本
 conversation_text = ""
 for msg in messages:
 role = msg.get('role', 'user')
 content = msg.get('content', '')
 conversation_text += f"{role.capitalize()}: {content}\n"

 session_id = data.get('session_id', generate_session_id(request.remote_addr))
 full_context = build_context_with_history(session_id, conversation_text, config.MAX_CONTEXT_LENGTH)

 if len(full_context) > config.MAX_CONTEXT_LENGTH:
 return jsonify({'error': {'message': '上下文过长', 'type': 'invalid_request_error'}}), 400

 request_count += 1
 logger.info(f"OpenAI请求 #{request_count}, 会话: {session_id}")

 if stream:
 chunk_id = f'chatcmpl-{hashlib.md5(str(time.time()).encode()).hexdigest()[:12]}'

 def generate():
 accumulated_chunks = []

 try:
 response_gen = safe_model_call(full_context, max_tokens, temperature, top_p, stop, stream=True)

 for chunk in response_gen:
 if 'choices' in chunk and len(chunk['choices']) > 0:
 delta_content = chunk['choices'][0].get('text', '')
 if delta_content:
 accumulated_chunks.append(delta_content)
 yield f"data: {json.dumps({
 'id': chunk_id,
 'object': 'chat.completion.chunk',
 'created': int(time.time()),
 'model': model_name,
 'choices': [{
 'index': 0,
 'delta': {'content': delta_content},
 'finish_reason': None
 }]
 })}\n\n"

 # 结束信号
 yield f"data: {json.dumps({
 'id': chunk_id,
 'object': 'chat.completion.chunk',
 'created': int(time.time()),
 'model': model_name,
 'choices': [{
 'index': 0,
 'delta': {},
 'finish_reason': 'stop'
 }]
 })}\n\n"
 yield "data: [DONE]\n\n"

 # 流式结束后保存会话历史
 full_response_text = ''.join(accumulated_chunks)
 assistant_reply = extract_assistant_reply(full_response_text)
 if assistant_reply:
 session_manager.add_to_session(session_id, conversation_text, assistant_reply, llm)

 except Exception as e:
 yield f"data: {json.dumps({
 'id': chunk_id,
 'error': {'message': str(e), 'type': 'server_error'}
 })}\n\n"
 yield "data: [DONE]\n\n"

 return Response(generate(), mimetype='text/event-stream')
 else:
 response = safe_model_call(full_context, max_tokens, temperature, top_p, stop, stream=False)

 if not isinstance(response, dict) or 'choices' not in response:
 raise ValueError("模型返回格式无效")

 choices = response.get('choices', [])
 if not choices:
 raise ValueError("模型未返回任何选项")

 full_response = choices[0].get('text', '')
 assistant_reply = extract_assistant_reply(full_response)

 session_manager.add_to_session(session_id, conversation_text, assistant_reply, llm)

 openai_response = {
 'id': f'chatcmpl-{hashlib.md5(str(time.time()).encode()).hexdigest()[:12]}',
 'object': 'chat.completion',
 'created': int(time.time()),
 'model': model_name,
 'choices': [{
 'index': 0,
 'message': {'role': 'assistant', 'content': assistant_reply},
 'finish_reason': 'stop'
 }],
 'usage': {
 'prompt_tokens': count_tokens(full_context),
 'completion_tokens': count_tokens(assistant_reply),
 'total_tokens': count_tokens(full_context) + count_tokens(assistant_reply)
 }
 }

 processing_time = time.time() - start_time
 monitor.log_request(processing_time, success=True)
 logger.info(f"OpenAI请求 #{request_count} 完成 ({processing_time:.2f}s)")

 return jsonify(openai_response)

 except Exception as e:
 logger.error(f"OpenAI请求 #{request_count} 错误: {str(e)}", exc_info=True)
 monitor.log_request(time.time() - start_time, success=False)
 return jsonify({'error': {'message': '服务器内部错误', 'type': 'server_error'}}), 500
 finally:
 remove_from_queue()

# ============================================================
# 传统聊天 API
# ============================================================
@app.route('/chat', methods=['POST'])
@limiter.limit(f"{config.RATE_LIMIT_REQUESTS} per {config.RATE_LIMIT_WINDOW} seconds")
def chat():
 """传统聊天接口"""
 global request_count
 start_time = time.time()

 try:
 if request_queue.qsize() >= request_queue.maxsize:
 return jsonify({'error': '服务器繁忙，请稍后重试'}), 503

 request_queue.put(request.remote_addr, block=False)

 if not request.is_json:
 return jsonify({'error': 'Content-Type 必须为 application/json'}), 400

 data = request.get_json()

 if not data or 'message' not in data:
 return jsonify({'error': '请求体中缺少 message 字段'}), 400

 user_message = sanitize_input(data.get('message', '').strip())
 session_id = data.get('session_id', generate_session_id(request.remote_addr))
 max_tokens = min(int(data.get('max_tokens', 100)), config.MAX_OUTPUT_TOKENS)
 temperature = max(0.1, min(1.0, float(data.get('temperature', 0.7))))
 top_p = max(0.1, min(1.0, float(data.get('top_p', 0.9))))
 stream = data.get('stream', False) and config.STREAMING_ENABLED

 full_context = build_context_with_history(session_id, user_message, config.MAX_CONTEXT_LENGTH)

 if len(full_context) > config.MAX_CONTEXT_LENGTH:
 return jsonify({'error': '上下文过长，请减少输入或清除会话'}), 400

 request_count += 1
 logger.info(f"聊天请求 #{request_count}, 会话: {session_id}, 上下文长度: {len(full_context)}")

 if stream:
 chunk_id = f'stream-{hashlib.md5(str(time.time()).encode()).hexdigest()[:12]}'

 def generate():
 accumulated_chunks = []

 try:
 response_gen = safe_model_call(full_context, max_tokens, temperature, top_p, DEFAULT_STOP_TOKENS, stream=True)

 for chunk in response_gen:
 if 'choices' in chunk and len(chunk['choices']) > 0:
 delta_content = chunk['choices'][0].get('text', '')
 if delta_content:
 accumulated_chunks.append(delta_content)
 yield f"data: {json.dumps({'id': chunk_id, 'content': delta_content})}\n\n"

 yield "data: [DONE]\n\n"

 full_response_text = ''.join(accumulated_chunks)
 assistant_reply = extract_assistant_reply(full_response_text)
 session_manager.add_to_session(session_id, user_message, assistant_reply, llm)

 except Exception as e:
 yield f"data: {json.dumps({'id': chunk_id, 'error': str(e)})}\n\n"
 yield "data: [DONE]\n\n"

 return Response(generate(), mimetype='text/event-stream')
 else:
 response = safe_model_call(full_context, max_tokens, temperature, top_p, DEFAULT_STOP_TOKENS, stream=False)

 if not isinstance(response, dict) or 'choices' not in response:
 raise ValueError("模型返回格式无效")

 choices = response.get('choices', [])
 if not choices:
 raise ValueError("模型未返回任何选项")

 full_response = choices[0].get('text', '')
 assistant_reply = extract_assistant_reply(full_response)

 session_manager.add_to_session(session_id, user_message, assistant_reply, llm)

 processing_time = time.time() - start_time
 monitor.log_request(processing_time, success=True)
 logger.info(f"聊天请求 #{request_count} 完成 ({processing_time:.2f}s)")

 return jsonify({
 'response': assistant_reply,
 'session_id': session_id,
 'processing_time': round(processing_time, 2),
 'tokens_used': count_tokens(assistant_reply),
 'request_id': request_count
 })

 except ValueError as ve:
 logger.error(f"请求 #{request_count} 参数错误: {ve}")
 monitor.log_request(time.time() - start_time, success=False)
 return jsonify({'error': '输入参数无效'}), 400
 except Exception as e:
 logger.error(f"请求 #{request_count} 错误: {str(e)}", exc_info=True)
 monitor.log_request(time.time() - start_time, success=False)
 return jsonify({'error': '聊天生成失败，服务器内部错误'}), 500
 finally:
 remove_from_queue()

# ============================================================
# 会话管理 API
# ============================================================
@app.route('/clear_session', methods=['POST'])
def clear_session():
 """清除特定会话"""
 if not request.is_json:
 return jsonify({'error': 'Content-Type 必须为 application/json'}), 400

 data = request.get_json()
 session_id = data.get('session_id')

 if not session_id:
 return jsonify({'error': '需要提供 session_id'}), 400

 session_manager.delete_session(session_id)
 logger.info(f"会话已清除: {session_id}")

 return jsonify({'message': f'会话 {session_id} 已清除'})

@app.route('/session/<session_id>', methods=['GET'])
def get_session_details(session_id):
 """获取会话详细信息"""
 session_data = session_manager.get_session(session_id)
 if not session_data:
 return jsonify({'error': '会话不存在'}), 404

 history = session_data.get('history', '')
 token_count = session_manager.get_token_count(history)

 return jsonify({
 'session_id': session_id,
 'history': history,
 'token_count': token_count,
 'created_at': session_data.get('created_at'),
 'last_accessed': session_data.get('last_accessed'),
 'last_summarized': session_data.get('last_summarized')
 })

@app.route('/compress_session/<session_id>', methods=['POST'])
def manual_compress_session(session_id):
 """手动触发会话压缩"""
 session_data = session_manager.get_session(session_id)
 if not session_data:
 return jsonify({'error': '会话不存在'}), 404

 try:
 session_manager.compress_session_history(session_id, llm)
 updated_session = session_manager.get_session(session_id)
 new_token_count = session_manager.get_token_count(updated_session['history'])

 return jsonify({
 'message': '会话压缩成功',
 'new_token_count': new_token_count,
 'original_history_length': len(session_data['history']),
 'compressed_history_length': len(updated_session['history'])
 })
 except Exception as e:
 return jsonify({'error': f'压缩失败: {str(e)}'}), 500

@app.route('/cleanup_sessions', methods=['POST'])
def manual_cleanup_sessions():
 """手动触发清理过期会话"""
 expired_count = session_manager.cleanup_expired_sessions()
 return jsonify({
 'message': '手动清理完成',
 'cleaned_sessions': expired_count
 })

# ============================================================
# 监控 API
# ============================================================
@app.route('/health', methods=['GET'])
def health_check():
 """健康检查"""
 resources = check_system_resources()
 metrics = monitor.get_metrics()
 memory_ok = memory_optimizer.check_memory()

 return jsonify({
 'status': 'healthy',
 'memory_status': 'ok' if memory_ok else 'low',
 'timestamp': time.time(),
 'request_count': request_count,
 'queue_size': request_queue.qsize(),
 'active_sessions': len(session_manager.sessions),
 'resources': resources,
 'performance': metrics
 })

@app.route('/stats', methods=['GET'])
def get_stats():
 """统计信息"""
 resources = check_system_resources()
 metrics = monitor.get_metrics()

 total_tokens = 0
 session_count = len(session_manager.sessions)
 for session_data in session_manager.sessions.values():
 history = session_data.get('history', '')
 total_tokens += session_manager.get_token_count(history)

 avg_session_tokens = total_tokens / session_count if session_count > 0 else 0

 return jsonify({
 'request_count': request_count,
 'queue_size': request_queue.qsize(),
 'active_sessions': session_count,
 'avg_session_tokens': round(avg_session_tokens, 2),
 'resources': resources,
 'performance': metrics,
 'model_loaded': True,
 'config': {
 'model_name': config.MODEL_NAME,
 'model_path': config.MODEL_PATH,
 'max_gpu_layers': config.MAX_GPU_LAYERS,
 'max_threads': config.MAX_THREADS,
 'max_context_length': config.MAX_CONTEXT_LENGTH,
 'max_output_tokens': config.MAX_OUTPUT_TOKENS,
 'summary_threshold': config.SUMMARY_THRESHOLD,
 'session_ttl': config.SESSION_TTL,
 'inference_timeout': config.INFERENCE_TIMEOUT,
 'streaming_enabled': config.STREAMING_ENABLED,
 'openai_compatible': config.OPENAI_COMPATIBLE
 }
 })

# ============================================================
# 模型列表（OpenAI兼容）
# ============================================================
@app.route('/v1/models', methods=['GET'])
def list_models():
 """列出可用模型"""
 return jsonify({
 'object': 'list',
 'data': [
 {
 'id': config.MODEL_NAME,
 'object': 'model',
 'created': int(datetime.now().timestamp()),
 'owned_by': 'user'
 }
 ]
 })

# ============================================================
# 优雅关闭
# ============================================================
def graceful_shutdown(signum=None, frame=None):
 """优雅关闭"""
 global _shutting_down

 if _shutting_down:
 return
 _shutting_down = True

 logger.info(f"收到信号 {signum}，开始优雅关闭...")

 # 停止后台清理线程
 _cleanup_stop.set()

 # 清理会话
 session_manager.cleanup_expired_sessions()

 # 释放模型
 global llm
 if llm is not None:
 del llm
 llm = None

 gc.collect()
 logger.info("优雅关闭完成")

def setup_signal_handlers():
 signal.signal(signal.SIGINT, graceful_shutdown)
 signal.signal(signal.SIGTERM, graceful_shutdown)

# 注意：只用 atexit 作为最后的兜底，正常情况下 graceful_shutdown 会先执行
atexit.register(gc.collect)

# ============================================================
# 错误处理
# ============================================================
@app.errorhandler(404)
def not_found(e):
 return jsonify({'error': '端点不存在'}), 404

@app.errorhandler(500)
def internal_error(e):
 logger.error(f"服务器内部错误: {str(e)}", exc_info=True)
 return jsonify({'error': '服务器内部错误'}), 500

@app.errorhandler(413)
def request_too_large(e):
 return jsonify({'error': f'请求体过大，最大允许 {config.MAX_REQUEST_SIZE_MB}MB'}), 413

# ============================================================
# 启动
# ============================================================
if __name__ == '__main__':
 # 启动前验证配置
 try:
 config.validate()
 except ValueError as e:
 logger.error(str(e))
 sys.exit(1)

 logger.info("=" * 50)
 logger.info("启动 Chat API 服务器")
 logger.info(f"模型: {config.MODEL_NAME}")
 logger.info(f"GPU层数: {config.MAX_GPU_LAYERS}")
 logger.info(f"线程数: {config.MAX_THREADS}")
 logger.info(f"上下文长度: {config.MAX_CONTEXT_LENGTH}")
 logger.info(f"摘要阈值: {config.SUMMARY_THRESHOLD}")
 logger.info(f"会话TTL: {config.SESSION_TTL}s ({config.SESSION_TTL/3600}h)")
 logger.info(f"最大输出token: {config.MAX_OUTPUT_TOKENS}")
 logger.info(f"队列大小: {request_queue.maxsize}")
 logger.info(f"流式输出: {'开启' if config.STREAMING_ENABLED else '关闭'}")
 logger.info(f"OpenAI兼容: {'开启' if config.OPENAI_COMPATIBLE else '关闭'}")
 logger.info(f"请求体限制: {config.MAX_REQUEST_SIZE_MB}MB")
 logger.info("=" * 50)

 setup_signal_handlers()

 try:
 app.run(
 host=os.environ.get('HOST', '0.0.0.0'),
 port=int(os.environ.get('PORT', 5000)),
 debug=False,
 threaded=True
 )
 except KeyboardInterrupt:
 logger.info("服务器被用户中断")
 except Exception as e:
 logger.error(f"服务器错误: {e}")
 finally:
 graceful_shutdown()
