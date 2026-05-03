# llama-chat-api

A production-ready LLM Chat API server built with Flask and llama-cpp-python. Provides OpenAI-compatible API endpoints for serving GGUF models with session management, streaming, and performance monitoring.

## Features

- **OpenAI Compatible API** - `/v1/chat/completions` endpoint works with any OpenAI SDK client
- **Traditional Chat API** - Simple `/chat` endpoint for quick integration
- **Streaming Support** - Server-Sent Events (SSE) for real-time token streaming
- **Session Management** - Built-in session history with automatic context compression
- **Performance Monitoring** - Request metrics, system resources tracking
- **Rate Limiting** - Configurable per-client rate limiting
- **Input Sanitization** - Security filtering for user inputs
- **Graceful Shutdown** - Clean resource release on exit
- **Interactive Web UI** - Built-in chat interface (see `index.html`)

## Quick Start

### Prerequisites

- Python 3.10+
- A GGUF format model file
- NVIDIA GPU (optional, for GPU acceleration)

### Installation

```bash
# Clone the repo
git clone https://github.com/AL-lijing/llama-chat-api.git
cd llama-chat-api

# Install dependencies
pip install flask flask-cors flask-limiter psutil llama-cpp-python tiktoken bleach

# Or install with GPU support
CMAKE_ARGS="-DLLAMA_CUDA=on" pip install llama-cpp-python
```

### Configuration

Set environment variables or use defaults:

```bash
# Required: Path to your GGUF model
export MODEL_PATH="./models/llama-2-7b-chat.ggmlv3.q4_0.bin"

# Optional adjustments
export MAX_CONTEXT_LENGTH=32768
export MAX_GPU_LAYERS=35
export MAX_OUTPUT_TOKENS=1024
export PORT=5000
```

### Run

```bash
python app.py
```

## API Endpoints

### `POST /v1/chat/completions`
OpenAI-compatible chat completion:

```json
{
  "model": "my-model",
  "messages": [{"role": "user", "content": "Hello!"}],
  "max_tokens": 100,
  "temperature": 0.7,
  "stream": false
}
```

### `POST /chat`
Simple chat endpoint:

```json
{
  "message": "Hello!",
  "session_id": "optional-session-id",
  "max_tokens": 100,
  "stream": false
}
```

### `GET /health`
Health check with system resources:

```json
{
  "status": "healthy",
  "resources": {
    "cpu_percent": 45.2,
    "memory_percent": 62.1,
    "gpus": [{"name": "RTX 3060", "memory_used_mb": 4096}]
  }
}
```

### `GET /stats`
Server statistics and configuration info.

### `GET /v1/models`
List available models.

### Session Management
- `POST /clear_session` - Clear a session
- `GET /session/<id>` - Get session details
- `POST /compress_session/<id>` - Manually compress session
- `POST /cleanup_sessions` - Clean expired sessions

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_PATH` | `./models/llama-2-7b-chat.ggmlv3.q4_0.bin` | Path to GGUF model file |
| `MODEL_NAME` | (auto from path) | Model display name |
| `MAX_GPU_LAYERS` | `35` | GPU layers for acceleration |
| `MAX_THREADS` | CPU count | Inference threads |
| `MAX_CONTEXT_LENGTH` | `32768` | Context window size |
| `MAX_OUTPUT_TOKENS` | `1024` | Max generation tokens |
| `SESSION_TTL` | `3600` | Session timeout (seconds) |
| `PORT` | `5000` | Server port |
| `HOST` | `0.0.0.0` | Bind address |
| `STREAMING_ENABLED` | `true` | Enable SSE streaming |
| `OPENAI_COMPATIBLE` | `true` | Enable OpenAI API |
| `RATE_LIMIT_REQUESTS` | `10` | Rate limit requests per window |
| `RATE_LIMIT_WINDOW` | `60` | Rate limit window (seconds) |

## License

MIT
