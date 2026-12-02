# deepseek-api-worker-mcp

MCP server viết bằng Python chuẩn (0 dependency ngoài) giúp Google Antigravity giao việc cho **DeepSeek API** hoặc **Local LLM (Ollama, LM Studio, vLLM, llama.cpp)** theo cơ chế **truyền đường dẫn file (`pass-by-reference`)** — tiết kiệm tối đa token cho cả model chính lẫn model phụ và **tuân thủ 100% Terms of Service của Google Antigravity**.

## Model DeepSeek chính thức (theo `api-docs.deepseek.com`)

DeepSeek đã thay cặp tên cũ (`deepseek-chat`, `deepseek-reasoner`) bằng 2 model chính thức hỗ trợ bật/tắt Thinking Mode qua tham số request:

- `backend: "deepseek"` → **`deepseek-flash`** (`DeepSeek-V4.1-Flash`, 1M context, 384K max output, rẻ và nhanh).
- `backend: "deepseek_pro"` → **`deepseek-v4-pro`** (`DeepSeek-V4-Pro`, 1M context, 384K max output, suy luận & code nặng).
- Có thể truyền thêm `thinking: true/false` và `reasoning_effort: "low" | "high" | "max"`.

## Cơ chế tối ưu chi phí & Fail-Fast

- **Pass-by-reference (`input_files` / `output_file`):** Server tự đọc file nguồn (hỗ trợ dải dòng `src/app.py:1-120`) và tự ghi thẳng kết quả ra `output_file`, trả về bản tóm tắt gọn cho model chính.
- **Tối ưu DeepSeek Context Cache (giảm 30–50× tiền input):** Prompt luôn đặt phần tĩnh trước (`system_prompt` cố định → `files_blob` → `### TASK`) để các lượt gọi liên tiếp trên cùng file ăn prefix KV cache tự động.
- **Fail-Fast + Circuit Breaker + Bypass:**
  - TCP preflight (`LLM_WORKER_CONNECT_TIMEOUT=2.5s`): local server chưa chạy báo `local_server_not_running` chỉ sau vài ms.
  - DeepSeek hết tiền (`HTTP 402`) / sai API key (`HTTP 401`) ⇒ tự động cooldown **10 phút**, các lượt gọi sau fail-fast `< 1ms` với `"bypass": true` để model chính làm trực tiếp ngay thay vì ngồi chờ.
  - Local server down ⇒ cooldown **30s**; rate limit / 503 / timeout ⇒ cooldown **45s**. Reset nhanh bằng `llm_list_backends(reset_breaker=true)`.

## Bảo mật API key (an toàn cho repo public)

**API key được tách hoàn toàn khỏi repo** và lưu mặc định tại:
`~/.config/llm-worker-mcp/secrets.env` (hoặc tùy chỉnh qua biến `LLM_WORKER_SECRETS_FILE`).

1. Tạo file lưu API key bên ngoài repo:

```bash
mkdir -p ~/.config/llm-worker-mcp
cp secrets.env.example ~/.config/llm-worker-mcp/secrets.env
chmod 600 ~/.config/llm-worker-mcp/secrets.env
```

2. Mở `~/.config/llm-worker-mcp/secrets.env` và điền `DEEPSEEK_API_KEY=...`.

Thứ tự ưu tiên đọc key của `server.py`:
1. Biến môi trường `DEEPSEEK_API_KEY` (nếu có đặt trực tiếp trong shell/env).
2. File `LLM_WORKER_SECRETS_FILE` (mặc định `~/.config/llm-worker-mcp/secrets.env`; từ chối symlink).

File `mcp_config.json` trong repo hoàn toàn **không chứa API key**.

## Cách cài vào Google Antigravity

### Cách 1: Cài dạng Global Plugin (tự nạp cả MCP server + Rule `AGENTS.md`)

```bash
PLUGIN_DIR="$HOME/.gemini/config/plugins/llm-worker-mcp"
mkdir -p "$HOME/.gemini/config/plugins"
cp -r . "$PLUGIN_DIR"
sed -i "s|/path/to/llm-worker-mcp/server.py|$PLUGIN_DIR/server.py|g" "$PLUGIN_DIR/mcp_config.json"
```

### Cách 2: Thêm vào `~/.gemini/config/mcp_config.json`

Gộp mục `mcpServers.llm-worker` từ `mcp_config.json` vào `~/.gemini/config/mcp_config.json`, sửa `/path/to/llm-worker-mcp/server.py` thành đường dẫn thực tế trên máy bạn, và copy `rules/AGENTS.md` vào dự án hoặc `~/.gemini/config/rules/`.

## Chạy test kiểm tra

```bash
python3 -m unittest discover -s tests -v
```
