# LLM Worker Delegation Rules (`llm-worker` MCP)

You have access to the `llm-worker` MCP server (`llm_list_backends`, `llm_delegate_files`, `llm_ask`) for delegating suitable subtasks to DeepSeek (`deepseek` → `deepseek-flash`, `deepseek_pro` → `deepseek-v4-pro`) or a local LLM (`local`, e.g., Ollama / LM Studio / vLLM).

## When to Delegate
- Use `llm_delegate_files` for self-contained, file-heavy tasks that do not need multi-step interactive debugging: generating unit tests, boilerplate code, documentation, translations, log/file summaries, or first-pass code reviews.
- Use `backend: "deepseek"` (`deepseek-flash`, supports `thinking: true/false`, `reasoning_effort: "low"|"high"|"max"`) for fast, low-cost code/test generation.
- Use `backend: "deepseek_pro"` (`deepseek-v4-pro`) for heavier static analysis, complex code generation, or second opinions.
- Use `backend: "local"` when the user prefers offline/local processing or privacy-sensitive summarization.
- Keep complex multi-file architecture changes, interactive debugging, and final verification on the main agent.

## Token-Saving Rules (CRITICAL)
- **Always pass file paths (`input_files`) instead of copying file contents into prompts.** Use line ranges like `"path/to/file.py:1-150"` for large files.
- **Keep `input_files` in the same order** across consecutive calls on the same files so DeepSeek's prefix KV cache hits automatically (files are placed before the task prompt).
- **Pass `thinking: false` on DeepSeek** for straightforward tasks (boilerplate, translations, simple summaries, formatting, basic unit tests) to avoid spending unnecessary thinking tokens; leave thinking enabled (or use `deepseek_pro`) for reviews and complex logic.
- **When generating or rewriting a file, pass `output_file` (with `extract_code_block: true` for source files)** so the MCP server writes directly to disk and returns only a compact summary.
- **Never send secrets or credentials** (`.env`, keys, tokens) to external backends.
- **Always verify** generated code or tests by running the project's test/build command after `llm_delegate_files` writes `output_file`.

## Fail-Fast & Bypass Rules (CRITICAL)
- If `llm_delegate_files` or `llm_ask` returns `"bypass": true` (for example: `insufficient_balance` HTTP 402, `auth_failed` HTTP 401, `local_server_not_running`, `rate_limited`, `timeout`, or `circuit_open`):
  1. **Do NOT retry that backend and do NOT wait.**
  2. **Immediately complete the task directly yourself** using your own tools.
  3. Add a brief 1-line note to the user stating why `llm-worker` was bypassed (e.g., DeepSeek out of balance or Ollama not running).
- You may pass `fallback_backend: "local"` (or `"deepseek"`) if the user wants automatic failover before bypassing to you.
