# LLM Worker Delegation Rules (`llm-worker` MCP)

You have access to the `llm-worker` MCP server (`llm_list_backends`, `llm_delegate_files`, `llm_ask`) for delegating suitable subtasks to DeepSeek (`deepseek` → `deepseek-flash`, `deepseek_pro` → `deepseek-v4-pro`) or a local LLM (`local`, e.g., Ollama / LM Studio / vLLM).

## Pre-Flight Triage (Model Decides Whether to Delegate)
Delegation is **optional and at your discretion** — only delegate when it genuinely saves tokens or effort without hurting quality or risking timeouts. Before calling `llm_delegate_files` or `llm_ask`, quickly classify the task:
- **Light** (boilerplate, translations, formatting, simple summaries, basic unit tests, small single-file edits):
  - Delegate to `backend: "deepseek"` with `thinking: false` (or `backend: "local"` for offline/privacy-sensitive tasks).
- **Medium** (focused code/test generation with non-trivial logic, reviewing 1–2 scoped files):
  - Delegate to `backend: "deepseek"` with thinking enabled (leave `reasoning_effort` at DeepSeek's default for full quality).
  - If an input file is large (> ~300 lines) or the prompt covers multiple independent parts, slice with line ranges (`"path/to/file.py:1-150"`) or split into smaller calls so each call completes well within the 60s timeout.
- **Heavy** (multi-file refactors, architecture design, interactive debugging, very long reasoning tasks likely to exceed timeout):
  - **Do NOT send as one monolithic MCP call.** Either break it into smaller, self-contained Light/Medium subtasks first, or handle it directly on the main agent.
  - Only use `backend: "deepseek_pro"` (default `reasoning_effort`) for focused, scoped reviews or second opinions.

## Token-Saving Rules (CRITICAL)
- **Always pass file paths (`input_files`) instead of copying file contents into prompts.** Use line ranges like `"path/to/file.py:1-150"` for large files.
- **Keep `input_files` in the same order** across consecutive calls on the same files so DeepSeek's prefix KV cache hits automatically (files are placed before the task prompt).
- **When generating or rewriting a file, pass `output_file` (with `extract_code_block: true` for source files)** so the MCP server writes directly to disk and returns only a compact summary.
- **Never send secrets or credentials** (`.env`, keys, tokens) to external backends.
- **Always verify** generated code or tests by running the project's test/build command after `llm_delegate_files` writes `output_file`.

## Fail-Fast & Bypass Rules (CRITICAL)
- If `llm_delegate_files` or `llm_ask` returns `"bypass": true` (for example: `insufficient_balance` HTTP 402, `auth_failed` HTTP 401, `local_server_not_running`, `rate_limited`, `timeout`, or `circuit_open`):
  1. **Do NOT retry that backend and do NOT wait.**
  2. **Immediately complete the task directly yourself** using your own tools.
  3. Add a brief 1-line note to the user stating why `llm-worker` was bypassed (e.g., DeepSeek out of balance or Ollama not running).
- You may pass `fallback_backend: "local"` (or `"deepseek"`) if the user wants automatic failover before bypassing to you.
