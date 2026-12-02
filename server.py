#!/usr/bin/env python3
"""Zero-dependency stdio MCP server for pass-by-reference delegation to DeepSeek
and local OpenAI-compatible LLMs (Ollama, LM Studio, vLLM, llama.cpp).

Designed for Google Antigravity (100% ToS-compliant via official MCP):
- Pass-by-reference file I/O (`input_files` / `output_file`) saves tokens for
  both the main model and worker model.
- Fast-fail TCP preflight, structured bypass signaling, per-backend circuit
  breaker cooldowns, and optional automatic fallback ensure the main model
  never stalls when DeepSeek is out of balance (HTTP 402), unreachable,
  rate-limited, or when a local LLM server is not running.
"""

from __future__ import annotations

import json
import os
import re
import socket
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

SERVER_NAME = "llm-worker-mcp"
SERVER_VERSION = "0.2.0"
PROTOCOL_VERSION = "2024-11-05"

# Official DeepSeek API models (https://api-docs.deepseek.com/quick_start/pricing)
DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_DEEPSEEK_FLASH_MODEL = "deepseek-flash"
DEFAULT_DEEPSEEK_PRO_MODEL = "deepseek-v4-pro"
DEFAULT_LOCAL_BASE_URL = "http://127.0.0.1:11434/v1"

DEFAULT_CONNECT_TIMEOUT_SEC = 2.5
DEFAULT_TIMEOUT_SEC = 60
DEFAULT_MAX_INPUT_BYTES = 200_000
DEFAULT_MAX_RESPONSE_CHARS = 32_000
DEFAULT_SECRETS_FILE = "~/.config/llm-worker-mcp/secrets.env"

COOLDOWN_BILLING_OR_AUTH_SEC = 600
COOLDOWN_LOCAL_DOWN_SEC = 30
COOLDOWN_TRANSIENT_SEC = 45

BLOCKED_FILENAMES = {
    ".env",
    ".env.local",
    ".env.production",
    ".env.development",
    "secrets.env",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "id_dsa",
    "credentials.json",
    "chatgpt-accounts.json",
}
BLOCKED_EXTENSIONS = {".pem", ".key", ".p12", ".pfx", ".jks"}

SERVER_INSTRUCTIONS = (
    "Delegate heavy boilerplate, unit tests, translation, summaries, or local-only "
    "tasks to DeepSeek (deepseek-flash / deepseek-v4-pro) or a local LLM "
    "(Ollama/LM Studio/vLLM). Prefer llm_delegate_files with input_files and "
    "output_file to save tokens. If any tool returns `bypass: true`, do NOT retry "
    "that backend; immediately handle the task directly yourself and briefly notify the user."
)

# Per-backend in-memory circuit breaker: backend_key -> {"until": monotonic_ts, "error_code": str, "message": str}
_CIRCUIT_BREAKER: dict[str, dict[str, Any]] = {}


class BackendUnavailableError(Exception):
    """Structured operational failure indicating the main agent should bypass or fall back."""

    def __init__(
        self,
        *,
        backend: str,
        error_code: str,
        message: str,
        http_status: int | None = None,
        cooldown_sec: int = 0,
    ) -> None:
        super().__init__(message)
        self.backend = backend
        self.error_code = error_code
        self.message = message
        self.http_status = http_status
        self.cooldown_sec = cooldown_sec


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
        return val if val > 0 else default
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        return val if val > 0 else default
    except ValueError:
        return default


def _secrets_file_path() -> Path:
    raw = os.environ.get("LLM_WORKER_SECRETS_FILE", "").strip() or DEFAULT_SECRETS_FILE
    return Path(raw).expanduser()


def _parse_secrets_file(path: Path) -> dict[str, str]:
    """Read KEY=VALUE pairs from a local secrets file (refuses symlinks)."""
    if not path.exists():
        return {}
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Refusing non-regular or symlink secrets file: {path}")
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {'"', "'"}:
            val = val[1:-1]
        if key:
            values[key] = val
    return values


def _get_secret(name: str) -> tuple[str, str]:
    """Return (secret_value, source) where source is 'env', 'secrets_file', or 'none'."""
    env_val = os.environ.get(name, "").strip()
    if env_val:
        return env_val, "env"
    secrets_path = _secrets_file_path()
    try:
        file_vals = _parse_secrets_file(secrets_path)
    except Exception:
        return "", "invalid_secrets_file"
    val = file_vals.get(name, "").strip()
    if val:
        return val, "secrets_file"
    return "", "none"


def _breaker_key(backend: str) -> str:
    b = (backend or "").strip().lower()
    if b in {"deepseek", "deepseek_flash", "deepseek-flash", "deepseek_pro", "deepseek-pro", "deepseek_reasoner", "deepseek-reasoner"}:
        return "deepseek"
    return b


def _check_breaker(backend: str) -> dict[str, Any] | None:
    key = _breaker_key(backend)
    entry = _CIRCUIT_BREAKER.get(key)
    if not entry:
        return None
    remaining = int(entry["until"] - time.monotonic())
    if remaining <= 0:
        _CIRCUIT_BREAKER.pop(key, None)
        return None
    return {
        "error_code": entry["error_code"],
        "message": entry["message"],
        "http_status": entry.get("http_status"),
        "cooldown_remaining_sec": remaining,
    }


def _trip_breaker(
    backend: str,
    *,
    error_code: str,
    message: str,
    cooldown_sec: int,
    http_status: int | None = None,
) -> None:
    if cooldown_sec <= 0:
        return
    key = _breaker_key(backend)
    _CIRCUIT_BREAKER[key] = {
        "until": time.monotonic() + cooldown_sec,
        "error_code": error_code,
        "message": message,
        "http_status": http_status,
    }


def _clear_breaker(backend: str | None = None) -> None:
    if backend is None:
        _CIRCUIT_BREAKER.clear()
    else:
        _CIRCUIT_BREAKER.pop(_breaker_key(backend), None)


def _is_loopback_host(hostname: str) -> bool:
    h = (hostname or "").strip().lower()
    return h in {"localhost", "127.0.0.1", "::1"}


def _validate_base_url(raw_url: str, *, allow_local_http: bool, allow_lan: bool = False) -> str:
    url = raw_url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(url)
    if not parsed.scheme or not parsed.netloc:
        raise ValueError(f"Invalid base URL: {raw_url!r}")
    host = (parsed.hostname or "").lower()
    if host in {"169.254.169.254", "metadata.google.internal", "metadata"}:
        raise ValueError(f"Blocked metadata host: {host!r}")
    if parsed.scheme == "https":
        return url
    if parsed.scheme == "http":
        if allow_local_http and (_is_loopback_host(host) or allow_lan):
            return url
        raise ValueError(
            f"Insecure http:// rejected for {host!r} (only loopback allowed unless LOCAL_LLM_ALLOW_LAN=1)"
        )
    raise ValueError(f"Unsupported URL scheme: {parsed.scheme!r}")


def _tcp_preflight(base_url: str, backend: str) -> None:
    """Fast-fail TCP reachability check so dead local servers or offline networks fail in ms/2.5s."""
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname
    if not host:
        return
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    connect_timeout = _env_float("LLM_WORKER_CONNECT_TIMEOUT", DEFAULT_CONNECT_TIMEOUT_SEC)
    try:
        with socket.create_connection((host, port), timeout=connect_timeout):
            return
    except ConnectionRefusedError as exc:
        if _breaker_key(backend) == "local":
            err = BackendUnavailableError(
                backend=backend,
                error_code="local_server_not_running",
                message=f"Local LLM server is not running at {host}:{port} (connection refused).",
                cooldown_sec=COOLDOWN_LOCAL_DOWN_SEC,
            )
        else:
            err = BackendUnavailableError(
                backend=backend,
                error_code="connection_refused",
                message=f"Connection refused by {host}:{port}.",
                cooldown_sec=COOLDOWN_TRANSIENT_SEC,
            )
        _trip_breaker(
            backend,
            error_code=err.error_code,
            message=err.message,
            cooldown_sec=err.cooldown_sec,
        )
        raise err from exc
    except (socket.timeout, TimeoutError) as exc:
        err = BackendUnavailableError(
            backend=backend,
            error_code="connect_timeout",
            message=f"Timed out connecting to {host}:{port} after {connect_timeout}s.",
            cooldown_sec=COOLDOWN_TRANSIENT_SEC,
        )
        _trip_breaker(
            backend,
            error_code=err.error_code,
            message=err.message,
            cooldown_sec=err.cooldown_sec,
        )
        raise err from exc
    except OSError as exc:
        err = BackendUnavailableError(
            backend=backend,
            error_code="connection_failed",
            message=f"Cannot reach {host}:{port}: {exc}",
            cooldown_sec=COOLDOWN_TRANSIENT_SEC,
        )
        _trip_breaker(
            backend,
            error_code=err.error_code,
            message=err.message,
            cooldown_sec=err.cooldown_sec,
        )
        raise err from exc


def _resolve_workspace_root(requested_root: str | None) -> Path:
    pinned = os.environ.get("LLM_WORKER_WORKSPACE_ROOT", "").strip()
    if pinned:
        root = Path(pinned).expanduser().resolve()
        if requested_root:
            req = Path(requested_root).expanduser().resolve()
            if req != root and root not in req.parents:
                raise ValueError("workspace_root is outside pinned LLM_WORKER_WORKSPACE_ROOT")
            return req
        return root
    if requested_root:
        return Path(requested_root).expanduser().resolve()
    return Path.cwd().resolve()


def _is_sensitive_path(path: Path) -> bool:
    name = path.name.lower()
    if name in BLOCKED_FILENAMES or name.startswith(".env."):
        return True
    if path.suffix.lower() in BLOCKED_EXTENSIONS:
        return True
    parts = [p.lower() for p in path.parts]
    if ".git" in parts and name in {"config", "credentials"}:
        return True
    return False


def _resolve_confined_path(root: Path, raw_path: str) -> Path:
    if not raw_path or not raw_path.strip():
        raise ValueError("Empty file path")
    candidate = Path(raw_path.strip())
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError(f"Path escapes workspace root: {raw_path!r}")
    if _is_sensitive_path(resolved):
        raise ValueError(f"Refusing access to sensitive file: {raw_path!r}")
    return resolved


def _parse_file_spec(spec: str) -> tuple[str, int | None, int | None]:
    """Parse 'path/to/file.py' or 'path/to/file.py:10-80'."""
    match = re.match(r"^(.*):(\d+)-(\d+)$", spec.strip())
    if not match:
        return spec.strip(), None, None
    start = int(match.group(2))
    end = int(match.group(3))
    if start < 1 or end < start:
        raise ValueError(f"Invalid line range in {spec!r}")
    return match.group(1), start, end


def _read_input_files(root: Path, specs: list[str], max_total_bytes: int) -> tuple[str, list[dict[str, Any]]]:
    if not specs:
        return "", []
    chunks: list[str] = []
    meta: list[dict[str, Any]] = []
    total_bytes = 0

    for spec in specs:
        raw_path, start_line, end_line = _parse_file_spec(spec)
        resolved = _resolve_confined_path(root, raw_path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Input file not found: {raw_path!r}")
        raw_text = resolved.read_text(encoding="utf-8", errors="replace")
        lines = raw_text.splitlines()
        if start_line is not None and end_line is not None:
            selected = lines[start_line - 1 : end_line]
            content = "\n".join(selected)
            label = f"{resolved.relative_to(root)}:{start_line}-{min(end_line, len(lines))}"
        else:
            content = raw_text
            label = str(resolved.relative_to(root))

        size = len(content.encode("utf-8"))
        total_bytes += size
        if total_bytes > max_total_bytes:
            raise ValueError(
                f"Combined input files exceed limit ({max_total_bytes} bytes). "
                "Use line ranges like 'file.py:1-200' or pass fewer files."
            )
        chunks.append(f"=== FILE: {label} ===\n{content}\n=== END FILE ===")
        meta.append({"file": label, "bytes": size, "lines": len(content.splitlines())})

    return "\n\n".join(chunks), meta


def extract_code_block(text: str) -> str:
    """Extract the primary fenced code block if the response is wrapped in markdown fences."""
    stripped = text.strip()
    full_match = re.match(r"^```[a-zA-Z0-9_+-]*\r?\n(.*?)\r?\n```\s*$", stripped, flags=re.S)
    if full_match:
        return full_match.group(1) + "\n"
    blocks = re.findall(r"```[a-zA-Z0-9_+-]*\r?\n(.*?)\r?\n```", stripped, flags=re.S)
    if len(blocks) == 1:
        return blocks[0] + "\n"
    return text


def _write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".llm-worker-", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _resolve_backend(backend: str, model_override: str | None) -> tuple[str, str, str, bool]:
    """Return (base_url, api_key, model, is_deepseek)."""
    name = (backend or "").strip().lower()
    allow_lan = os.environ.get("LOCAL_LLM_ALLOW_LAN", "").strip() == "1"

    open_state = _check_breaker(name)
    if open_state is not None:
        raise BackendUnavailableError(
            backend=name,
            error_code="circuit_open",
            message=(
                f"Backend '{name}' is temporarily bypassed ({open_state['error_code']}: "
                f"{open_state['message']}). Cooldown remaining: {open_state['cooldown_remaining_sec']}s."
            ),
            http_status=open_state.get("http_status"),
            cooldown_sec=open_state["cooldown_remaining_sec"],
        )

    if name in {"deepseek", "deepseek_flash", "deepseek-flash"}:
        api_key, key_src = _get_secret("DEEPSEEK_API_KEY")
        if not api_key:
            raise BackendUnavailableError(
                backend=name,
                error_code="missing_api_key",
                message=(
                    f"DEEPSEEK_API_KEY is not configured (source={key_src}; set env DEEPSEEK_API_KEY "
                    f"or add it to {_secrets_file_path()})."
                ),
            )
        base_url = _validate_base_url(
            os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_DEEPSEEK_BASE_URL),
            allow_local_http=False,
        )
        model = (
            model_override
            or os.environ.get("DEEPSEEK_FLASH_MODEL")
            or os.environ.get("DEEPSEEK_MODEL")
            or DEFAULT_DEEPSEEK_FLASH_MODEL
        ).strip()
        return base_url, api_key, model, True

    if name in {"deepseek_pro", "deepseek-pro", "deepseek_reasoner", "deepseek-reasoner"}:
        api_key, key_src = _get_secret("DEEPSEEK_API_KEY")
        if not api_key:
            raise BackendUnavailableError(
                backend=name,
                error_code="missing_api_key",
                message=(
                    f"DEEPSEEK_API_KEY is not configured (source={key_src}; set env DEEPSEEK_API_KEY "
                    f"or add it to {_secrets_file_path()})."
                ),
            )
        base_url = _validate_base_url(
            os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_DEEPSEEK_BASE_URL),
            allow_local_http=False,
        )
        model = (
            model_override
            or os.environ.get("DEEPSEEK_PRO_MODEL")
            or DEFAULT_DEEPSEEK_PRO_MODEL
        ).strip()
        return base_url, api_key, model, True

    if name == "local":
        base_url = _validate_base_url(
            os.environ.get("LOCAL_LLM_BASE_URL", DEFAULT_LOCAL_BASE_URL),
            allow_local_http=True,
            allow_lan=allow_lan,
        )
        api_key, _ = _get_secret("LOCAL_LLM_API_KEY")
        _tcp_preflight(base_url, name)
        model = (model_override or os.environ.get("LOCAL_LLM_MODEL", "")).strip()
        if not model:
            discovered = _discover_models(base_url, api_key, timeout=3)
            if not discovered:
                err = BackendUnavailableError(
                    backend=name,
                    error_code="local_no_models",
                    message=(
                        f"Local LLM server responded at {base_url} but no models were listed "
                        "at /models and LOCAL_LLM_MODEL is unset."
                    ),
                    cooldown_sec=COOLDOWN_LOCAL_DOWN_SEC,
                )
                _trip_breaker(
                    name,
                    error_code=err.error_code,
                    message=err.message,
                    cooldown_sec=err.cooldown_sec,
                )
                raise err
            model = discovered[0]
        return base_url, api_key, model, False

    raise ValueError(
        f"Unknown backend {backend!r}. Expected one of: 'deepseek', 'deepseek_pro', 'local'."
    )


def _discover_models(base_url: str, api_key: str, timeout: float = 3.0) -> list[str]:
    endpoint = base_url.rstrip("/") + "/models"
    req = urllib.request.Request(endpoint, method="GET")
    req.add_header("Accept", "application/json")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return []
    models: list[str] = []
    for item in data.get("data", []) if isinstance(data, dict) else []:
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            models.append(item["id"])
    return models


def _classify_http_error(backend: str, status_code: int, err_body: str) -> BackendUnavailableError:
    low = err_body.lower()
    if status_code == 402 or "insufficient balance" in low or "insufficient_balance" in low:
        return BackendUnavailableError(
            backend=backend,
            error_code="insufficient_balance",
            message=f"Backend '{backend}' returned HTTP {status_code} (Insufficient Balance / out of credit): {err_body}",
            http_status=status_code,
            cooldown_sec=COOLDOWN_BILLING_OR_AUTH_SEC,
        )
    if status_code == 401:
        return BackendUnavailableError(
            backend=backend,
            error_code="auth_failed",
            message=f"Backend '{backend}' returned HTTP 401 (Authentication failed — check API key): {err_body}",
            http_status=status_code,
            cooldown_sec=COOLDOWN_BILLING_OR_AUTH_SEC,
        )
    if status_code == 429:
        return BackendUnavailableError(
            backend=backend,
            error_code="rate_limited",
            message=f"Backend '{backend}' returned HTTP 429 (Rate limit reached): {err_body}",
            http_status=status_code,
            cooldown_sec=COOLDOWN_TRANSIENT_SEC,
        )
    if status_code in {500, 502, 503, 504}:
        code = "server_overloaded" if status_code == 503 else "upstream_server_error"
        return BackendUnavailableError(
            backend=backend,
            error_code=code,
            message=f"Backend '{backend}' returned HTTP {status_code}: {err_body}",
            http_status=status_code,
            cooldown_sec=COOLDOWN_TRANSIENT_SEC,
        )
    return BackendUnavailableError(
        backend=backend,
        error_code=f"http_{status_code}",
        message=f"Backend '{backend}' returned HTTP {status_code}: {err_body}",
        http_status=status_code,
        cooldown_sec=0,
    )


def _call_chat_completions(
    *,
    backend: str,
    base_url: str,
    api_key: str,
    model: str,
    is_deepseek: bool,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float | None,
    thinking: bool | None,
    reasoning_effort: str | None,
    timeout: int,
) -> dict[str, Any]:
    _tcp_preflight(base_url, backend)

    endpoint = base_url.rstrip("/") + "/chat/completions"
    messages: list[dict[str, str]] = []
    if system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    messages.append({"role": "user", "content": user_prompt})

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": False,
    }

    # DeepSeek V4 thinking mode control (https://api-docs.deepseek.com/guides/thinking_mode):
    # thinking: {"type": "enabled" | "disabled"}, reasoning_effort: "low" | "high" | "max"
    if is_deepseek:
        if thinking is not None:
            payload["thinking"] = {"type": "enabled" if thinking else "disabled"}
        if reasoning_effort:
            eff = reasoning_effort.strip().lower()
            if eff in {"low", "high", "max"}:
                payload["reasoning_effort"] = eff

    if temperature is not None:
        # DeepSeek thinking mode ignores temperature; safe to omit when explicitly thinking=True.
        if not (is_deepseek and thinking is True):
            payload["temperature"] = temperature

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(endpoint, data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Accept", "application/json")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")

    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:400]
        if api_key:
            err_body = err_body.replace(api_key, "[REDACTED]")
        classified = _classify_http_error(backend, exc.code, err_body)
        _trip_breaker(
            backend,
            error_code=classified.error_code,
            message=classified.message,
            cooldown_sec=classified.cooldown_sec,
            http_status=classified.http_status,
        )
        raise classified from exc
    except (socket.timeout, TimeoutError) as exc:
        classified = BackendUnavailableError(
            backend=backend,
            error_code="timeout",
            message=f"Backend '{backend}' timed out after {timeout}s.",
            cooldown_sec=COOLDOWN_TRANSIENT_SEC,
        )
        _trip_breaker(
            backend,
            error_code=classified.error_code,
            message=classified.message,
            cooldown_sec=classified.cooldown_sec,
        )
        raise classified from exc
    except urllib.error.URLError as exc:
        reason = exc.reason
        if isinstance(reason, (socket.timeout, TimeoutError)):
            code = "timeout"
            msg = f"Backend '{backend}' timed out after {timeout}s."
            cooldown = COOLDOWN_TRANSIENT_SEC
        elif isinstance(reason, ConnectionRefusedError) and _breaker_key(backend) == "local":
            code = "local_server_not_running"
            msg = f"Local LLM server is not running ({endpoint}): connection refused."
            cooldown = COOLDOWN_LOCAL_DOWN_SEC
        else:
            code = "connection_failed"
            msg = f"Upstream connection failed ({endpoint}): {reason}"
            cooldown = COOLDOWN_TRANSIENT_SEC
        classified = BackendUnavailableError(
            backend=backend,
            error_code=code,
            message=msg,
            cooldown_sec=cooldown,
        )
        _trip_breaker(
            backend,
            error_code=classified.error_code,
            message=classified.message,
            cooldown_sec=classified.cooldown_sec,
        )
        raise classified from exc

    elapsed_ms = int((time.monotonic() - t0) * 1000)
    doc = json.loads(raw)
    choices = doc.get("choices") or []
    if not choices:
        raise BackendUnavailableError(
            backend=backend,
            error_code="empty_response",
            message="Upstream returned no choices.",
            cooldown_sec=0,
        )
    msg = choices[0].get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    usage = doc.get("usage") or {}
    return {
        "content": content,
        "reasoning_content": reasoning,
        "model": doc.get("model") or model,
        "usage": {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
            "cached_tokens": (
                (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                or usage.get("prompt_cache_hit_tokens")
            ),
        },
        "elapsed_ms": elapsed_ms,
    }


def _candidate_backends(primary: str, fallback_arg: str | None) -> list[str]:
    candidates = [primary]
    fb = (fallback_arg if fallback_arg is not None else os.environ.get("LLM_WORKER_FALLBACK_BACKEND", "")).strip().lower()
    if fb and fb != "none" and fb != primary.strip().lower():
        candidates.append(fb)
    return candidates


def _format_bypass_response(failures: list[BackendUnavailableError]) -> dict[str, Any]:
    primary_err = failures[0]
    hint_map = {
        "insufficient_balance": "DeepSeek API is out of balance (HTTP 402).",
        "auth_failed": "DeepSeek API key is invalid or unauthorized (HTTP 401).",
        "missing_api_key": "DEEPSEEK_API_KEY is not configured.",
        "local_server_not_running": "Local LLM server (Ollama/LM Studio/vLLM) is not running.",
        "local_no_models": "Local LLM server has no loaded models.",
        "rate_limited": "Worker backend hit rate limit (HTTP 429).",
        "server_overloaded": "Worker backend is overloaded (HTTP 503).",
        "timeout": "Worker backend timed out.",
        "connect_timeout": "Worker backend connection timed out.",
        "circuit_open": "Worker backend is in cooldown after a recent failure.",
    }
    short_reason = hint_map.get(primary_err.error_code, primary_err.message)
    return {
        "ok": False,
        "bypass": True,
        "should_retry": False,
        "backend": primary_err.backend,
        "error_code": primary_err.error_code,
        "http_status": primary_err.http_status,
        "message": primary_err.message,
        "cooldown_remaining_sec": primary_err.cooldown_sec,
        "attempted_backends": [
            {
                "backend": f.backend,
                "error_code": f.error_code,
                "http_status": f.http_status,
                "message": f.message,
            }
            for f in failures
        ],
        "action_for_main_agent": (
            f"BYPASS IMMEDIATELY (do NOT retry or wait): {short_reason} "
            "Complete this task directly yourself and add a brief 1-line note to the user explaining why the worker was skipped."
        ),
    }


def _execute_with_fallback(
    *,
    primary_backend: str,
    fallback_backend: str | None,
    model_override: str | None,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float | None,
    thinking: bool | None,
    reasoning_effort: str | None,
    timeout: int,
) -> tuple[str | None, dict[str, Any] | None, list[BackendUnavailableError]]:
    failures: list[BackendUnavailableError] = []
    candidates = _candidate_backends(primary_backend, fallback_backend)
    for idx, cand in enumerate(candidates):
        try:
            # Only apply model_override to the primary backend, not a different fallback backend.
            cand_model_override = model_override if idx == 0 else None
            base_url, api_key, model, is_deepseek = _resolve_backend(cand, cand_model_override)
            res = _call_chat_completions(
                backend=cand,
                base_url=base_url,
                api_key=api_key,
                model=model,
                is_deepseek=is_deepseek,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                thinking=thinking,
                reasoning_effort=reasoning_effort,
                timeout=timeout,
            )
            return cand, res, failures
        except BackendUnavailableError as exc:
            failures.append(exc)
            continue
    return None, None, failures


TOOLS: list[dict[str, Any]] = [
    {
        "name": "llm_list_backends",
        "description": (
            "Check which external/local LLM backends (deepseek -> deepseek-flash, "
            "deepseek_pro -> deepseek-v4-pro, local -> Ollama/LM Studio/vLLM) are "
            "configured, reachable, and whether any circuit breaker is currently open."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "reset_breaker": {
                    "type": "boolean",
                    "default": False,
                    "description": "Set true to clear circuit-breaker cooldowns (e.g. after topping up balance or starting Ollama).",
                }
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "llm_delegate_files",
        "description": (
            "Token-efficient pass-by-reference delegation to DeepSeek (deepseek-flash / "
            "deepseek-v4-pro) or a local LLM. Reads `input_files` directly from disk and "
            "optionally writes directly to `output_file`. Fails fast and returns "
            "`bypass: true` if the backend is out of balance, unreachable, or not running."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "backend": {
                    "type": "string",
                    "enum": ["deepseek", "deepseek_pro", "local"],
                    "description": "Target backend: 'deepseek' (deepseek-flash), 'deepseek_pro' (deepseek-v4-pro), or 'local'.",
                },
                "fallback_backend": {
                    "type": "string",
                    "enum": ["none", "deepseek", "deepseek_pro", "local"],
                    "description": "Optional fallback backend if the primary backend is unavailable.",
                },
                "task": {
                    "type": "string",
                    "description": "Clear, self-contained instruction for the worker LLM.",
                },
                "input_files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Workspace-relative file paths to read directly from disk. "
                        "Supports optional line ranges like 'src/app.py:1-150'."
                    ),
                },
                "output_file": {
                    "type": "string",
                    "description": (
                        "Optional workspace-relative path to write the worker output directly "
                        "to disk (returns only compact metadata to the main agent)."
                    ),
                },
                "overwrite": {
                    "type": "boolean",
                    "default": False,
                    "description": "Set true to allow overwriting an existing output_file.",
                },
                "extract_code_block": {
                    "type": "boolean",
                    "default": False,
                    "description": "When writing output_file, strip surrounding markdown code fences.",
                },
                "thinking": {
                    "type": "boolean",
                    "description": "DeepSeek only: enable/disable thinking mode (default follows DeepSeek API: enabled).",
                },
                "reasoning_effort": {
                    "type": "string",
                    "enum": ["low", "high", "max"],
                    "description": "DeepSeek only: reasoning effort level when thinking is enabled.",
                },
                "system_prompt": {
                    "type": "string",
                    "description": "Optional custom system prompt for the worker LLM.",
                },
                "model": {
                    "type": "string",
                    "description": "Optional model override for the chosen backend.",
                },
                "workspace_root": {
                    "type": "string",
                    "description": "Optional workspace root directory (defaults to server cwd or LLM_WORKER_WORKSPACE_ROOT).",
                },
                "max_tokens": {
                    "type": "integer",
                    "default": 4096,
                    "description": "Maximum completion tokens.",
                },
                "temperature": {
                    "type": "number",
                    "description": "Optional sampling temperature.",
                },
            },
            "required": ["backend", "task"],
            "additionalProperties": False,
        },
    },
    {
        "name": "llm_ask",
        "description": (
            "Send a short text-only prompt (no file I/O) to DeepSeek or a local LLM. "
            "Fails fast and returns `bypass: true` if the backend is unavailable."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "backend": {
                    "type": "string",
                    "enum": ["deepseek", "deepseek_pro", "local"],
                    "description": "Target backend: 'deepseek' (deepseek-flash), 'deepseek_pro' (deepseek-v4-pro), or 'local'.",
                },
                "fallback_backend": {
                    "type": "string",
                    "enum": ["none", "deepseek", "deepseek_pro", "local"],
                    "description": "Optional fallback backend if the primary backend is unavailable.",
                },
                "prompt": {
                    "type": "string",
                    "description": "Short prompt to send to the worker LLM.",
                },
                "thinking": {
                    "type": "boolean",
                    "description": "DeepSeek only: enable/disable thinking mode.",
                },
                "reasoning_effort": {
                    "type": "string",
                    "enum": ["low", "high", "max"],
                    "description": "DeepSeek only: reasoning effort level.",
                },
                "system_prompt": {
                    "type": "string",
                    "description": "Optional system prompt.",
                },
                "model": {
                    "type": "string",
                    "description": "Optional model override.",
                },
                "max_tokens": {
                    "type": "integer",
                    "default": 2048,
                },
                "temperature": {
                    "type": "number",
                },
            },
            "required": ["backend", "prompt"],
            "additionalProperties": False,
        },
    },
]


def _handle_list_backends(args: dict[str, Any]) -> dict[str, Any]:
    if bool(args.get("reset_breaker", False)):
        _clear_breaker()

    allow_lan = os.environ.get("LOCAL_LLM_ALLOW_LAN", "").strip() == "1"
    ds_key, ds_key_source = _get_secret("DEEPSEEK_API_KEY")
    ds_configured = bool(ds_key)
    local_key, _ = _get_secret("LOCAL_LLM_API_KEY")
    local_url = os.environ.get("LOCAL_LLM_BASE_URL", DEFAULT_LOCAL_BASE_URL).strip()
    local_models: list[str] = []
    local_reachable = False
    try:
        validated = _validate_base_url(local_url, allow_local_http=True, allow_lan=allow_lan)
        parsed = urllib.parse.urlparse(validated)
        if parsed.hostname:
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            with socket.create_connection((parsed.hostname, port), timeout=1.0):
                local_models = _discover_models(validated, local_key, timeout=2.0)
                local_reachable = True
    except Exception:
        pass

    return {
        "deepseek": {
            "configured": ds_configured,
            "key_source": ds_key_source,
            "base_url": os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_DEEPSEEK_BASE_URL),
            "flash_model": os.environ.get("DEEPSEEK_FLASH_MODEL") or os.environ.get("DEEPSEEK_MODEL") or DEFAULT_DEEPSEEK_FLASH_MODEL,
            "pro_model": os.environ.get("DEEPSEEK_PRO_MODEL") or DEFAULT_DEEPSEEK_PRO_MODEL,
            "circuit_breaker": _check_breaker("deepseek"),
        },
        "local": {
            "base_url": local_url,
            "configured_model": os.environ.get("LOCAL_LLM_MODEL", ""),
            "reachable": local_reachable,
            "discovered_models": local_models[:20],
            "circuit_breaker": _check_breaker("local"),
        },
        "secrets_file": str(_secrets_file_path()),
        "default_fallback_backend": os.environ.get("LLM_WORKER_FALLBACK_BACKEND", "none") or "none",
        "workspace_root": str(_resolve_workspace_root(None)),
    }


def _handle_delegate_files(args: dict[str, Any]) -> dict[str, Any]:
    backend = str(args.get("backend", ""))
    task = str(args.get("task", "")).strip()
    if not task:
        raise ValueError("`task` is required and must be non-empty")

    root = _resolve_workspace_root(args.get("workspace_root"))
    input_specs = args.get("input_files") or []
    if not isinstance(input_specs, list) or not all(isinstance(x, str) for x in input_specs):
        raise ValueError("`input_files` must be a list of file path strings")

    output_rel = args.get("output_file")
    output_path: Path | None = None
    if output_rel is not None and str(output_rel).strip():
        output_path = _resolve_confined_path(root, str(output_rel))
        if output_path.exists() and not bool(args.get("overwrite", False)):
            raise FileExistsError(
                f"Output file already exists: {output_rel!r}. Pass overwrite=true to replace it."
            )

    max_input_bytes = _env_int("LLM_WORKER_MAX_INPUT_BYTES", DEFAULT_MAX_INPUT_BYTES)
    files_blob, files_meta = _read_input_files(root, input_specs, max_input_bytes)

    system_prompt = str(args.get("system_prompt") or "").strip()
    if not system_prompt:
        # Keep default system prompt identical regardless of output_file so
        # consecutive calls over the same input_files preserve DeepSeek's
        # prefix KV cache (static prefix first, dynamic task last).
        system_prompt = (
            "You are a precise, concise software engineering worker. "
            "Follow the task instructions strictly and accurately."
        )

    task_section = task
    if output_path is not None:
        task_section += "\n\nOutput requirement: return ONLY the exact target file content without extra commentary."

    if files_blob:
        user_prompt = f"{files_blob}\n\n### TASK\n{task_section}"
    else:
        user_prompt = task_section
    max_tokens = int(args.get("max_tokens") or 4096)
    temperature = args.get("temperature")
    if temperature is not None:
        temperature = float(temperature)
    thinking = args.get("thinking")
    if thinking is not None:
        thinking = bool(thinking)
    reasoning_effort = args.get("reasoning_effort")
    timeout = _env_int("LLM_WORKER_TIMEOUT", DEFAULT_TIMEOUT_SEC)

    used_backend, result, failures = _execute_with_fallback(
        primary_backend=backend,
        fallback_backend=args.get("fallback_backend"),
        model_override=args.get("model"),
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        thinking=thinking,
        reasoning_effort=reasoning_effort,
        timeout=timeout,
    )
    if result is None or used_backend is None:
        return _format_bypass_response(failures)

    content = result["content"]
    fallback_used = used_backend != backend.strip().lower()
    if output_path is not None:
        if bool(args.get("extract_code_block", False)):
            content = extract_code_block(content)
        _write_atomic(output_path, content)
        lines = content.splitlines()
        preview = "\n".join(lines[:15])
        payload: dict[str, Any] = {
            "ok": True,
            "backend": used_backend,
            "fallback_used": fallback_used,
            "model": result["model"],
            "input_files": files_meta,
            "output_file": str(output_path.relative_to(root)),
            "bytes_written": len(content.encode("utf-8")),
            "lines_written": len(lines),
            "preview_first_lines": preview,
            "usage": result["usage"],
            "elapsed_ms": result["elapsed_ms"],
        }
        if failures:
            payload["primary_failure"] = {
                "backend": failures[0].backend,
                "error_code": failures[0].error_code,
                "message": failures[0].message,
            }
        return payload

    max_chars = _env_int("LLM_WORKER_MAX_RESPONSE_CHARS", DEFAULT_MAX_RESPONSE_CHARS)
    truncated = len(content) > max_chars
    if truncated:
        content = content[:max_chars] + "\n...[truncated; use output_file for full output]"

    payload = {
        "ok": True,
        "backend": used_backend,
        "fallback_used": fallback_used,
        "model": result["model"],
        "input_files": files_meta,
        "response": content,
        "truncated": truncated,
        "usage": result["usage"],
        "elapsed_ms": result["elapsed_ms"],
    }
    if failures:
        payload["primary_failure"] = {
            "backend": failures[0].backend,
            "error_code": failures[0].error_code,
            "message": failures[0].message,
        }
    return payload


def _handle_ask(args: dict[str, Any]) -> dict[str, Any]:
    backend = str(args.get("backend", ""))
    prompt = str(args.get("prompt", "")).strip()
    if not prompt:
        raise ValueError("`prompt` is required and must be non-empty")

    system_prompt = str(args.get("system_prompt") or "You are a concise, accurate assistant.")
    max_tokens = int(args.get("max_tokens") or 2048)
    temperature = args.get("temperature")
    if temperature is not None:
        temperature = float(temperature)
    thinking = args.get("thinking")
    if thinking is not None:
        thinking = bool(thinking)
    reasoning_effort = args.get("reasoning_effort")
    timeout = _env_int("LLM_WORKER_TIMEOUT", DEFAULT_TIMEOUT_SEC)

    used_backend, result, failures = _execute_with_fallback(
        primary_backend=backend,
        fallback_backend=args.get("fallback_backend"),
        model_override=args.get("model"),
        system_prompt=system_prompt,
        user_prompt=prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        thinking=thinking,
        reasoning_effort=reasoning_effort,
        timeout=timeout,
    )
    if result is None or used_backend is None:
        return _format_bypass_response(failures)

    payload: dict[str, Any] = {
        "ok": True,
        "backend": used_backend,
        "fallback_used": used_backend != backend.strip().lower(),
        "model": result["model"],
        "response": result["content"],
        "usage": result["usage"],
        "elapsed_ms": result["elapsed_ms"],
    }
    if failures:
        payload["primary_failure"] = {
            "backend": failures[0].backend,
            "error_code": failures[0].error_code,
            "message": failures[0].message,
        }
    return payload


def handle_rpc_request(msg: dict[str, Any]) -> dict[str, Any] | None:
    req_id = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") or {}

    if req_id is None:
        return None

    try:
        if method == "initialize":
            client_ver = params.get("protocolVersion") if isinstance(params, dict) else None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": client_ver or PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                    "instructions": SERVER_INSTRUCTIONS,
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

        if method == "tools/call":
            tool_name = params.get("name")
            tool_args = params.get("arguments") or {}
            if tool_name == "llm_list_backends":
                data = _handle_list_backends(tool_args)
            elif tool_name == "llm_delegate_files":
                data = _handle_delegate_files(tool_args)
            elif tool_name == "llm_ask":
                data = _handle_ask(tool_args)
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Unknown tool: {tool_name}"},
                }
            # Operational bypass responses return isError=False with ok=False & bypass=True
            # so MCP clients/agents do not waste turns auto-retrying dead backends.
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False, indent=2)}],
                    "isError": False,
                },
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }
    except Exception as exc:
        if method == "tools/call":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False),
                        }
                    ],
                    "isError": True,
                },
            }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32603, "message": str(exc)},
        }


def main() -> int:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            err = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            sys.stdout.write(json.dumps(err) + "\n")
            sys.stdout.flush()
            continue

        if not isinstance(msg, dict):
            continue
        resp = handle_rpc_request(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
