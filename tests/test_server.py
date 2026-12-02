import http.server
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

SERVER_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVER_DIR))

import server  # noqa: E402


class _MockOpenAIHandler(http.server.BaseHTTPRequestHandler):
    last_request_body = None
    force_status = 200
    force_error_body = ""
    post_count = 0

    def log_message(self, format, *args):  # noqa: A002
        return

    def do_GET(self):
        if self.path.endswith("/models"):
            payload = {"data": [{"id": "mock-coder-7b"}]}
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        _MockOpenAIHandler.post_count += 1
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        req = json.loads(raw.decode("utf-8"))
        _MockOpenAIHandler.last_request_body = req

        if _MockOpenAIHandler.force_status != 200:
            self.send_response(_MockOpenAIHandler.force_status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(_MockOpenAIHandler.force_error_body.encode("utf-8"))
            return

        user_msg = req["messages"][-1]["content"]
        if "WRITE_CODE" in user_msg:
            reply = "```python\ndef add(a, b):\n    return a + b\n```"
        else:
            reply = f"ECHO:{req['model']}:{len(user_msg)}"
        resp = {
            "id": "chatcmpl-test",
            "model": req["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}}],
            "usage": {"prompt_tokens": 25, "completion_tokens": 12, "total_tokens": 37},
        }
        body = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)


def _unused_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TestLLMWorkerMCP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        server._clear_breaker()
        _MockOpenAIHandler.force_status = 200
        _MockOpenAIHandler.force_error_body = ""
        _MockOpenAIHandler.post_count = 0
        _MockOpenAIHandler.last_request_body = None

    def test_extract_code_block(self):
        fenced = "```python\nprint('hi')\n```"
        self.assertEqual(server.extract_code_block(fenced), "print('hi')\n")
        plain = "just text"
        self.assertEqual(server.extract_code_block(plain), "just text")

    def test_path_confinement_and_sensitive_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "ok.py").write_text("x = 1\n", encoding="utf-8")
            (root / ".env").write_text("SECRET=1\n", encoding="utf-8")
            (root / "priv.key").write_text("KEY\n", encoding="utf-8")

            self.assertEqual(server._resolve_confined_path(root, "ok.py"), root / "ok.py")
            with self.assertRaises(ValueError):
                server._resolve_confined_path(root, "../outside.txt")
            with self.assertRaises(ValueError):
                server._resolve_confined_path(root, "/etc/passwd")
            with self.assertRaises(ValueError):
                server._resolve_confined_path(root, ".env")
            with self.assertRaises(ValueError):
                server._resolve_confined_path(root, "priv.key")
            (root / "secrets.env").write_text("DEEPSEEK_API_KEY=sk-nope\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                server._resolve_confined_path(root, "secrets.env")

    def test_secrets_file_loading_and_symlink_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            sec = root / "secrets.env"
            sec.write_text(
                "# DeepSeek key\nexport DEEPSEEK_API_KEY='sk-from-file-123'\nLOCAL_LLM_API_KEY=\"local-tok\"\n",
                encoding="utf-8",
            )
            link = root / "link.env"
            link.symlink_to(sec)

            old_env = os.environ.copy()
            try:
                os.environ.pop("DEEPSEEK_API_KEY", None)
                os.environ["LLM_WORKER_SECRETS_FILE"] = str(sec)

                val, src = server._get_secret("DEEPSEEK_API_KEY")
                self.assertEqual(val, "sk-from-file-123")
                self.assertEqual(src, "secrets_file")

                lval, lsrc = server._get_secret("LOCAL_LLM_API_KEY")
                self.assertEqual(lval, "local-tok")
                self.assertEqual(lsrc, "secrets_file")

                # Env var overrides secrets file
                os.environ["DEEPSEEK_API_KEY"] = "sk-from-env-999"
                val2, src2 = server._get_secret("DEEPSEEK_API_KEY")
                self.assertEqual(val2, "sk-from-env-999")
                self.assertEqual(src2, "env")

                # Symlink secrets file is rejected
                os.environ.pop("DEEPSEEK_API_KEY", None)
                os.environ["LLM_WORKER_SECRETS_FILE"] = str(link)
                val3, src3 = server._get_secret("DEEPSEEK_API_KEY")
                self.assertEqual(val3, "")
                self.assertEqual(src3, "invalid_secrets_file")
            finally:
                os.environ.clear()
                os.environ.update(old_env)

    def test_line_range_reading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "sample.py").write_text("l1\nl2\nl3\nl4\nl5\n", encoding="utf-8")
            blob, meta = server._read_input_files(root, ["sample.py:2-4"], 10_000)
            self.assertIn("l2\nl3\nl4", blob)
            self.assertNotIn("l1", blob)
            self.assertNotIn("l5", blob)
            self.assertEqual(meta[0]["lines"], 3)

    def test_deepseek_official_model_names_and_thinking_payload(self):
        old_env = os.environ.copy()
        try:
            os.environ["DEEPSEEK_API_KEY"] = "sk-test-fake"
            os.environ.pop("DEEPSEEK_FLASH_MODEL", None)
            os.environ.pop("DEEPSEEK_PRO_MODEL", None)
            os.environ.pop("DEEPSEEK_MODEL", None)

            _, _, flash_model, is_ds = server._resolve_backend("deepseek", None)
            self.assertEqual(flash_model, "deepseek-flash")
            self.assertTrue(is_ds)

            _, _, pro_model, is_ds = server._resolve_backend("deepseek_pro", None)
            self.assertEqual(pro_model, "deepseek-v4-pro")
            self.assertTrue(is_ds)

            # Verify thinking + reasoning_effort payload format against mock server
            res = server._call_chat_completions(
                backend="deepseek",
                base_url=f"http://127.0.0.1:{self.port}/v1",
                api_key="sk-test-fake",
                model="deepseek-flash",
                is_deepseek=True,
                system_prompt="sys",
                user_prompt="hello",
                max_tokens=128,
                temperature=0.2,
                thinking=True,
                reasoning_effort="low",
                timeout=10,
            )
            self.assertEqual(res["model"], "deepseek-flash")
            self.assertEqual(_MockOpenAIHandler.last_request_body["thinking"], {"type": "enabled"})
            self.assertEqual(_MockOpenAIHandler.last_request_body["reasoning_effort"], "low")
            self.assertNotIn("temperature", _MockOpenAIHandler.last_request_body)
        finally:
            os.environ.clear()
            os.environ.update(old_env)

    def test_prefix_cache_ordering_files_before_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "mod.py").write_text("VALUE = 42\n", encoding="utf-8")
            old_env = os.environ.copy()
            try:
                os.environ["LOCAL_LLM_BASE_URL"] = f"http://127.0.0.1:{self.port}/v1"
                os.environ["LOCAL_LLM_MODEL"] = "mock-coder-7b"
                os.environ["LLM_WORKER_WORKSPACE_ROOT"] = str(root)

                server._handle_delegate_files(
                    {"backend": "local", "task": "Review this file", "input_files": ["mod.py"]}
                )
                first_msgs = _MockOpenAIHandler.last_request_body["messages"]
                self.assertLess(first_msgs[1]["content"].index("VALUE = 42"), first_msgs[1]["content"].index("Review this file"))

                server._handle_delegate_files(
                    {
                        "backend": "local",
                        "task": "WRITE_CODE tests",
                        "input_files": ["mod.py"],
                        "output_file": "test_mod.py",
                    }
                )
                second_msgs = _MockOpenAIHandler.last_request_body["messages"]
                # System prompt and file prefix stay byte-identical across calls for KV cache hits
                self.assertEqual(first_msgs[0]["content"], second_msgs[0]["content"])
                prefix_marker = "=== END FILE ==="
                self.assertEqual(
                    first_msgs[1]["content"].split(prefix_marker)[0],
                    second_msgs[1]["content"].split(prefix_marker)[0],
                )
            finally:
                os.environ.clear()
                os.environ.update(old_env)

    def test_http_402_insufficient_balance_bypass_and_circuit_breaker(self):
        _MockOpenAIHandler.force_status = 402
        _MockOpenAIHandler.force_error_body = '{"error":{"message":"Insufficient Balance"}}'

        # First call hits upstream, gets 402, trips circuit breaker
        with self.assertRaises(server.BackendUnavailableError) as ctx:
            server._call_chat_completions(
                backend="deepseek",
                base_url=f"http://127.0.0.1:{self.port}/v1",
                api_key="sk-test-fake",
                model="deepseek-flash",
                is_deepseek=True,
                system_prompt="",
                user_prompt="hi",
                max_tokens=64,
                temperature=None,
                thinking=None,
                reasoning_effort=None,
                timeout=10,
            )
        self.assertEqual(ctx.exception.error_code, "insufficient_balance")
        self.assertEqual(ctx.exception.http_status, 402)
        self.assertEqual(_MockOpenAIHandler.post_count, 1)

        # Second call via _handle_ask fails fast via circuit breaker WITHOUT hitting upstream
        out = server._handle_ask({"backend": "deepseek", "prompt": "hi again"})
        self.assertFalse(out["ok"])
        self.assertTrue(out["bypass"])
        self.assertFalse(out["should_retry"])
        self.assertEqual(out["error_code"], "circuit_open")
        self.assertEqual(_MockOpenAIHandler.post_count, 1)

        # Resetting breaker via llm_list_backends clears cooldown
        status = server._handle_list_backends({"reset_breaker": True})
        self.assertIsNone(status["deepseek"]["circuit_breaker"])

    def test_local_server_not_running_fails_fast(self):
        dead_port = _unused_loopback_port()
        old_env = os.environ.copy()
        try:
            os.environ["LOCAL_LLM_BASE_URL"] = f"http://127.0.0.1:{dead_port}/v1"
            os.environ["LOCAL_LLM_MODEL"] = "qwen2.5-coder:7b"
            t0 = time.monotonic()
            out = server._handle_ask({"backend": "local", "prompt": "hello"})
            elapsed = time.monotonic() - t0

            self.assertLess(elapsed, 1.0)
            self.assertFalse(out["ok"])
            self.assertTrue(out["bypass"])
            self.assertEqual(out["error_code"], "local_server_not_running")
            self.assertIn("BYPASS IMMEDIATELY", out["action_for_main_agent"])
        finally:
            os.environ.clear()
            os.environ.update(old_env)

    def test_automatic_fallback_from_deepseek_to_local(self):
        old_env = os.environ.copy()
        try:
            os.environ["DEEPSEEK_API_KEY"] = ""  # missing key -> triggers fallback
            os.environ["LLM_WORKER_SECRETS_FILE"] = "/nonexistent/llm-worker-mcp-test-secrets.env"
            os.environ["LOCAL_LLM_BASE_URL"] = f"http://127.0.0.1:{self.port}/v1"
            os.environ["LOCAL_LLM_MODEL"] = ""
            out = server._handle_ask(
                {
                    "backend": "deepseek",
                    "fallback_backend": "local",
                    "prompt": "hello fallback",
                }
            )
            self.assertTrue(out["ok"])
            self.assertEqual(out["backend"], "local")
            self.assertTrue(out["fallback_used"])
            self.assertEqual(out["model"], "mock-coder-7b")
            self.assertEqual(out["primary_failure"]["error_code"], "missing_api_key")
        finally:
            os.environ.clear()
            os.environ.update(old_env)

    def test_stdio_end_to_end_delegate_and_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "src.py").write_text("def sub(a, b):\n    return a - b\n", encoding="utf-8")

            env = os.environ.copy()
            env["LOCAL_LLM_BASE_URL"] = f"http://127.0.0.1:{self.port}/v1"
            env["LOCAL_LLM_MODEL"] = ""
            env["LLM_WORKER_WORKSPACE_ROOT"] = str(root)

            requests = [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "llm_list_backends", "arguments": {}}},
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "llm_delegate_files",
                        "arguments": {
                            "backend": "local",
                            "task": "WRITE_CODE add function",
                            "input_files": ["src.py"],
                            "output_file": "out/add.py",
                            "extract_code_block": True,
                        },
                    },
                },
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {
                        "name": "llm_delegate_files",
                        "arguments": {
                            "backend": "local",
                            "task": "WRITE_CODE again",
                            "output_file": "out/add.py",
                            "overwrite": False,
                        },
                    },
                },
            ]

            proc = subprocess.run(
                [sys.executable, str(SERVER_DIR / "server.py")],
                input="\n".join(json.dumps(r) for r in requests) + "\n",
                text=True,
                capture_output=True,
                env=env,
                timeout=15,
                check=True,
            )
            responses = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
            self.assertEqual(len(responses), 5)

            self.assertEqual(responses[0]["result"]["serverInfo"]["name"], "llm-worker-mcp")
            tool_names = [t["name"] for t in responses[1]["result"]["tools"]]
            self.assertEqual(tool_names, ["llm_list_backends", "llm_delegate_files", "llm_ask"])
            backends = json.loads(responses[2]["result"]["content"][0]["text"])
            self.assertEqual(backends["deepseek"]["flash_model"], "deepseek-flash")
            self.assertEqual(backends["deepseek"]["pro_model"], "deepseek-v4-pro")
            self.assertTrue(backends["local"]["reachable"])
            self.assertIn("mock-coder-7b", backends["local"]["discovered_models"])

            delegate_res = json.loads(responses[3]["result"]["content"][0]["text"])
            self.assertTrue(delegate_res["ok"])
            self.assertEqual(delegate_res["output_file"], "out/add.py")
            self.assertEqual((root / "out" / "add.py").read_text(encoding="utf-8"), "def add(a, b):\n    return a + b\n")

            self.assertTrue(responses[4]["result"]["isError"])
            err_res = json.loads(responses[4]["result"]["content"][0]["text"])
            self.assertIn("already exists", err_res["error"])


if __name__ == "__main__":
    unittest.main()
