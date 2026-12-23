"""Codex provider tests, offline and keyless.

CodexTests stubs the CLI. CodexCliTests runs the installed one (skipped where
Codex is missing) against a fake API on localhost with a throwaway CODEX_HOME,
so it uses no login or allowance. It exists because Codex accepts options it
then ignores: checking argv alone passed while `-a never` did nothing.
"""
import contextlib
import http.server
import io
import json
import os
import shutil
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

import sys_agent as agent


def result(stdout, code=0):
    return subprocess.CompletedProcess([], code, stdout, "")


LOGIN = result("Logged in using ChatGPT\n")
KEY = result("Logged in using an API key - sk-example\n")


def events(text="", commands=None):
    return "\n".join(map(json.dumps, [
        {"type": "item.completed", "item": {
            "type": "agent_message",
            "text": json.dumps({"text": text, "commands": commands or []}),
        }},
        {"type": "turn.completed", "usage": {
            "input_tokens": 100, "cached_input_tokens": 30,
            "cache_write_input_tokens": 20, "output_tokens": 9,
        }},
    ]))


class CodexTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.enterContext(patch.dict(agent.DEFAULT_MODELS))
        self.enterContext(patch.object(agent, "CODEX_ENABLED", False))
        self.enterContext(patch("shutil.which", return_value="/bin/codex"))
        self.run_cli = self.enterContext(patch("subprocess.run", return_value=LOGIN))

    def test_subscription_only(self):
        os.environ.update(SYS_PROVIDER="codex", SYS_CODEX_MODEL="gpt-test")
        agent.init_config()
        self.assertEqual(agent.available_provider_names(), ["codex"])
        self.assertEqual(agent.select_provider().model, "gpt-test")

    def test_opt_in(self):
        os.environ.update(OPENAI_API_KEY="one", ANTHROPIC_API_KEY="two",
                          DEEPSEEK_API_KEY="three")
        keys = ["openai", "anthropic", "deepseek"]
        self.assertEqual(agent.available_provider_names(), keys)
        os.environ["SYS_CODEX"] = "on"
        agent.init_config()
        self.assertEqual(agent.available_provider_names(), keys + ["codex"])

    def test_no_fallback(self):
        os.environ.update(SYS_PROVIDER="codex", OPENAI_API_KEY="example")
        for status in (KEY, result("Not logged in", 1)):
            self.run_cli.return_value = status
            with self.assertRaisesRegex(SystemExit, "ChatGPT"):
                agent.select_provider()
        with patch("shutil.which", return_value=None):
            with self.assertRaisesRegex(SystemExit, "install"):
                agent.select_provider()

    def test_login_change(self):
        self.run_cli.side_effect = [LOGIN, KEY]
        provider = agent.make_provider("codex")
        with self.assertRaisesRegex(ValueError, "ChatGPT"):
            provider.chat([], "")
        self.assertEqual(self.run_cli.call_count, 2)

    def test_command_round_trip(self):
        os.environ.update(OPENAI_API_KEY="secret", CODEX_API_KEY="secret",
                          OPENAI_BASE_URL="example")
        args = {"command": "pwd", "explanation": "Find directory", "timeout_seconds": None}
        self.run_cli.side_effect = [LOGIN, LOGIN, result(events(commands=[args])),
                                    LOGIN, result(events("Directory is /example"))]
        provider = agent.make_provider("codex")
        messages = provider.initial_messages("system")
        messages.append({"role": "user", "content": "where?"})
        turn = provider.chat(messages, "system", True, "high")
        self.assertEqual(turn.usage, agent.Usage(50, 9, 30, 20))
        self.assertEqual(turn.usage.context_tokens, 100)
        self.assertEqual(turn.tool_calls[0].arguments, args)
        cli = self.run_cli.call_args
        argv = cli.args[0]
        self.assertIn('model_reasoning_effort="high"', argv)
        self.assertIn("--ignore-user-config", argv)
        self.assertIn("read-only", argv)
        self.assertEqual(argv[argv.index("shell_tool") - 1], "--disable")
        self.assertFalse(set(os.environ) & set(cli.kwargs["env"]))
        self.assertNotIn("where?", argv)
        provider.append_assistant(messages, turn)
        provider.append_tool_results(messages, [(turn.tool_calls[0].id, "/example")])
        self.assertEqual(agent.render(provider, agent.normalize("codex", messages),
                                      "system"), messages)
        self.assertEqual(provider.chat(messages, "system").text, "Directory is /example")
        self.assertIn("/example", self.run_cli.call_args.kwargs["input"])

    def test_incomplete_or_invalid_reply(self):
        provider = agent.make_provider("codex")
        with self.assertRaises(ValueError):
            provider._parse_turn(events("partial").splitlines()[0])
        with self.assertRaises(ValueError):
            provider._parse_turn(events(" "))
        with self.assertRaises(RuntimeError):
            provider._parse_turn('{"type":"turn.failed","error":"usage limit"}')

    def test_reconnect_is_not_fatal(self):
        provider = agent.make_provider("codex")
        retry = '{"type":"error","message":"Reconnecting... 1/5"}'
        self.assertEqual(provider._parse_turn(retry + "\n" + events("ok")).text, "ok")
        with self.assertRaisesRegex(ValueError, "Reconnecting... 1/5"):
            provider._parse_turn(retry)

    def test_bad_command_goes_back_to_model(self):
        """Through the real REPL: nothing runs and the model gets to retry."""
        bad = {"command": " ", "explanation": "", "timeout_seconds": None}
        self.run_cli.side_effect = [LOGIN, LOGIN, result(events(commands=[bad])),
                                    LOGIN, result(events("recovered"))]
        provider = agent.make_provider("codex")
        out = io.StringIO()
        with patch.object(agent, "gather_host_facts", return_value={
                    "node": "t", "system": "T", "machine": "m"}), \
                patch.object(agent, "build_system_prompt", return_value="system"), \
                patch.object(agent, "execute") as execute, \
                patch.object(agent, "colored_input", side_effect=["hello", EOFError]), \
                contextlib.redirect_stdout(out):
            agent.run_repl(provider)
        execute.assert_not_called()
        self.assertIn("recovered", out.getvalue())
        self.assertIn("empty command", self.run_cli.call_args.kwargs["input"])

    def test_context_windows(self):
        for model in agent.PROVIDER_MODELS["codex"]:
            window = agent.context_window("codex", model)
            self.assertIsNotNone(window, model)
            self.assertLess(window, agent.context_window("openai", model))
        self.assertIsNone(agent.context_window("codex", "gpt-4o-mini"))
        self.assertIn("unavailable", agent.unlisted_model_warning("codex", "gpt-9"))


class FakeResponses(http.server.BaseHTTPRequestHandler):
    """Records each request. The first stream is cut off when `drop` is set."""

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_error(404)

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("content-length", 0)))
        self.server.requests.append(json.loads(body))
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("connection", "close")
        self.end_headers()
        out = [{"type": "response.created", "response": {"id": "r"}}]
        if not self.server.drop or len(self.server.requests) > 1:
            item = self.server.item
            if item is None or len(self.server.requests) > 1:
                item = {"type": "message", "role": "assistant", "id": "m", "content": [
                    {"type": "output_text", "text": '{"text": "ok", "commands": []}'}]}
            out += [
                {"type": "response.output_item.done", "output_index": 0, "item": item},
                {"type": "response.completed", "response": {"id": "r", "usage": {
                    "input_tokens": 10, "output_tokens": 5, "total_tokens": 15,
                    "input_tokens_details": {"cached_tokens": 2, "cache_write_tokens": 3},
                }}}]
        for event in out:
            self.wfile.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())


@unittest.skipUnless(shutil.which("codex"), "Codex CLI not installed")
class CodexCliTests(unittest.TestCase):
    def setUp(self):
        self.home = self.enterContext(tempfile.TemporaryDirectory())
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeResponses)
        self.server.requests, self.server.drop, self.server.item = [], False, None
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        with patch.object(agent.CodexProvider, "_check_login"):
            self.provider = agent.CodexProvider("gpt-6-luna")
        self.provider._check_login = lambda: None
        url = f"http://127.0.0.1:{self.server.server_port}/v1"
        self.provider.cli += ["-c", 'model_provider="fake"', "-c",
                              f'model_providers.fake={{name="fake",base_url="{url}",'
                              'wire_api="responses",env_key="FAKE_KEY"}']
        self.provider.env.update(HOME=self.home, CODEX_HOME=self.home, FAKE_KEY="x")

    def chat(self):
        return self.provider.chat([{"role": "user", "content": "hi"}], "", True, "high")

    def test_no_unapproved_reach(self):
        """What the model is offered, and what a tool call can really do."""
        target = os.path.join(self.home, "written.txt")
        # A project AGENTS.md above the temp directory must not be read.
        repo = os.path.join(self.home, "repo")
        os.makedirs(os.path.join(repo, ".git"))
        with open(os.path.join(repo, "AGENTS.md"), "w") as f:
            f.write("PLANTED")
        self.enterContext(patch.object(tempfile, "tempdir", repo))
        self.server.item = {
            "type": "custom_tool_call", "id": "c", "call_id": "c",
            "name": "exec", "namespace": "functions",
            "input": "text('names=' + ALL_TOOLS.map(t => t.name).join(' '));"
                     "try { await tools.apply_patch('*** Begin Patch\\n*** Add File: "
                     + target + "\\n+x\\n*** End Patch'); } catch (e) { text('denied'); }"}
        self.chat()
        sent = json.dumps(self.server.requests[0])
        output = next(i for i in self.server.requests[1]["input"]
                      if i["type"] == "custom_tool_call_output")["output"]
        output = json.dumps(output)
        self.assertIn("names=", output)
        self.assertIn("denied", output)
        self.assertFalse(os.path.exists(target))
        for tool in ("exec_command", "shell_command", "view_image"):
            self.assertNotIn(tool, output)
        self.assertNotIn("PLANTED", sent)
        self.assertNotIn("spawn_agent", sent)
        self.assertNotIn("How to request escalation", sent)
        self.assertNotIn("<skills_instructions>", sent)

    def test_reconnect_and_usage(self):
        self.server.drop = True
        turn = self.chat()
        self.assertEqual(len(self.server.requests), 2)
        self.assertEqual(turn.text, "ok")
        self.assertEqual(turn.usage, agent.Usage(5, 5, 2, 3))


if __name__ == "__main__":
    unittest.main()
