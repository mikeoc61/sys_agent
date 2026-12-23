"""Offline Codex CLI contract and provider selection tests."""
import json
import os
import subprocess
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
            "input_tokens": 100, "cached_input_tokens": 30, "output_tokens": 9,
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
        self.assertEqual(turn.usage, agent.Usage(70, 9, 30))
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
            provider._parse_turn(events(commands=[{"command": 1}]))
        with self.assertRaises(RuntimeError):
            provider._parse_turn('{"type":"turn.failed","error":"usage limit"}')


if __name__ == "__main__":
    unittest.main()
