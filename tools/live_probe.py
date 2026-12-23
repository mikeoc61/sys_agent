#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = [
#     "openai>=3.19",
#     "anthropic>=1.8,<2.0",
#     "gnureadline>=8.1; sys_platform != 'win32'",
# ]
# ///
"""
live_probe.py — live Anthropic API contract probe for sys_agent thinking routing.

Drives the real AnthropicProvider.chat() tool loop against the API. Proposed
commands are NEVER executed: every run_command call is answered with a canned
tool result, so nothing touches the host and the approval gate is not bypassed.

Checks:
  sonnet55_off     claude-sonnet-5-5, /thinking off: every request carries
                   thinking=between_tools via extra_body, no output_config, the
                   4096 non-streaming path; multi-turn tool replay with no 400.
  sonnet55_toggle  claude-sonnet-5-5 on(xhigh) -> off -> on(xhigh) over one
                   growing history: no 400 at any mode switch.
  haiku55_off      claude-haiku-5-5, /thinking off: thinking=disabled, no effort.
  haiku55_on       claude-haiku-5-5, /thinking on (high): adaptive, streamed.
  haiku45_off      claude-haiku-4-5-20251001 baseline for token comparison.
  fable52_off      claude-fable-5-2, /thinking off: always-on model, so NO
                   thinking field and no effort, on the thinking-sized cap and
                   streaming path; status reads "on (always on ...)".
  fable52_toggle   claude-fable-5-2 on(low) -> off -> on(low) over one history.
  fable52_rollback claude-fable-5-2: the second turn is rolled back whole (the
                   REPL's Ctrl-C / refusal path, `del messages[turn_start:]`)
                   and a third is sent. Fable 5.2 enforces the history-editing
                   check on every account; a trailing removal must not 400.
  opus56_off, sonnet56_off
                   Claude 5.6, /thinking off: thinking cannot be turned off, so
                   the same shape as fable52_off.
  opus56_toggle, sonnet56_toggle
                   on(high) -> off -> on(xhigh) over one history.
  opus56_roundtrip, sonnet56_roundtrip
                   5.6 on(high), a second turn rolled back whole, a third turn
                   after /model claude-haiku-5-5 (off), a fourth back on 5.6
                   (off). Every request's messages must extend what was sent
                   before, thinking blocks included. Then a control: the same
                   history with an edited system prompt must 400, which shows
                   the prefix check was live and the clean run means something.
  ds_flash_on      deepseek-flash, /thinking on (high): enabled+reasoning_effort
                   on every request; reasoning_content replays with no 400.
  ds_flash_off     deepseek-flash, /thinking off: thinking=disabled on every
                   request, no reasoning_effort.
  ds_flash_toggle  deepseek-flash on(max) -> off -> on(low) over one history.
  ds_legacy_toggle deepseek-v4-flash (retired name): same toggle; response
                   `model` must show the server-routed deepseek-flash.
  oai_luna_off     gpt-6-luna on the Responses API, /thinking off: every
                   request reasoning.effort "none", no summary; system prompt
                   as the first input item (a developer message), never in
                   `instructions`; the prompt cache covers the previous request.
  oai_sol61_off    gpt-6.1-sol, /thinking off: effort "low" (it rejects
                   "none"); status reads "on (always on ...)".
  oai_sol61_toggle gpt-6.1-sol on(high) -> off -> on(xhigh) over one history:
                   reasoning items replayed across effort changes, no 400.
  oai_astra_on     gpt-6-astra on(low) -> off -> off: tools work on Responses.
  oai_switch       gpt-6.1-sol on(high), then /model gpt-6-luna (off) on the
                   SAME history: the 6.1-sol reasoning items replay to Luna.
  oai_rollback     gpt-6.1-sol: second turn rolled back whole, third sent.
  oai_sol62_off    gpt-6.2-sol, /thinking off: effort "low" (it rejects "none").
                   Same cache check: 6.2 never caches `instructions`.
  oai_sol62_toggle gpt-6.2-sol on(high) -> off -> on(max) over one history.
  oai_switch62     gpt-6.2-sol on(high), then /model gpt-6-luna (off): a
                   downgrade, where 6.2 drops replayed reasoning server-side;
                   it must still not 400.
  oai_rollback62   gpt-6.2-sol on(high) -> off -> off, second turn rolled back
                   whole: the first turn's reasoning items replay on the third
                   (a trailing removal is not the prefix edit 6.2 drops on).
  oai_consult      gpt-6-luna on a history rendered from another provider's
                   transcript (assistant message + function_call items with
                   no ids or reasoning): what /consult sends.
OpenAI checks need OPENAI_API_KEY.
DeepSeek checks need DEEPSEEK_API_KEY and record each response's `model`:
DeepSeek's docs say deepseek-flash is served by V4.1-Flash-1017 but the API
reports only the alias, so the snapshot itself cannot be verified here.

Usage: `uv run tools/live_probe.py [check ...]` from the repo root.
For the Luna and 6.2 Sol cache checks, one read below 90% of the previous
request's input warns. Two or more in the same check fail it.
Writes ~/.local/state/sys_agent/live_probe_results.json (or under $XDG_STATE_HOME). Exit 0 only if every check passes.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
import sys_agent as S

MAX_ITER = 10

PROMPTS = [
    "Check how full the root filesystem is and how long the system has been up, then summarize in two sentences.",
    "Now check memory usage and tell me whether anything looks concerning.",
    "Last one: what kernel version is running?",
    "And how long has it been up? Run uptime again to confirm.",
]

CANNED = {
    "df": "Filesystem      Size  Used Avail Use% Mounted on\n/dev/nvme0n1p2  469G  121G  329G  27% /\n",
    "uptime": " 09:50:12 up 41 days,  3:12,  1 user,  load average: 0.21, 0.18, 0.15\n",
    "free": "               total        used        free      shared  buff/cache   available\nMem:           8.0Gi       2.1Gi       3.4Gi        92Mi       2.6Gi       5.7Gi\nSwap:          2.0Gi          0B       2.0Gi\n",
    "uname": "Linux raspberrypi 6.12.47+rpt-rpi-2712 #1 SMP PREEMPT Debian 1:6.12.47-1+rpt1 aarch64 GNU/Linux\n",
    "cat /proc/meminfo": "MemTotal:        8245680 kB\nMemFree:         3565432 kB\nMemAvailable:    5977104 kB\n",
}


def canned_result(command: str) -> str:
    for key, out in CANNED.items():
        if key in command:
            return S.CmdResult(command, 0, out, "").as_tool_payload()
    return S.CmdResult(command, 0, "(probe: no canned output for this command; answer from the output you already have)\n", "").as_tool_payload()


class Spy:
    """Wrap client.messages.create/stream to record each request's shape."""

    def __init__(self, provider: S.AnthropicProvider) -> None:
        self.requests: list[dict[str, Any]] = []
        self.sent: list[str] = []       # each request's messages, serialized
        msgs = provider.client.messages
        real_create, real_stream = msgs.create, msgs.stream

        def create(**kw: Any) -> Any:
            self._record(kw, streamed=False)
            return real_create(**kw)

        def stream(**kw: Any) -> Any:
            self._record(kw, streamed=True)
            return real_stream(**kw)

        msgs.create = create
        msgs.stream = stream

    def _record(self, kw: dict[str, Any], streamed: bool) -> None:
        eb = kw.get("extra_body") or {}
        history = kw.get("messages", [])
        self.sent.append(json.dumps(history))
        self.requests.append({
            "model": kw.get("model"),
            "n_thinking_replayed": sum(
                1 for m in history if isinstance(m["content"], list)
                for b in m["content"] if b.get("type") == "thinking"),
            "thinking": eb.get("thinking", kw.get("thinking")),
            "output_config": eb.get("output_config"),
            "max_tokens": kw.get("max_tokens"),
            "streamed": streamed,
            "n_messages": len(kw.get("messages", [])),
            "cache_control": eb.get("cache_control"),
        })


class DSSpy:
    """Wrap client.chat.completions.create to record extra_body and response model."""

    def __init__(self, provider: S.DeepSeekProvider) -> None:
        self.requests: list[dict[str, Any]] = []
        self.models: list[str] = []
        comp = provider.client.chat.completions
        real = comp.create

        def create(**kw: Any) -> Any:
            eb = kw.get("extra_body") or {}
            self.requests.append({
                "thinking": eb.get("thinking"),
                "reasoning_effort": eb.get("reasoning_effort"),
                "n_messages": len(kw.get("messages", [])),
            })
            resp = real(**kw)
            self.models.append(resp.model)
            return resp

        comp.create = create


class OAISpy:
    """Wrap client.responses.create to record the reasoning field and input."""

    def __init__(self, provider: S.OpenAIProvider) -> None:
        self.requests: list[dict[str, Any]] = []
        self.models: list[str] = []
        resp_api = provider.client.responses
        real = resp_api.create

        def create(**kw: Any) -> Any:
            inp = kw.get("input", [])
            self.requests.append({
                "model": kw.get("model"),
                "reasoning": kw.get("reasoning"),
                "store": kw.get("store"),
                "instructions": bool(kw.get("instructions")),
                "system_items": [i for i, m in enumerate(inp)
                                 if m.get("role") in ("system", "developer")],
                "n_input": len(inp),
                "n_reasoning_replayed": sum(1 for m in inp if m.get("type") == "reasoning"),
            })
            resp = real(**kw)
            self.models.append(resp.model)
            details = getattr(resp.usage, "input_tokens_details", None)
            self.requests[-1]["in"] = resp.usage.input_tokens
            self.requests[-1]["cached"] = getattr(details, "cached_tokens", 0) or 0
            return resp

        resp_api.create = create


def run_prompt(provider: S.Provider, messages: list[dict], system: str,
               prompt: str, thinking: bool, effort: str, log: list[dict]) -> None:
    messages.append({"role": "user", "content": prompt})
    for _ in range(MAX_ITER):
        t0 = time.monotonic()
        turn = provider.chat(messages, system, thinking=thinking, effort=effort)
        dt = time.monotonic() - t0
        if provider.name == "openai":
            # reasoning items; their summary is the visible part
            thinking_blocks = [
                {"thinking": "".join(x.get("text", "") for x in it.get("summary") or [])}
                for it in turn.raw_message if it.get("type") == "reasoning"]
        elif provider.name == "deepseek":
            # content is a string; the scratchpad rides in reasoning_content
            thinking_blocks = [{"thinking": turn.raw_message.get("reasoning_content", "")}] \
                if "reasoning_content" in turn.raw_message else []
        else:
            thinking_blocks = [b for b in turn.raw_message["content"] if b.get("type") == "thinking"]
        log.append({
            "thinking_flag": thinking,
            "effort": effort,
            "stop": turn.stop,
            "stop_detail": turn.stop_detail,
            "tool_calls": [tc.arguments.get("command", tc.name) for tc in turn.tool_calls],
            "thinking_blocks": len(thinking_blocks),
            "thinking_blocks_nonempty": sum(1 for b in thinking_blocks if b.get("thinking")),
            "thinking_text_sample": turn.thinking_text[:300],
            "text_sample": turn.text[:300],
            "status": provider.thinking_status(thinking),
            "in": turn.usage.input_tokens,
            "out": turn.usage.output_tokens,
            "cache_read": turn.usage.cache_read,
            "cache_write": turn.usage.cache_write,
            "secs": round(dt, 2),
        })
        if turn.stop in (S.STOP_REFUSAL, S.STOP_TRUNCATED):
            raise RuntimeError(f"stop={turn.stop} {turn.stop_detail}")
        provider.append_assistant(messages, turn)
        if not turn.tool_calls:
            return
        provider.append_tool_results(
            messages,
            [(tc.id, canned_result(str(tc.arguments.get("command", "")))) for tc in turn.tool_calls],
        )
    raise RuntimeError(f"no final answer within {MAX_ITER} model calls")


def session(model: str, phases: list[tuple[bool, str]], system: str,
            rollback_phase: int | None = None,
            switch: dict[int, str] | None = None,
            control: bool = False,
            seed: list["S.CanonicalEvent"] | None = None) -> dict[str, Any]:
    provider: S.Provider
    spy: Spy | DSSpy | OAISpy
    if model.startswith("deepseek"):
        provider = S.DeepSeekProvider(model); spy = DSSpy(provider)
    elif model.startswith("gpt-"):
        provider = S.OpenAIProvider(model); spy = OAISpy(provider)
    else:
        provider = S.AnthropicProvider(model); spy = Spy(provider)
    # seed: a transcript another provider wrote, as /consult renders it.
    messages: list[dict] = (S.render(provider, seed, system) if seed
                            else provider.initial_messages(system))
    log: list[dict] = []
    error = None
    control_error = None
    try:
        for i, (prompt, (thinking, effort)) in enumerate(zip(PROMPTS, phases)):
            if switch and i in switch:
                provider.model = switch[i]      # what /model does: history kept
            turn_start = len(messages)
            run_prompt(provider, messages, system, prompt, thinking, effort, log)
            if i == rollback_phase:
                # Same edit the REPL makes on Ctrl-C / refusal / stopped turn.
                del messages[turn_start:]
        if control:
            # Deliberate prefix edit, after the real run so it cannot affect it.
            probe = messages + [{"role": "user", "content": "Thanks."}]
            try:
                provider.chat(probe, system + "\nEdited.", thinking=False)
                control_error = "none: request succeeded"
            except Exception as e:
                control_error = f"{getattr(e, 'status_code', '?')}: {e}"
    except Exception as e:
        error = f"{type(e).__name__}: {S.explain_api_error(e) if hasattr(S, 'explain_api_error') else e}"
        error += "\n" + traceback.format_exc(limit=3)
    return {"model": model, "turns": log, "requests": spy.requests, "error": error,
            "response_models": getattr(spy, "models", []),
            "control_error": control_error,
            "history_edits": history_edits(getattr(spy, "sent", [])),
            "tool_rounds": sum(1 for t in log if t["tool_calls"])}


def history_edits(sent: list[str]) -> list[int]:
    """Indexes of requests that changed a message the previous request sent.

    Within a turn (same last user prompt) a request must extend the previous
    one. A new prompt may follow a rollback, which removes a whole trailing
    turn, so there only the messages before that prompt are compared."""
    bad = []
    for i in range(1, len(sent)):
        old, new = json.loads(sent[i - 1]), json.loads(sent[i])
        k = max(j for j, m in enumerate(new) if isinstance(m["content"], str))
        same_turn = old[k:k + 1] == new[k:k + 1]
        n = len(old) if same_turn else min(k, len(old))
        if new[:n] != old[:n]:
            bad.append(i)
    return bad


def expect_roundtrip(res: dict, model: str) -> list[str]:
    bad = []
    reqs = res["requests"]
    models = [r["model"] for r in reqs]
    if models[-1:] != [model] or "claude-haiku-5-5" not in models:
        bad.append(f"switch away and back not exercised: {models}")
    if not any(r["n_thinking_replayed"] for r in reqs if r["model"] == model):
        bad.append("no thinking blocks replayed (case not exercised)")
    elif not reqs[-1]["n_thinking_replayed"]:
        bad.append("no thinking blocks in the final request")
    if res["history_edits"]:
        bad.append(f"requests {res['history_edits']} edited earlier messages")
    if not (res["control_error"] or "").startswith("400"):
        bad.append(f"control edit did not 400: {res['control_error']}")
    return bad


def expect_off(res: dict, payload: dict) -> list[str]:
    bad = []
    for i, r in enumerate(res["requests"]):
        if r["thinking"] != payload:
            bad.append(f"req{i} thinking={r['thinking']}")
        if r["output_config"] is not None:
            bad.append(f"req{i} output_config={r['output_config']}")
        if r["streamed"] or r["max_tokens"] != S.ANTHROPIC_MAX_TOKENS:
            bad.append(f"req{i} streamed={r['streamed']} max_tokens={r['max_tokens']}")
    return bad


def expect_always_on(res: dict, model: str) -> list[str]:
    """Off-phase requests to an always-on model: nothing sent to steer
    thinking, but sized and streamed as a thinking turn."""
    bad = []
    for i, r in enumerate(res["requests"]):
        if r["thinking"] is not None or r["output_config"] is not None:
            bad.append(f"req{i} thinking={r['thinking']} output_config={r['output_config']}")
        if not r["streamed"] or r["max_tokens"] != S.ANTHROPIC_THINKING_MAX_TOKENS:
            bad.append(f"req{i} streamed={r['streamed']} max_tokens={r['max_tokens']}")
    # A model not yet in sys_agent's tables gets the same request shape but
    # reports itself as unverified, so it can be probed before it is added.
    want = (f"off (unverified for {model}: it may think by default)"
            if S._thinking_unverified(model) else f"on (always on for {model})")
    if not all(t["status"] == want for t in res["turns"]):
        bad.append(f"status line not {want!r}")
    return bad


def expect_ds(res: dict, modes: list[str]) -> list[str]:
    """modes: 'on' | 'off' per turn-phase, in request order is not 1:1 with phases,
    so assert on the set of request shapes actually sent."""
    bad = []
    kinds = set()
    for i, r in enumerate(res["requests"]):
        t = (r["thinking"] or {}).get("type")
        kinds.add(t)
        if t == "disabled" and r["reasoning_effort"] is not None:
            bad.append(f"req{i} disabled but reasoning_effort={r['reasoning_effort']}")
        if t == "enabled" and r["reasoning_effort"] not in ("low", "high", "max"):
            bad.append(f"req{i} enabled with reasoning_effort={r['reasoning_effort']}")
        if t not in ("enabled", "disabled"):
            bad.append(f"req{i} thinking={r['thinking']}")
    want = {"on": {"enabled"}, "off": {"disabled"}, "toggle": {"enabled", "disabled"}}
    for m in modes:
        if kinds != want[m]:
            bad.append(f"request thinking kinds {sorted(k or 'none' for k in kinds)} != {sorted(want[m])}")
    bad += [f"response model {m!r} != 'deepseek-flash'" for m in set(res["response_models"])
            if m != "deepseek-flash"]
    return bad


def expect_oai(name: str, res: dict) -> list[str]:
    """Responses request shape per check. The effort sent must be one the
    model accepts (an unaccepted grade 400s, which check_common catches);
    this asserts sys_agent chose the intended one."""
    bad = []
    reqs = res["requests"]
    for i, r in enumerate(reqs):
        if r["store"] is not False or r["instructions"] or r["system_items"] != [0]:
            bad.append(f"req{i} store={r['store']} instructions={r['instructions']} "
                       f"system_items={r['system_items']}")
    if name in ("oai_luna_off", "oai_sol62_off"):
        # Cache routing is best effort. Count misses within this check only.
        misses = [f"req{i} cached={reqs[i].get('cached')} < 90% of previous "
                  f"input ({reqs[i - 1]['in']})" for i in range(1, len(reqs))
                  if reqs[i].get("cached", 0) < 0.9 * reqs[i - 1]["in"]]
        if len(misses) == 1:
            res.setdefault("warnings", []).extend(misses)
        else:
            bad.extend(misses)
    efforts = [(r["reasoning"] or {}).get("effort") for r in reqs]
    summaries = [(r["reasoning"] or {}).get("summary") for r in reqs]
    if name in ("oai_luna_off", "oai_consult"):
        if set(efforts) != {"none"} or any(summaries):
            bad.append(f"efforts={efforts} summaries={summaries}")
    elif name in ("oai_sol61_off", "oai_rollback", "oai_sol62_off"):
        if set(efforts) != {"low"} or any(summaries):
            bad.append(f"efforts={efforts} summaries={summaries}")
        if not all(t["status"].startswith("on (always on") for t in res["turns"]):
            bad.append("status line not 'on (always on ...)'")
    elif name == "oai_rollback62":
        if not {"high", "low"} <= set(efforts):
            bad.append(f"efforts={efforts}")
        if not reqs or not reqs[-1]["n_reasoning_replayed"]:
            bad.append("no reasoning items replayed after the rollback (case not exercised)")
    elif name in ("oai_sol61_toggle", "oai_sol62_toggle"):
        top = "xhigh" if name == "oai_sol61_toggle" else "max"
        if not {"high", "low", top} <= set(efforts):
            bad.append(f"toggle did not exercise high/low/{top}: {efforts}")
    elif name == "oai_astra_on":
        if not {"low"} == set(efforts):
            bad.append(f"efforts={efforts}")
    elif name in ("oai_switch", "oai_switch62"):
        src = "gpt-6.1-sol" if name == "oai_switch" else "gpt-6.2-sol"
        models = [r["model"] for r in reqs]
        if "gpt-6-luna" not in models or src not in models:
            bad.append(f"switch not exercised: {models}")
        replayed = [r["n_reasoning_replayed"] for r in reqs if r["model"] == "gpt-6-luna"]
        if not any(replayed):
            bad.append(f"no {src} reasoning items reached Luna (switch case not exercised)")
    return bad


def expect_cache(res: dict) -> list[str]:
    """Conversation caching on a session whose thinking settings never change:
    every request asks for it, and from the second model call on the cache
    read covers (nearly) the whole previous request, i.e. the history is no
    longer re-billed at the input rate. 0.9 leaves room for blocks the API
    does not cache verbatim; a system-prompt-only cache reads a constant
    amount and fails this as the conversation grows."""
    bad = [f"req{i} sent no cache_control" for i, r in enumerate(res["requests"])
           if r.get("cache_control") != {"type": "ephemeral"}]
    turns = res["turns"]
    for i in range(1, len(turns)):
        prev = turns[i - 1]["in"] + turns[i - 1]["cache_read"] + turns[i - 1]["cache_write"]
        if turns[i]["cache_read"] < 0.9 * prev:
            bad.append(f"call{i} cache_read={turns[i]['cache_read']} < 90% of "
                       f"previous prompt ({prev})")
    return bad


def check_common(res: dict, min_tool_rounds: int = 2) -> list[str]:
    bad = []
    if res["error"]:
        bad.append(res["error"].splitlines()[0])
    if res["tool_rounds"] < min_tool_rounds:
        bad.append(f"only {res['tool_rounds']} tool rounds (multi-turn replay not exercised)")
    return bad


def main() -> int:
    env_file = S.find_env_file(None)
    if env_file:
        S.load_env_file(env_file)
    import anthropic
    system = S.build_system_prompt(S.gather_host_facts())
    off = (False, "high")
    checks = {
        "sonnet55_off": ("claude-sonnet-5-5", [off, off, off]),
        "sonnet55_toggle": ("claude-sonnet-5-5", [(True, "xhigh"), off, (True, "xhigh")]),
        "haiku55_off": ("claude-haiku-5-5", [off, off, off]),
        "haiku55_on": ("claude-haiku-5-5", [(True, "high"), (True, "high"), (True, "high")]),
        "opus55_off": ("claude-opus-5-5", [off, off, off]),
        "haiku45_off": ("claude-haiku-4-5-20251001", [off, off, off]),
        "fable52_off": ("claude-fable-5-2", [off, off, off]),
        "fable52_toggle": ("claude-fable-5-2", [(True, "low"), off, (True, "low")]),
        "fable52_rollback": ("claude-fable-5-2", [off, off, off]),
        "opus56_off": ("claude-opus-5-6", [off, off, off]),
        "opus56_toggle": ("claude-opus-5-6", [(True, "high"), off, (True, "xhigh")]),
        "opus56_roundtrip": ("claude-opus-5-6", [(True, "high"), off, off, off]),
        "sonnet56_off": ("claude-sonnet-5-6", [off, off, off]),
        "sonnet56_toggle": ("claude-sonnet-5-6", [(True, "high"), off, (True, "xhigh")]),
        "sonnet56_roundtrip": ("claude-sonnet-5-6", [(True, "high"), off, off, off]),
        "ds_flash_on": ("deepseek-flash", [(True, "high")] * 3),
        "ds_flash_off": ("deepseek-flash", [off, off, off]),
        "ds_flash_toggle": ("deepseek-flash", [(True, "max"), off, (True, "low")]),
        "ds_legacy_toggle": ("deepseek-v4-flash", [(True, "high"), off, (True, "high")]),
        "oai_luna_off": ("gpt-6-luna", [off, off, off]),
        "oai_sol61_off": ("gpt-6.1-sol", [off, off, off]),
        "oai_sol61_toggle": ("gpt-6.1-sol", [(True, "high"), off, (True, "xhigh")]),
        "oai_astra_on": ("gpt-6-astra", [(True, "low"), off, off]),
        "oai_switch": ("gpt-6.1-sol", [(True, "high"), off, off]),
        "oai_rollback": ("gpt-6.1-sol", [off, off, off]),
        "oai_consult": ("gpt-6-luna", [off, off]),
        "oai_sol62_off": ("gpt-6.2-sol", [off, off, off]),
        "oai_sol62_toggle": ("gpt-6.2-sol", [(True, "high"), off, (True, "max")]),
        "oai_switch62": ("gpt-6.2-sol", [(True, "high"), off, off]),
        "oai_rollback62": ("gpt-6.2-sol", [(True, "high"), off, off]),
    }
    consult_seed = [
        S.CanonicalEvent("user", text="Is the root filesystem filling up?"),
        S.CanonicalEvent("assistant", text="Checking disk usage.", tool_calls=[
            S.ToolCall("toolu_seed1", S.TOOL_NAME,
                       {"command": "df -h /", "explanation": "root fs usage"})]),
        S.CanonicalEvent("tool_results", results=[
            ("toolu_seed1", canned_result("df -h /"))]),
        S.CanonicalEvent("assistant", text="Root is 27% full; plenty of room."),
    ]
    wanted = sys.argv[1:] or list(checks)
    for name in wanted:
        if name not in checks:
            print(f"unknown check {name!r}; choices: {', '.join(checks)}")
            return 2
        key = ("DEEPSEEK_API_KEY" if checks[name][0].startswith("deepseek")
               else "OPENAI_API_KEY" if checks[name][0].startswith("gpt-")
               else "ANTHROPIC_API_KEY")
        if not os.environ.get(key):
            print(f"{key} not set (environment or sys_agent env file); needed by {name}")
            return 2
    results: dict[str, Any] = {
        "host": os.uname().nodename,
        "python": sys.version.split()[0],
        "anthropic_sdk": anthropic.__version__,
        "checks": {},
    }
    failed = []
    for name in wanted:
        model, phases = checks[name]
        print(f"[{name}] {model} ...", flush=True)
        res = session(model, phases, system,
                      rollback_phase=1 if name in ("fable52_rollback", "oai_rollback",
                                                   "oai_rollback62")
                      or name.endswith("_roundtrip") else None,
                      switch={1: "gpt-6-luna"} if name in ("oai_switch", "oai_switch62")
                      else {2: "claude-haiku-5-5", 3: model} if name.endswith("_roundtrip")
                      else None,
                      control=name.endswith("_roundtrip"),
                      seed=consult_seed if name == "oai_consult" else None)
        bad = check_common(res)
        if name == "sonnet55_off":
            bad += expect_off(res, {"type": "between_tools"})
            if not all(t["status"].startswith("off (between_tools") for t in res["turns"]):
                bad.append("status line not 'off (between_tools...)'")
        elif name == "haiku55_off":
            bad += expect_off(res, {"type": "disabled"})
        elif name == "opus55_off":
            bad += expect_always_on(res, model)
        elif name == "haiku45_off":
            bad += [f"req{i} thinking={r['thinking']}" for i, r in enumerate(res["requests"]) if r["thinking"] is not None]
        elif name == "sonnet55_toggle":
            kinds = [(r["thinking"] or {}).get("type") for r in res["requests"]]
            if "between_tools" not in kinds or "adaptive" not in kinds:
                bad.append(f"toggle did not exercise both modes: {kinds}")
        elif name in ("opus56_roundtrip", "sonnet56_roundtrip"):
            bad += expect_roundtrip(res, model)
        elif name in ("fable52_off", "fable52_rollback", "opus56_off", "sonnet56_off"):
            bad += expect_always_on(res, model)
        elif name in ("fable52_toggle", "opus56_toggle", "sonnet56_toggle"):
            kinds = [(r["thinking"] or {}).get("type") for r in res["requests"]]
            if "adaptive" not in kinds or None not in kinds:
                bad.append(f"toggle did not exercise both modes: {kinds}")
            bad += [f"req{i} not streamed at the thinking cap" for i, r in enumerate(res["requests"])
                    if not r["streamed"] or r["max_tokens"] != S.ANTHROPIC_THINKING_MAX_TOKENS]
        elif name == "haiku55_on":
            bad += [f"req{i} not adaptive+streamed" for i, r in enumerate(res["requests"])
                    if (r["thinking"] or {}).get("type") != "adaptive" or not r["streamed"]]
        elif name == "ds_flash_on":
            bad += expect_ds(res, ["on"])
        elif name == "ds_flash_off":
            bad += expect_ds(res, ["off"])
        elif name in ("ds_flash_toggle", "ds_legacy_toggle"):
            bad += expect_ds(res, ["toggle"])
        elif name.startswith("oai_"):
            bad += expect_oai(name, res)
        if name in ("sonnet55_off", "haiku55_off", "haiku55_on", "opus55_off",
                    "fable52_off", "opus56_off", "sonnet56_off"):
            bad += expect_cache(res)
        cache = [(t["in"], t["cache_read"], t["cache_write"]) for t in res["turns"]]
        res["pass"] = not bad
        res["problems"] = bad
        results["checks"][name] = res
        out = sum(t["out"] for t in res["turns"])
        notes = sum(t["thinking_blocks_nonempty"] for t in res["turns"])
        line = (f"[{name}] {'PASS' if not bad else 'FAIL'}  calls={len(res['requests'])} "
                f"tool_rounds={res['tool_rounds']} out_tokens={out} nonempty_thinking_blocks={notes}")
        if not model.startswith(("deepseek", "gpt-")):
            line += f"\n    (in, cache_read, cache_write) per call: {cache}"
        elif model.startswith("gpt-"):
            line += ("\n    (in, cached) per call: "
                     f"{[(r.get('in'), r.get('cached')) for r in res['requests']]}")
        for warning in res.get("warnings", []):
            line += f"\n    WARNING: {warning}"
        print(line + ("" if not bad else "\n    " + "\n    ".join(bad)), flush=True)
        if bad:
            failed.append(name)
    state = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
    path = state / "sys_agent" / "live_probe_results.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2))
    print(f"RESULT: {'ALL PASS' if not failed else 'FAILURES: ' + str(failed)}  ({path})")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
