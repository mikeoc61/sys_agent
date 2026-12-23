# sys_agent

Single-file Python CLI agent: an LLM (Anthropic, OpenAI, DeepSeek, or Codex via
ChatGPT sign-in) proposes shell commands via native tool calling (structured
output on Codex); each runs only after per-command human
approval. `sys_agent.py` + PEP 723 inline deps; runs via `uv run sys_agent.py`
(pip+venv path also documented in `docs/configuration.md`).

## Docs layout
`README.md` is getting-started only, written for a non-technical reader: what
the tool is, the safety model, install, first session, everyday commands.
Reference material lives in `docs/` — `configuration.md` (all `SYS_*` vars,
files, alternative install), `advanced-usage.md` (all meta-commands, consult,
thinking, line editing), `technical-reference.md` (host facts, hardware
identity, SMART, safety layers, audit format, architecture), `models.md`
(per-model evidence: prices, probes, why each model is listed, unlisted or
removed). Keep new detail
out of the README; link to the page that owns it.

## Hard constraints
- **Single file.** Do not split `sys_agent.py` into modules or add deps beyond
  the API SDKs (+ gnureadline, all POSIX hosts) without explicit discussion.
- **Approval prompt is the security gate.** The deny-list is a backstop, not a
  boundary.
- **Ctrl-C is non-destructive everywhere** in the REPL (cancels the current
  operation, never ends the session). Quit is explicit: /exit, /quit, Ctrl-D.
- **Import order:** readline must be imported before any SSL-using library
  (openai, anthropic) — macOS segfault-on-exit quirk. Don't reorder the top of
  file. The Linux `TERMINFO_DIRS` block must stay above the readline import:
  gnureadline's bundled ncurses skips `/lib/terminfo` and reads the terminal
  entry at import (without it, Backspace echoed a space on the Pi).
- **Model changes touch PROVIDER & MODEL CONFIG only** (`DEFAULT_*_MODEL`,
  `CONTEXT_WINDOWS`, `CODEX_CONTEXT_WINDOWS`, `PROVIDER_MODELS`, `PROVIDER_MODEL_PREFIXES`) plus
  provider-specific request quirks in the provider class. The evidence for a
  model goes in its `docs/models.md` entry, not in config comments, which keep
  only what the code relies on.

## Targets and backend asymmetries
- Real sessions launch through the `~/.local/bin/sys_agent` symlink (shebang
  `uv run --script`, no Python pin) or `uv run --python 3.13 sys_agent.py`.
  The header pins `requires-python = ">=3.13,<3.14"` so both run 3.13 on
  every host, and gnureadline gives GNU readline on every POSIX host. uv
  keeps one environment per script path, re-syncs its packages when the
  PEP 723 block changes, and keeps its interpreter while that satisfies the
  range: a range (not a single version) left the Pi shortcut on system 3.11
  while the Mac got Homebrew 3.14. `/version` shows what a launch got.
- Raspberry Pi 5 (Debian) — primary, 24/7 server. uv's standalone CPython
  links libedit, so without gnureadline Pi sessions ran libedit. System
  `python3` 3.11 has stdlib GNU 8.2.
- M3 Mac (macOS 26): system `python3` is libedit, the one libedit path still
  exercised (by the second harness run).
- EC2 Ubuntu (Xen and Nitro).
- Changes touching readline, terminal, signals, or process management must be
  tested on (or reasoned about for) both GNU readline and libedit. Pi-only bugs
  are real (v1.4.1 history fix).

## Architecture notes
- Providers share Turn / Usage / CmdResult / ChatTurn shapes. Anthropic batches
  tool_results per assistant turn; DeepSeek sends one `role: tool` per call;
  OpenAI (Responses API) one `function_call_output` item per call, and one
  assistant turn is SEVERAL input items (`append_assistant` extends,
  `append_rendered` for /consult). Don't unify message formats without
  thinking this through.
- **Stop-reason contract:** every `chat()` classifies `stop_reason` /
  `finish_reason` into `ChatTurn.stop` (`""` | `refusal` | `truncated`) with a
  user-facing `stop_detail`. Branch on `stop_reason`, never on `stop_details`
  (populated only on refusal; category/explanation may be null). The REPL
  discards a stopped turn's tool calls BEFORE the deny check and approval
  prompt — a `tool_use` cut mid-input parses as a valid shorter command, so
  the stop reason is the only signal. `tool_calls` stays populated so the loop
  can tell a cut command from a cut text answer. No server-side fallbacks
  (`fallbacks` param) without discussion: they change which model runs.
- `DeepSeekProvider` subclasses `ChatCompletionsProvider` (the Chat
  Completions wire format; `CodexProvider` shares only its transcript
  format). **Replay contract:**
  with `tools` present, `reasoning_content` must be on every replayed
  assistant message or the next call 400s.
- `CodexProvider` runs one ephemeral `codex exec` per turn. **Codex silently
  ignores some options:** `-a` and `--disable` placed before `exec` are
  dropped, and `--disable multi_agent` leaves the sub-agent tools in place.
  Never trust argv alone: check the request Codex sends and what a tool call
  can do (`CodexCliTests` in `test_codex.py`, real CLI, fake local API), and
  re-run it after a Codex upgrade. `$CODEX_HOME/AGENTS.md` cannot be turned off,
  and prompting around it failed live; do not point `CODEX_HOME` elsewhere,
  since token refresh writes the login there. An `error` event is not final (reconnects
  use it); `turn.failed` is. Its context windows are smaller than the API's.
- `OpenAIProvider` is the Responses API for EVERY OpenAI model: one wire
  format per provider name, which `/model` (switches in place, keeps
  `messages`) and `normalize()` rely on. Never route some OpenAI models to
  Chat Completions. `store=False`. The system prompt is a developer message at
  the start of `input`, never `instructions`, which GPT-6.2 never caches. Reasoning
  items replay verbatim (encrypted_content arrives by default); omitting them
  does not 400, it silently re-reasons, so a test, not an error, guards it.
  `ToolCall.id` is the item's `call_id`, not its `id`.
- **Default-on thinking:** Sonnet 5/5.5, Opus 5, Haiku 5.5, DeepSeek, and
  OpenAI reasoning models (GPT-5.6 reasons with no field) think when no field
  is sent. The `/thinking off` path must send the model's explicit
  off form, and that form is per model (`_THINKING_OFF_PAYLOAD`): `disabled` on
  most, `between_tools` on Sonnet 5.5, which rejects `disabled`. Off forms are
  sent without effort (all 400 at xhigh|max). Verify any new model's default
  and off form (Models API `capabilities.thinking.types`, then
  `tools/live_probe.py`) before assuming off means off.
- Anthropic caching: `input_tokens` excludes cached tokens. True context =
  input + cache_read + cache_write. Display logic depends on this.
- OpenAI effort grades are per exact model name (`_OPENAI_REASONING_EFFORTS`,
  from each model's unsupported-value 400): an unaccepted grade 400s the turn.
  `/thinking off` sends the lowest grade (`none`, or `low` on gpt-6.1-sol /
  gpt-6-astra, which always reason). No row = no reasoning field (gpt-4o-mini
  400s on it). Probe a new model with `minimal` to read its list, then
  `tools/live_probe.py oai_*`.

- **Commands run in bash** (`_command_shell()`, `/bin/sh` only where bash is
  missing), and the `command_shell` fact names it. Keep the two together: the
  model was once told the login shell while dash ran its commands.
- **A stop is a report, not a guarantee.** `_terminate_group` cannot signal
  root-owned children of `sudo`; `_group_survivors` names them in the result,
  on Ctrl-C (`CommandInterrupted`), and in the audit log. Never report a clean
  stop without that check, and do not escalate to `sudo kill`.

- **Rollback removes messages, not effects.** Every `del messages[turn_start:]`
  path relies on the check after the tool loop to queue the turn's commands
  (`untold_ran`) for the next user message. Record a command in `ran` as soon
  as it starts, and clear `untold_ran` wherever the conversation is reset.

## Startup facts (host priors)
Three-filter rule — reject an addition if it is (1) already collected,
(2) privacy/security-excluded, or (3) volatile/live (belongs in a command, not a
startup prior). E.g. battery SoH passes; SoC fails.

## Prompt rules
- Negative capability claims require a verified probe; the agent must not
  assert a tool is absent without checking.
- Defer new rules until a failure recurs; one occurrence is not enough.

## Verification
- Baseline: `python3 -m py_compile sys_agent.py && python3 test_consult_render.py
  && python3 test_codex.py` (offline, no keys; must print `RESULT: ALL PASS`,
  then `OK`). `OK (skipped=2)` means no `codex` on PATH, so the CLI contract
  went unchecked. On the Pi a non-interactive ssh needs
  `PATH=$HOME/.local/bin:$PATH`.
- Hardware harness: `test_hardware.py` — offline and keyless, but needs a pty
  and a real process table, so it is per-host and NOT part of the baseline.
  Run it on the Pi and the Mac before tagging, under BOTH interpreters:
  `uv run test_hardware.py` (what real sessions use) and `python3
  test_hardware.py` (system readline; libedit on the Mac). Covers what the
  baseline structurally cannot: signal delivery and process-group teardown, the
  approval prompt under real readline, env-file resolution at real startup. It
  reports the live readline backend, so a run records which of the two paths
  was exercised.
- **NO-SPAWN invariant in `test_hardware.py`:** its REPL checks stub
  `execute()`, the single point where an approved command becomes a subprocess.
  Never restore the real one there. A mutation check on a safety gate must
  neutralize the payload in the same step that removes the gate — removing the
  gate is exactly what makes the payload live. (Learned the hard way: a
  mutation run once put a live `rm -rf /` through the execution path on the Pi,
  stopped only by coreutils' `--preserve-root`.)
- Extend `test_consult_render.py` for wire-format changes and `test_hardware.py`
  for anything touching signals, process management, readline, or startup
  ordering; prefer driving real code with fake clients/providers over isolated
  unit tests. Mutation-check new guards (revert the fix, confirm the test
  fails), and make the mutation reproduce the ORIGINAL bug — a mutation that
  merely reshapes the code can still pass and prove nothing.
- Validate claims against raw API/command output, not model self-reports.
- Before asserting a provider API behavior, probe it (curl) or cite current
  docs. Provider defaults change without notice.
- Compiling is not proof; a behavioral test is.

## Pi deploy
Read by the personal `/pi-sync` skill (`~/.claude/skills/pi-sync`).
- Checkout `~/projects/sys_agent` on the Pi (host alias: `CLAUDE.local.md`). `git pull` is the whole deploy:
  sessions run the checkout through the uv symlink, and no service runs it.
- Local and Pi checks: the Verification baseline. Then, on every deploy, the
  hardware harness on the Pi under both interpreters, reporting each RESULT
  line and `[readline]` backend:
  `cd ~/projects/sys_agent && ~/.local/bin/uv run --quiet test_hardware.py; python3 test_hardware.py`.
- Then derive interactive checks from
  `git diff $(git describe --tags --abbrev=0)..HEAD` and script them on
  the Pi (`test_hardware.run_repl_pty`, or a stdlib pty driver under
  `uv run --python 3.13 sys_agent.py`). Never approve a command: answer any
  approval prompt with `q`, point SYS_AUDIT_LOG at a temp copy, confirm no
  audit record has a `returncode`, clean up /tmp.

## Git and release
- Semver `vX.Y.Z`, annotated tags. Minor: new model support, new facts blocks.
  Patch: probe-list gaps, prompt-only, docs-only.
- README and the `docs/` page that owns the affected material updated in the
  same commit as the code; system prompt alongside prompt-rule changes. Single
  commits unless a split helps bisect.
- Commit subject: terse, imperative. Tag message: substantive (what and why,
  non-obvious reasoning such as replay contracts).
- Commit freely; **tag only after Pi validation** — both harnesses green on the
  Pi (display-only changes may skip hardware re-test). Never force-update a published tag. Push tags explicitly:
  `git push origin <tag>`. Check `git describe --tags` before choosing a number.
  Tags come after the Pi sync, so then run `git fetch --tags` on the Pi, or its
  `/version` reports the previous tag.
- Do not tag or push without explicit instruction.

## Style
- Type hints throughout. Information-dense comments that record non-obvious
  reasoning; no filler.
- Shell commands in docs: no inline or trailing comments.
