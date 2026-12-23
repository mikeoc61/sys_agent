# Advanced usage

[Getting started](../README.md) · [Configuration](configuration.md) ·
[Advanced usage](advanced-usage.md) ·
[Technical reference](technical-reference.md)

Use these options after your first session. Commands starting with `/` are
entered inside sys_agent. Shell examples using `sys_agent` assume you installed
the [terminal shortcut](configuration.md#install-a-terminal-shortcut).

## Meta-commands

Ctrl-C while a meta-command is working (`/consult`, `/facts refresh`,
`/provider`, `/history`, `/version`) cancels that command and returns to the
prompt with the session unchanged.

| Command | Effect |
|---|---|
| `/exit`, `/quit` | End the session (these and Ctrl-D are the only ways to quit) |
| `/reset` | Clear conversation history and token counters |
| `/info` | Print provider/model, session token usage, host facts |
| `/version` | Print the running version and file path, whether it matches GitHub `main`, and Python/readline/SDK versions |
| `/auto on\|off` | Skip approval prompt (hard-deny list still applies) |
| `/thinking on\|off` | Toggle extended thinking — Anthropic / DeepSeek (takes effect next turn) |
| `/effort [level]` | Thinking depth — Anthropic adaptive (all 5), DeepSeek (`low`/`high`/`max`); shows the effective grade; needs `/thinking on` |
| `/tokens on\|off` | Toggle per-call token counts. For OpenAI and Anthropic, `in` excludes reported cache reads (`r`) and writes (`w`). Session input includes all three. |
| `/tokens` | Print current snapshot without changing toggle |
| `/color on\|off` | Toggle ANSI color output |
| `/audit` | Show audit-log status (enabled, path, body capture) |
| `/audit on\|off` | Toggle the command audit log at runtime |
| `/history` | Review recent command history from the audit log, paged (last 50) |
| `/history N \| all` | Show the last N entries, or the full log |
| `/consult` | Second opinion: ask the other configured providers how they'd open the current question (executes nothing) |
| `/consult --fresh` | Same, but consult the question alone — no prior conversation history |
| `/provider` | Show current provider/model and available providers |
| `/provider openai\|codex\|anthropic\|deepseek` | Switch provider and reset conversation/token counters |
| `/model` | Show current model/context-window metadata |
| `/model MODEL_NAME` | Switch the model used by the active provider |
| `/facts` | Print current host facts |
| `/facts refresh` | Re-probe host facts and reset conversation/token counters |
| `/facts verbose on\|off` | Toggle expanded host fact collection and refresh facts |

## Runtime provider/model switching

Provider and model selection are no longer startup-only. During a session:

```text
/provider
/provider openai
/provider codex
/provider anthropic
/provider deepseek
/model
/model gpt-6-sol
/model claude-sonnet-5-6
/model deepseek-flash
```

Switching providers resets the active conversation and token counters because
the providers use different tool-call message formats (Anthropic batches
`tool_result` blocks; DeepSeek sends one `role: tool` message per call, and
OpenAI one `function_call_output` item per call). Host facts and REPL toggles
are preserved.

Changing the model keeps the same provider and session state, including the
conversation. That holds across OpenAI models too: a conversation started on
`gpt-6.2-sol` carries on after `/model gpt-6-luna` (checked 2026-11-17). Moving
to a less capable OpenAI model makes OpenAI discard the earlier turns' hidden
reasoning; the conversation itself is kept.
Unknown context windows are allowed; token display falls back to absolute
token counts.

### OpenAI models

sys_agent talks to OpenAI through the Responses API. Earlier versions used
Chat Completions, where GPT-6 Astra and GPT-6.1 Sol cannot use tools at all and the
other current models can only with reasoning turned off. On the Responses
API every listed model can propose commands, and the reasoning models reason
while they do it when `/thinking` is on (see
[extended thinking](#extended-thinking)).

The OpenAI model list, in order:

| Model | Price per 1M tokens (in/out) | Role |
|---|---|---|
| `gpt-6-luna` | $0.10 / $0.50 | Default since 2026-11-16; lowest cost |
| `gpt-6-sol` | $2 / $10 | Advanced diagnostics with optional reasoning |
| `gpt-6.2-sol` | $2 / $10 | Complex investigations with reasoning always on |

Luna passed all 16 routine checks in the [live Raspberry Pi benchmark](models.md#live-raspberry-pi-benchmark)
and had the lowest estimated cost. The Pi was healthy during that test, so it
shows that Luna reads normal output correctly, not that it finds faults. In a
separate test with simulated faults, Luna passed 13 of 16 checks and both Sol
models passed all 16. Switch to a Sol model when something looks wrong or a
diagnosis needs more investigation.

To use Terra or Mini, enter `/model gpt-6.1-terra` or `/model gpt-5.4-mini`
at the main prompt with OpenAI active. `/model` shows an unlisted-model warning,
which is expected. You can also set `SYS_OPENAI_MODEL=gpt-6.1-terra` or
`SYS_OPENAI_MODEL=gpt-5.4-mini` at startup, which shows no warning. Both retain
their context and reasoning settings.

`gpt-6.2-sol` always reasons: it rejects reasoning effort `none`, so with
`/thinking off` sys_agent sends its lowest grade, `low`, and the state reads
`on (always on ...)`.

`gpt-6-astra`, `gpt-6.2-astra`, and `gpt-6.3-astra` work but are left out of the
list. At $10/$50 (`gpt-6-astra`) and $8/$40 (the other two) per million
input/output tokens they are in the same tier as `claude-fable-5`, which is too
expensive for this workload. `/model gpt-6.3-astra` still selects one, with an
unlisted-model warning, and so does `SYS_OPENAI_MODEL=gpt-6.3-astra`, without
one. `gpt-6.1-sol`, listed until 2026-11-17, works the same way. All four always
reason.

`gpt-4o-mini`, `gpt-5.6-luna`, and `gpt-5.6-terra` were removed from the model
list on 2026-09-23. Each costs the same as or more than a GPT-6 replacement.
A `SYS_OPENAI_MODEL` setting or `/model` switch that names one of them still
works; only `/model` shows the unlisted-model warning.

`gpt-4.1-nano` was removed on 2026-11-11. OpenAI shut it down on 2026-10-23,
so a setting that still names it fails on the first question. Use
`gpt-6-luna` as the low-cost option instead.

On the Anthropic side, `claude-opus-5-5` ($4/$20) replaced `claude-opus-5` and
`claude-opus-4-8` (both $5/$25) in the model list on 2026-09-24. Opus 5.5 can't
turn thinking off (see [extended thinking](#extended-thinking)). On 2026-10-20,
`claude-sonnet-5-5` replaced `claude-sonnet-5` (same $2/$10 price, half the
cache-read rate), and `claude-haiku-5-5` was added ($0.10/$0.50 for prompts up
to 100K tokens, $0.50/$2.50 above). On 2026-11-11 Haiku 5.5 became the default
and `claude-haiku-4-5-20251001` ($1/$5) left the model list: Haiku 5.5 passed
the live tool-loop checks at about one seventh of the cost per session. On
2026-12-22, `claude-sonnet-5-6` and `claude-opus-5-6` replaced
`claude-sonnet-5-5` and `claude-opus-5-5` at the same prices. Unlike Sonnet
5.5, Sonnet 5.6 can't turn thinking off. Anthropic requires 30-day data
retention for Opus 5.6, so prompts and the command output sent with them are
kept that long; Opus 5.5 has no such requirement. Existing
`SYS_ANTHROPIC_MODEL` settings that name the older models keep working, without
a warning. `claude-fable-5-1` ($10/$50) and `claude-fable-5-2` ($8/$40,
released 2026-11-09) are recorded but not listed: they are priced for harder
work than this tool needs. `/model claude-fable-5-2` works, with the
unlisted-model warning, and is handled as an always-on thinking model.

## Multi-provider consult

`/consult` asks the *other* configured providers how they would approach the
current question and shows their opening move beside the active provider's — a
second opinion at a decision point. It is **read-only: nothing it returns is
executed**, and it never touches the approval gate. The point is not to vote or
to auto-pick a winner; it is to surface agreement or disagreement so you decide.

```text
/consult
/consult --fresh
```

Requires another configured provider. Enable Codex with `SYS_CODEX=on` or
`SYS_PROVIDER=codex`. Consultations with API providers use their API billing.

**What you see.** Each consulted provider works the question independently from
the same context the active provider had, and — because consult executes
nothing — you see only its *opening turn*: the first command (or several) it
would propose, or a direct answer. That opening is compared against the active
provider's own first move, shown as the `reference`. An opening turn may bundle
several commands; in the REPL those are still approved and run one at a time, so
the count reflects how many approvals that opening would cost you, not
concurrency.

**Convergence / divergence.** When the consulted providers propose the same
command(s) it is flagged as convergence; when they don't, as divergence. The
comparison is deliberately *literal* — it never claims two differently-worded
commands are equivalent, since overstating sameness is the failure mode to
avoid. Read divergence as a prompt to compare approaches, weighted by stakes:
on an interchangeable read-only probe it is low-signal; on a non-obvious
diagnosis — where one provider refreshes state before reading and another does
not, say — it is exactly the second opinion worth having before you commit.

**Second opinion before running anything.** Abort a turn with `q` (or Ctrl-C)
*before* approving its first command, then `/consult`: the aborted question —
not the previous turn — is what gets consulted. This is the cleanest use of the
feature: see how every provider would open, with zero side effects, then decide
what to actually run.

**`--fresh`.** By default consult carries the prior conversation as context
(apples-to-apples with what the active provider saw). On a context switch — a
new, self-contained question where the accumulated session is just noise —
`/consult --fresh` consults the question alone (question + host facts, no prior
turns), which is also cheaper. It applies on every path: aborting only drops the
one aborted turn, not the earlier session, so the abort and skip paths carry the
same history without it.

Consult queries the providers concurrently and reports its token cost
*separately* from the session counters, which stay tied to the active
conversation's context-window accounting. The session's thinking and effort
settings carry into the consult call, but the *model* does not: each consulted
provider is built fresh and runs its own configured default model, since a
model name is provider-specific. The active provider's first move is shown as
the reference.

Ctrl-C cancels a consult and returns to the prompt at once. Requests already
sent cannot be recalled: they finish in the background, may still be billed,
and their answers are discarded.

## Refreshable host facts

```text
/facts
/facts refresh
/facts verbose on
/facts verbose off
```

`/facts` prints the currently injected host metadata. `/facts refresh`
re-probes the machine and rebuilds the system prompt. Verbose mode adds
additional environment details such as CPU count, PATH, basic container
detection, and network-tool availability. Refreshing host facts resets the
active conversation and token counters so the model receives a clean, current
system prompt. Ctrl-C during a refresh cancels it and keeps the previous facts,
conversation, and verbose setting.

## Version and update status

```text
/version
```

```text
sys_agent v1.23.2-3-g4f1a9c2-dirty   (/home/pi/projects/sys_agent/sys_agent.py)
github main: update available: 1 commit behind GitHub main — run: git -C /home/pi/projects/sys_agent pull
python 3.13.5   readline: GNU 8.2 (stdlib)   anthropic 1.8.0   openai 3.19.2
```

- **Version** is `git describe --tags --dirty`: the release tag, commits past
  it, the commit, and `-dirty` for local edits. Outside a git checkout it
  shows `unversioned copy (blob <hash>)`, which still identifies the exact
  file.
- **Path** is the file actually running, which matters when a shortcut, a
  checkout, and a stray copy exist on one machine. Started through the
  [terminal shortcut](configuration.md#install-a-terminal-shortcut), it shows
  the checkout the link points to, then `via` and the link.
- **github main** runs the [update check](technical-reference.md#update-check)
  fresh. Unlike at startup, it also reports the quiet outcomes: `up to date`,
  `ahead of GitHub main`, `local edits`, and `could not check GitHub: <reason>`.
  Ctrl-C cancels it and returns to the prompt.
- **Runtime** is the Python version, the live readline backend (GNU via stdlib
  or gnureadline, or libedit), and the installed SDK versions. Include this
  line in bug reports.

## Extended thinking

Anthropic and DeepSeek models support a reasoning pass before the model acts.
It is **off by default**: thinking tokens are billed as output (expensive on
Opus), and routine commands don't need it.

```text
/model claude-opus-5-6
/thinking on
/effort xhigh
```

DeepSeek works the same way — `/thinking on` with `deepseek-flash`.

Or from the environment:

```sh
SYS_THINKING=on SYS_THINKING_EFFORT=xhigh sys_agent
```

The thinking API differs by model/provider, and sys_agent picks the right one
automatically:

- **Anthropic adaptive** (Opus 5 / 4.8 / 4.7 / 4.6, Sonnet 5.5 / 5 / 4.6,
  Haiku 5.5): the model decides per turn whether and how much to think. Depth is controlled by
  **effort** (`/effort`), not a token budget. Interleaved thinking is automatic.
  Manual budgets are rejected with a 400 on Opus 4.7/4.8 — sys_agent never sends
  them for these models. **Sonnet 5.5, Sonnet 5, Haiku 5.5, and Opus 5 think by
  default** even when no thinking field is sent, so with `/thinking off`
  sys_agent sends each model's explicit off form to keep the off-by-default cost
  rationale intact: `disabled` on Sonnet 5, Haiku 5.5, and Opus 5, and
  `between_tools` on Sonnet 5.5, which rejects `disabled`. `between_tools` drops
  the up-front reasoning pass, but short notes the model writes between tool
  calls still come back as thinking blocks and are shown dimmed; the state reads
  `off (between_tools: ...)` to say so. The off form is always sent without an
  effort field, because every one of them is rejected at effort `xhigh`/`max`;
  the server default (`high`, or `medium` on Haiku 5.5) applies instead. On
  Opus 5, with thinking disabled the model may occasionally phrase a proposed
  command as text rather than a tool call, so use `/thinking on` if you hit
  that.
- **Anthropic always-on** (Opus 5.6 / 5.5, Sonnet 5.6, Fable 5 / 5.1 / 5.2): these models cannot turn
  thinking off; the API rejects `disabled` with a 400. `/thinking off` therefore
  can't be honored. It only stops sys_agent from sending an effort level, so
  the server default applies (`medium` on Opus and Sonnet, `high` on Fable). Displays say so: the state
  reads `on (always on for claude-opus-5-6)` instead of `off`. Because the model
  may still think, sys_agent uses the thinking-turn output cap and streaming for
  these models even when thinking is off. `/thinking on` sends your `/effort`
  level as usual, so on Opus or Sonnet 5.6 `/thinking on` with `/effort low` can cost
  *less* than "off", which runs at `medium`.
- **Anthropic models sys_agent does not know** (a `claude-` name it has no
  record of, reached with `/model` or `SYS_ANTHROPIC_MODEL`, usually a new
  release): recent Claude models think unless told not to, and the way to turn
  thinking off differs per model, so sys_agent cannot assume `/thinking off`
  works. It sends no thinking setting and uses the thinking-turn output cap and
  streaming, the same as for an always-on model, so a reply is not cut short if
  the model does think. The state reads
  `off (unverified for <model>: it may think by default)`, and the
  unlisted-model warning says the same. `/thinking on` works as on any current
  model. Checked 2026-11-16 by sending this request shape to Haiku 5.5 and
  Sonnet 5.5 as if they were unknown: both thought, and both sessions
  completed.
- **Anthropic legacy** (Haiku 4.5 and older): use a fixed `budget_tokens` budget
  (`SYS_THINKING_BUDGET`) plus the interleaved-thinking beta header so reasoning
  can span tool calls. Effort does not apply here.
- **DeepSeek** (`deepseek-flash` = V4.1 Flash, `deepseek-v4-pro` = V4 Pro):
  thinking is set per turn via the request body. **DeepSeek thinks by default**
  when no thinking field is sent, so with `/thinking off` sys_agent sends an
  explicit `disabled` (same rationale as Sonnet 5 / Opus 5). Depth maps from
  **effort** to DeepSeek's three grades: `low` → `low`, `medium`/`high` → `high`, `xhigh`/`max` → `max` (levels without
  a native grade round up; DeepSeek's own server table maps `xhigh` → `high`).
  No token budget or max-tokens raise applies. The legacy `deepseek-v4-flash`
  name is accepted but served by V4.1 Flash. `deepseek-v4-pro` is still its own
  model: DeepSeek announced it would be served by Flash from 2026-09-14, then
  reversed that. It is the stronger, pricier DeepSeek option ($0.66/$1.98 per
  million input/output tokens off-peak, against Flash's $0.15/$0.60), and older
  than Flash. The name is likely to change meaning when DeepSeek ships V4.1 Pro.
  DeepSeek imposes a strict replay contract: once a thinking turn makes a tool
  call, the reasoning scratchpad must be echoed back on every subsequent
  assistant message or the next request 400s. sys_agent handles this internally
  by preserving `reasoning_content` on each assistant turn, so multi-turn tool
  use just works.

Behavior, all paths:

- Reasoning is surfaced dimmed, with a `│` margin, ahead of any proposed command
  or final answer.
- The flag is read once at the start of each turn; toggling mid-turn applies on
  the next turn (the API ignores a mid-turn toggle).
- A `[thinking…]` marker is shown while the model works; high-effort Opus turns
  can take a while.
- `/effort` echoes the grade actually used, not just what you typed: on DeepSeek
  it shows the mapped grade with a `(rounded up to DeepSeek grade)` note when
  the level has no native grade (`medium` → `high`, `xhigh` → `max`); on
  providers/models that ignore effort it says `(no effect on this
  provider/model)`; and it appends `needs /thinking on` when effort is set but
  thinking is off. The stored level is your request, so switching to a
  finer-grained provider still honors it.

Anthropic-specific:

- On a thinking turn, and on every turn for the always-on models, the output
  cap is raised to `SYS_THINKING_MAX_TOKENS` (default 32K) so the model has room to reason and act without truncation —
  you are only billed for tokens actually produced. (DeepSeek needs no such
  raise.)
- Thinking turns are streamed internally (required by the SDK once the token
  cap is large) and buffered until complete. DeepSeek uses a plain
  non-streaming call.

**OpenAI** (Responses API): thinking is the request's reasoning effort.
`/thinking on` sends your `/effort` level and asks for a reasoning summary,
which is shown dimmed like other providers' thinking. `gpt-5.4-mini` stops at
`xhigh`, so `max` is sent as `xhigh` there and `/effort` says so. `/thinking off`
sends each model's lowest grade: `none` on `gpt-6-luna`, `gpt-6.1-terra`,
`gpt-6-sol`, `gpt-5.4-mini`, and GPT-5.6, which turns reasoning off; `low` on
`gpt-6.2-sol`, `gpt-6.1-sol`, and the Astras, which reject `none` and so always
reason (the state reads `on (always on ...)`). Every OpenAI model rejects `minimal`.
`gpt-4o-mini` is not a reasoning model and is sent no reasoning field; its
state reads `on (inactive: ...)` when the flag is on. The grades each model
accepts were taken from the API on 2026-11-16 (GPT-6.2 on 2026-11-17, `gpt-6.3-astra` on 2026-12-23). A newer OpenAI model reached
through the `gpt-` prefix is sent no reasoning field until it has been
checked, so it runs at OpenAI's default effort whatever `/thinking` says.
`/info` reports `thinking_enabled`, `thinking_active`, and `thinking_mode`
(`reasoning.effort`).

OpenAI reasoning is carried between steps: each step's reasoning items are
sent back, encrypted, with the next request. Leaving them out does not cause an
error. The model reasons again from scratch, which costs extra tokens.

Reach for it on a non-obvious multi-step diagnosis (tricky `systemd`,
partitioning, networking). For everyday work, leave it off and stay on a fast
tier (Haiku, Flash).

## Declined and truncated replies

Two outcomes arrive from the API as a normal HTTP 200, not an error, so
sys_agent inspects the response's stop reason (`stop_reason` on Anthropic,
`finish_reason` on DeepSeek, `status` and the reply's content on OpenAI) on every turn and says what happened:

- **Model declined.** Anthropic's safety classifiers (Opus 5: `cyber`;
  Opus 5.5 / Fable 5.x: also `bio`, `reasoning_extraction`, `frontier_llm`,
  `general_harms`) or the model itself can decline a request. Benign sysadmin
  and security work occasionally trips them. You see, in red:

  ```text
  [model declined: category=cyber — <API explanation> — try rephrasing, /model <other>, or /consult for a second opinion]
  ```

  Any partial output is discarded and the turn is rolled back as if you had
  pressed Ctrl-C, so the conversation is left as before you asked. If commands
  had already run, the model is told with your next question
  ([details](technical-reference.md#stopped-workflows)).
  The question is kept for `/consult`, which asks the other configured
  providers — they run different classifiers. On DeepSeek the equivalent is
  `finish_reason=content_filter`. On OpenAI it is a `refusal` part in the
  reply (reported as `openai refusal: <explanation>`) or a reply stopped
  early for `content_filter` (reported as `openai content_filter`).

- **Reply truncated.** The reply hit the output-token cap. On Anthropic the
  cap is 4096 on a plain turn and `SYS_THINKING_MAX_TOKENS` (default 32000) on
  a thinking turn or an always-on model; the notice names the cap that
  applied and the knob that would have helped:

  ```text
  [reply truncated — hit the 4096-token output cap; /thinking on raises it to 32000 (SYS_THINKING_MAX_TOKENS), then resend]
  [reply truncated — hit the 32000-token output cap; raise SYS_THINKING_MAX_TOKENS or lower /effort, then resend]
  ```

  The `/effort` part appears only on models that honor it (adaptive
  thinking); on Haiku 4.5, where `/effort` is a no-op, the notice names
  `SYS_THINKING_MAX_TOKENS` alone.

  OpenAI/DeepSeek are sent no cap, so a stop for length
  (`finish_reason=length` on DeepSeek, `incomplete` with `max_output_tokens`
  on OpenAI) means the model's own output limit; ask for a shorter answer or
  fewer steps. A full
  context window (`model_context_window_exceeded`) is reported the same way
  and points at `/reset`.

  What happens next depends on what was cut. A text answer is shown and kept
  (it is valid history), then flagged. A **proposed command is discarded
  without reaching the approval prompt**: a tool call truncated mid-input
  parses as a valid, shorter command, so the stop reason is the only signal
  that the model never finished writing it. The assistant turn is dropped; on
  the first step of a turn the question goes with it (re-ask after adjusting
  the cap), on a later step the results of commands already run stay in
  history, so resending continues from there.

`/consult` applies the same rule: a consulted provider whose turn was declined
or truncated shows the notice instead of a "first move", and is left out of
the convergence check.

## Line editing and history

Line editing is provided by gnureadline (GNU readline, installed
automatically on macOS and Linux), or by the stdlib readline if it is missing.

| Key | Action |
|---|---|
| Up / Down | Cycle through prior conversational prompts |
| Ctrl-R | Reverse-incremental search through history |
| Ctrl-A / Ctrl-E | Jump to start / end of line |
| Ctrl-W | Delete previous word |
| Ctrl-U / Ctrl-K | Delete to start / end of line |
| Tab | (No completion — sys_agent doesn't bind any) |

History persists across sessions; recall surfaces only real prompts, so
Up-arrow won't waste your time on `y`/`n` answers or meta-commands. To
start with a clean slate: `> ~/.config/sys_agent/history`.

## Multi-line input

Each Enter submits a message, so a pasted multi-line block would otherwise
become one conversational turn per line. Wrap it in `"""` delimiters to send it
as a single message:

| Input | Effect |
|---|---|
| A line starting with `"""` | Opens a block; any text after the `"""` is its first line |
| A line ending with `"""` | Closes the block and sends it; text before the `"""` is kept |
| `"""text"""` on one line | Sends `text` |
| Ctrl-D inside a block | Closes the block and sends it |
| Ctrl-C inside a block | Discards the block and returns to the prompt |

Continuation lines are prompted with `...` and keep their indentation. A
block is always a message to the AI: text starting with `/` inside it is not
run as a meta-command. It is saved to history as a single line, so Up-arrow
recalls it as one line that you can edit and send again.

This is plain line reading, not terminal bracketed paste, so it behaves the
same on GNU readline and libedit. Limitation: a pasted line that itself ends
in `"""`, such as a Python docstring, closes the block early.

## Review command history

`/history` renders the log as a numbered, human-readable list in **host-local
time** (the stored timestamps are UTC), paged through `$PAGER` (default
`less -RFX`, falling back to `more`). Day-change separators disambiguate
multi-session logs; edited commands show the form that actually ran, and
`skip`/`deny`/`abort` entries are tagged.

```text
/history
/history 200
/history all
```

```
# audit history — last 50 of 312 records  (host-local time)
── 2026-05-31 ──
 1.  17:11:36  systemctl status bitcoind   — Checked bitcoind service status
 2.  17:11:43  tail -100 debug.log | head -50 [edited]   — Reviewed log entries
 3.  17:11:49  bitcoin-cli getblockchaininfo (exit 1)   — Got blockchain status
 4.  17:16:29  rm -rf / [denied: recursive delete targeting the filesystem root]
```

For ad-hoc queries on the raw JSONL, `jq` is still the sharper tool:

```sh
jq -r 'select(.action=="run") | "\(.ts) [\(.returncode)] \(.command)"' \
  ~/.config/sys_agent/audit.log
jq 'select(.action=="deny")' ~/.config/sys_agent/audit.log
```
