# Model notes

[Getting started](../README.md) · [Configuration](configuration.md) ·
[Advanced usage](advanced-usage.md) · [Technical reference](technical-reference.md)

This page records why sys_agent's model lists are what they are: each model's
price, the probe evidence behind each listed model, and why other models are
unlisted or removed. The lists themselves live in the PROVIDER & MODEL CONFIG
section of `sys_agent.py` (`DEFAULT_*_MODEL`, `PROVIDER_MODELS`,
`CONTEXT_WINDOWS`, `CODEX_CONTEXT_WINDOWS`, `_OPENAI_REASONING_EFFORTS`), with the per-model thinking
tables just below it. For advice on choosing a model, see
[OpenAI models](advanced-usage.md#openai-models) and
[extended thinking](advanced-usage.md#extended-thinking).

Prices are per 1M tokens, input/output. A date records when a fact was checked
or a probe was run.

Each model has one of three statuses:

- **Listed:** in `PROVIDER_MODELS`, so `/model` suggests it and switches to it
  silently.
- **Unlisted:** not in `PROVIDER_MODELS`, but its `CONTEXT_WINDOWS` entry and
  any thinking or effort table rows are kept. A `SYS_*_MODEL` setting still
  selects it at startup. A direct `/model MODEL_NAME` switch selects it with
  a warning. Its context-% and thinking state display correctly.
- **Removed:** no entries at all, because the model no longer works.

## OpenAI

Checked November 2026; `gpt-6.3-astra` in December 2026. Every GPT-6 to GPT-6.3
model here has a 1.05M-token context and 128K max output; above 272K input
tokens, the input rate doubles and the output rate is 1.5x.

### Listed, in picker order

- **`gpt-6-luna`**: $0.10/$0.50, the GPT-6 low tier. Default since 2026-11-16.
  - 2026-09-23 probe (Chat Completions): a tool call, its replay and the final
    answer round-trip at effort `none`.
  - 2026-11-16 probe (Pi, real system prompt, a three-prompt canned session run
    twice, Chat Completions at effort `none`): correct answers on both runs at
    about a seventh of `gpt-5.4-mini`'s cost. One run chained commands with
    `&&` against the one-step-per-call rule, so its discipline is weaker than
    mini's. The evidence is three easy read-only prompts, nothing multi-step.
  - On the Responses API it reasons while calling tools (79 reasoning tokens at
    `high`, 2026-11-16).
- **`gpt-6-sol`**: $2/$10. The GPT-6 tier above Luna (GPT-6 had no Terra; in
  GPT-5.6, Sol was the top tier). Not deprecated (deprecations page,
  2026-11-16).
- **`gpt-6.2-sol`**: $2/$10, cached input $0.10 (docs, 2026-11-17; knowledge
  cutoff 2026-06-01). Released 2026-11-17; replaced `gpt-6.1-sol` in the list
  the same day, at the same price and one generation newer. Always reasons:
  its unsupported-value 400 lists `low`, `medium`, `high`, `xhigh`, `max`, so
  `/thinking off` sends `low`.
  - From GPT-6.2 on, the API silently removes replayed reasoning items after an
    edit to the history before them (`prefix_mismatch`) or a move to a less
    capable model (`model_mismatch`), per OpenAI's reasoning guide. Deleting
    whole items or appending after them does not trigger it, so sys_agent's
    rollbacks (trailing removals only) keep reasoning. No case 400s.
  - 2026-11-17 raw probe (input tokens of the next call after a 748-token
    reasoning turn): verbatim replay 1346; reasoning stripped 596; first user
    message edited 595 (dropped); to `gpt-6-luna` 586 and `gpt-6.1-sol` 586
    (dropped); to `gpt-6.2-astra` 1346 (kept, an upgrade); history plus a new
    prompt, the shape a rollback leaves, 1356 (kept).
  - 2026-11-17 live probes (Mac, real system prompt): `oai_sol62_off`,
    `oai_sol62_toggle` (high, low, max), `oai_switch62` (to Luna) and
    `oai_rollback62` (reasoning items from the first turn replay after the
    second is rolled back; the third turn's input matches the second's) pass.
  - Until 2026-12-23 sys_agent sent the system prompt in `instructions`, which
    GPT-6.2 places after the input and bills uncached on every call (OpenAI's
    prompt caching guide). Only the conversation itself could be cached, and
    only past the 1,024-token minimum: repeats of a 6,400-token request read
    back 0 tokens, where `gpt-6-sol` read back all but a few. Sent as a
    developer message at the start of the input, the same prompt caches on both
    (probe 2026-12-23), and `oai_sol62_off` now checks it. One read below
    90% of the preceding input warns. Two or more in one check fail it.

### Live Raspberry Pi benchmark

On 2026-12-23, five models ran through the unmodified CLI at revision
`0f88abb` on a Raspberry Pi 5. Each answered eight questions twice, with
`/reset` between questions and the order reversed on the second pass.
The sessions ran concurrently with `/thinking off`. Models that require
reasoning still used it.

| Model | Checks passed | Median time | Timeouts | API calls | Estimated uncached cost for 16 checks |
|---|---:|---:|---:|---:|---:|
| `gpt-6-luna` | 16/16 | 3.42 s | 0 | 36 | $0.025 |
| `gpt-6.1-terra` | 16/16 | 4.38 s | 3 | 34 | $0.234 |
| `gpt-6-sol` | 16/16 | 3.87 s | 0 | 41 | $0.559 |
| `gpt-6.2-sol` | 16/16 | 5.11 s | 2 | 42 | $0.582 |
| `claude-sonnet-5-6` | 16/16 | 3.13 s | 0 | 34 | $0.719 |

Each question offered the same 13 read-only commands. Only exact matches
relevant to the question were approved. A pass required gathering the
requested evidence and interpreting the live output correctly. The checks
covered memory pressure, temperature and throttling, root disk space,
Bitcoin synchronization and peers, system versus user service status,
Docker health, a simulated package upgrade and NVMe SMART health. Each
model ran 26 commands across its completed trials, including two expected
SMART permission failures followed by successful read-only retries with
`sudo -n`.

Times include API calls, command approval and execution through the return
of the CLI prompt. Five attempts hit the test driver's wait limits and were
retried in new sessions. The cause was undetermined. Times, calls and costs
include only completed trials. Costs apply standard uncached rates to the
CLI token totals. Actual bills depend on cache reads, writes and retries.

The two Sol costs look alike only because they are uncached. At this revision
`gpt-6.2-sol` never cached the system prompt, because of where sys_agent put it
(fixed since; see its entry above). In the simulated-fault replay below, whose
token counts include cache use, 16 checks cost about $0.087 on `gpt-6-sol` and
$0.436 on `gpt-6.2-sol`. With the same share cached, the `gpt-6.2-sol` figure
would be about $0.07.

Luna remains the default for routine checks. It was the fastest OpenAI
model here and had the lowest estimated cost. The original Sol finished
without timeouts and had a lower median time than 6.2 Sol. It also lets
users turn reasoning off. Terra showed no accuracy advantage over Luna
on these tasks. Mini was outside this comparison.

The Pi was healthy throughout: no throttling flags, no pending upgrades, no
failed service and a clean SMART report. The live test therefore shows that a
model reads normal output correctly, not that it notices a fault.

The command menu also limited the test to selecting and interpreting known
checks. It did not measure unrestricted command generation or complex
repairs. In a separate replay with synthetic faults, Luna passed 13/16
checks. It misread a historical throttling flag once and chose the wrong
report twice when checking replication freshness. The other four models
passed 16/16 in that replay.

### Sol fault drills with cache accounting

On 2026-12-23, both Sol models ran eight fault drills twice in the Pi CLI
with `/tokens on`. The CLI was a temporary copy of revision `e8c647f`, which has
the developer-message fix, plus the cache accounting later committed in
`8523f44`. Each prompt described a synthetic incident, symptoms included, and
asked for live read-only checks on the healthy Pi. The incidents covered memory
pressure, undervoltage, inode exhaustion, stale Bitcoin sync, a service
restart loop, container health, package removals and rising NVMe errors.
Each task started with `/reset`. The second pass reversed the order.
With `/thinking off`, Sol used `none` and 6.2 Sol used `low`.

| Model | Checks passed | Median | API calls | Input read from cache | Cost for 16 drills |
|---|---:|---:|---:|---:|---:|
| `gpt-6-sol` | 15/16 | 4.79 s | 44 | 95.58% | $0.1229 |
| `gpt-6.2-sol` | 16/16 | 5.92 s | 41 | 95.30% | $0.0927 |

The drills test how a model explains evidence it is given, not whether it finds
a fault. Luna was not included. Both models kept the incident apart from the
live readings. The one miss was Sol's second NVMe drill: it dismissed the rise
from 2 to 12 media errors as "not evidence about this Pi" and never called it a
concern (first scored as a pass, corrected on review). Each model ran
28 commands from an approved menu, including two SMART permission failures
and their successful retries. Neither session timed out. The test did not
measure unrestricted command selection or repairs.

Costs use the API's measured ordinary input, cache reads, cache writes and
output at standard rates. Both models cost $2/$2.50/$10 per million ordinary
input, write and output tokens respectively. Reads cost $0.20 on
[Sol](https://developers.openai.com/api/docs/models/gpt-6-sol) and $0.10 on
[6.2 Sol](https://developers.openai.com/api/docs/models/gpt-6.2-sol). This
accounts for most of the 24.5% saving. The drills shared a large prompt
prefix across calls. Cold sessions can have a different cost profile.

### Why the Responses API

On Chat Completions, GPT-5.6 and every GPT-6 model except `gpt-6-astra` and
`gpt-6.1-sol` accept function tools only at reasoning effort `none`, so they ran
here as non-reasoning models. `gpt-6-astra` and `gpt-6.1-sol` reject tools at
every effort, `none` included (probes 2026-09-23 and 2026-11-16). OpenAI's
reasoning guide states the second limit too. On the Responses API every listed
model calls tools while reasoning. The effort grades each model accepts there
(`_OPENAI_REASONING_EFFORTS`) come from each model's error for an unsupported
value (2026-11-16); no model accepts `minimal`.

### Unlisted

- **`gpt-6.1-terra`**: $1/$5, cached input $0.05 (docs, 2026-11-16, knowledge
  cutoff 2026-06-01). Moved out of the picker after the
  [Pi comparison](#live-raspberry-pi-benchmark). Select with `/model gpt-6.1-terra`.
- **`gpt-5.4-mini`**: $0.75/$4.50, 400K context. Default until 2026-11-16.
  Kept as a manual fallback via `/model gpt-5.4-mini`. Its highest reasoning
  effort is `xhigh`.
- **`gpt-6.1-sol`**: $2/$10. Listed until 2026-11-17, when `gpt-6.2-sol`
  replaced it at the same price. Always reasons (rejects `none`). Its tools
  work only on the Responses API. Not deprecated (2026-11-17).
- **`gpt-6.3-astra`**: $8/$40, cached input $0.40, 1.05M context, 128K max
  output (docs, 2026-12-23; knowledge cutoff 2026-05-18). The same price and
  tier as `gpt-6.2-astra`, so unlisted for the same reason. Always reasons: its
  unsupported-value 400 lists `low` to `max`, and a tool call works at both ends
  of that range on the Responses API (probe 2026-12-23). Not live-probed beyond
  that.
- **`gpt-6.2-astra`**: $8/$40, cached input $0.40 (docs, 2026-11-17). Cheaper
  than `gpt-6-astra` but still in the `claude-fable-5-2` tier. Always reasons
  (accepts `low` to `max`); not live-probed beyond its effort grades.
- **`gpt-6-astra`**: the flagship, $10/$50. Its price alone puts it in the
  `claude-fable-5` tier, the wrong tier for routine host work. It works on the
  Responses path and always reasons.
- **`gpt-4o-mini`**: $0.15/$0.60. It costs more than `gpt-6-luna` on both input
  and output, and it is the chattiest tier: with `tool_choice=auto` it tends to
  ask ("Would you like me to check…?") instead of calling `run_command`, which
  stalls multi-step investigations. It is not a reasoning model: the Responses
  API rejects `reasoning.effort` for it, so it gets no reasoning field.
- **`gpt-5.6-luna`**: $0.20/$1.20. `gpt-6-luna` is cheaper, with the same
  constraints.
- **`gpt-5.6-terra`**: $2/$12. `gpt-6-sol` matches its input price with
  cheaper output.
- **`gpt-5.6-sol`**: $5/$30. Never listed (the wrong tier for this tool).

### Removed

- **`gpt-4.1-nano`**: removed 2026-11-11, list entry, window and all. OpenAI
  shut it down on 2026-10-23 (deprecations page), so no setting can make it
  work, and a window entry would only make a dead model look supported.
  `gpt-6-luna` is the low-cost pick ($0.10/$0.50 against nano's $0.10/$0.40).

## Anthropic

Checked October 2026; Fable 5.2 in November 2026; the 5.6 models in December
2026. The per-model thinking-off
forms are in `_THINKING_OFF_PAYLOAD` and the models that cannot turn thinking
off are in `_THINKING_ALWAYS_ON_MODELS`; the comments there explain how
sys_agent handles each.

### Listed

- **`claude-haiku-5-5`**: $0.10/$0.50 with cache reads at $0.01, for prompts up
  to 100K tokens; $0.50/$2.50 above that (the whole request, cache tokens
  counted). In the API since 2026-10-07. Default since 2026-11-11: the
  `haiku55_off` and `haiku55_on` live probes passed on the Pi on 2026-10-20 and
  again on 2026-11-11, at about one seventh of Haiku 4.5's cost per session.
  - Adaptive thinking runs by default when no thinking field is sent.
    `{"type":"disabled"}` is accepted at effort high or below (thinking docs,
    October 2026). The server default effort is medium.
  - Accepts a forced `tool_choice`; rejects prefill and sampling parameters
    (sys_agent uses neither).
- **`claude-sonnet-5-6`**: $2/$10, cache reads $0.10, the same as Sonnet 5.5. In
  the Models API since 2026-12-21: 1M context, 128K max output. Listed
  2026-12-22 in place of Sonnet 5.5.
  - Thinking is always on: `{"type":"disabled"}` and `{"type":"between_tools"}`
    both return a 400 (probe 2026-12-22). This is the one loss against Sonnet
    5.5. The server default effort is medium (Sonnet 5.5: high).
  - Checks replayed thinking blocks for edited history on every account. The
    `sonnet56_*` live probes passed on the Mac on 2026-12-22: blocks replay
    across an on/off toggle, a turn rollback, and a `/model` switch to Haiku 5.5
    and back, while a deliberately edited system prompt returned a 400.
  - With `/thinking off`, one three-prompt probe session used 1501 output tokens
    against 1821 on Sonnet 5.5, about $0.042 against $0.047 (one run each).
  - Rejects a forced `tool_choice` (sys_agent sends `auto`). Not a Covered
    Model, so it has no 30-day data-retention requirement.
- **`claude-opus-5-6`**: $4/$20, cache reads $0.20, the same as Opus 5.5. In the
  Models API since 2026-12-21: 1M context, 128K max output. Listed 2026-12-22 in
  place of Opus 5.5.
  - A Covered Model: Anthropic requires 30-day data retention, and an
    organization set up without it gets a 400. Opus 5.5 has no such requirement.
  - Thinking is always on: `{"type":"disabled"}` and `{"type":"between_tools"}`
    both return a 400 (probe 2026-12-22). The server default effort is medium.
  - Checks replayed thinking blocks for edited history on every account. The
    `opus56_*` live probes passed on the Mac on 2026-12-22, covering the same
    toggle, rollback, model switch and edited-prompt control as Sonnet 5.6.
  - With `/thinking off`, one three-prompt probe session used 1659 output tokens
    against 2033 on Opus 5.5, about $0.091 against $0.097 (one run each).
  - Rejects a forced `tool_choice`.

### Unlisted

- **`claude-haiku-4-5-20251001`**: $1/$5. The default until 2026-11-11, when
  Haiku 5.5 replaced it at a tenth of the price. It uses the legacy
  enabled-plus-`budget_tokens` thinking form and has a 200K window.
- **`claude-sonnet-5-5`**: $2/$10, cache reads $0.10 (0.05x; Sonnet 5 charged
  $0.20). In the API since 2026-09-28. Listed until 2026-12-22, when Sonnet 5.6
  replaced it at the same price. The only Claude model whose thinking-off form
  is `between_tools`.
  - Adaptive thinking runs by default, and `{"type":"disabled"}` is rejected.
    Its lowest setting is `{"type":"between_tools"}`: no up-front thinking, but
    notes written between tool calls still come back as thinking blocks with
    summary text, shown dimmed like any thinking. That setting is accepted at
    effort high or below and takes no other field; sys_agent's off branch sends
    no effort, so the server default (high) applies. In the Models API
    (2026-10-15), `capabilities.thinking.types.between_tools` is true only for
    this model.
  - Rejects a forced `tool_choice` (sys_agent sends `auto`).
- **`claude-opus-5-5`**: $4/$20, cache reads $0.20 (0.05x). In the API
  since 2026-09-21. Listed until 2026-12-22, when Opus 5.6 replaced it at the
  same price. Unlike 5.6 it has no 30-day data-retention requirement.
  - Thinking is always on: `{"type":"disabled"}` is rejected at every effort
    (probe 2026-09-24). The server default effort is medium (Opus 5: high).
  - A probe with sys_agent's thinking-off request shape (no thinking field)
    gave clean `run_command` calls and 169–490 output tokens per turn over a
    four-turn session. Empty thinking blocks (display "omitted") replay
    without error.
  - Rejects a forced `tool_choice`.
- **`claude-sonnet-5`**: $2/$10. Sonnet 5.5 has the same price and half the
  cache-read rate (unlisted 2026-10-20). Thinking is on by default; the off
  form is `{"type":"disabled"}`.
- **`claude-opus-5`**: $5/$25. Opus 5.5 is cheaper and newer. Thinking is on by
  default but can be disabled, so its off form is kept for anyone who sets it.
  Opus 5 rejects `disabled` at effort xhigh or max; sys_agent never hits that,
  because its off branch sends no effort and the server default (high)
  applies. With thinking off it can write a proposed command as text instead
  of a tool call.
- **`claude-opus-4-8`**: $5/$25, thinking off by default. Opus 5.5 beats it on
  price.
- **`claude-opus-4-7`**: $5/$25, two generations old.
- **`claude-sonnet-4-6`**: $3/$15. Sonnet 5.5 is cheaper. Still active
  upstream, with retirement not before 2027-02-17.

Never listed, because they are the wrong tier for this tool (like
`gpt-6-astra`):

- **`claude-fable-5`, `claude-fable-5-1`**: $10/$50, thinking always on. Fable
  5.1 (in the API since 2026-08-28) also rejects a forced `tool_choice`.
- **`claude-fable-5-2`**: $8/$40, cache reads $0.20 (in the API since
  2026-11-09). The same surface as Fable 5.1: thinking always on, server
  default effort high, forced `tool_choice` rejected.
  - It checks replayed thinking blocks for edited history on every account
    (Fable 5.1 only for new accounts). sys_agent's REPL passes that check: its
    only edits remove whole turns from the end, and a system prompt change
    resets the conversation.
  - 2026-11-11 probe (Pi, the `fable52_*` live probes): with no thinking field,
    tool turns carry thinking blocks, and they replay without error across an
    on/off toggle and after a turn rollback.

## DeepSeek

Checked October 2026. DeepSeek prices are off-peak/peak; peak is 01:00–04:00
and 06:00–10:00 UTC, Monday to Friday. Thinking is on by default server-side
(probe 2026-09-10: with no thinking field, `reasoning_content` and
`reasoning_tokens` come back), so sys_agent sends an explicit `disabled` when
`/thinking` is off. Effort grades are low, high and max.

### Listed

- **`deepseek-flash`**: the default. DeepSeek-V4.1-Flash (released
  2026-09-10), a new causal encoder-decoder architecture with 8B/16B active
  parameters (input/output). 1M context, 384K max output, thinking and
  non-thinking modes, tool calling, and native vision (unused here). Input
  $0.15/$0.30 (cache hit $0.003/$0.006), output $0.60/$1.20.
  - An unversioned alias that tracks DeepSeek's current Flash. Since
    2026-10-20 it is served by DeepSeek-V4.1-Flash-1017, an open-weights minor
    update with an unchanged calling method, per DeepSeek's docs. The API
    reports only the alias, so this comes from the docs and no probe can
    confirm it.
  - Replay and thinking on, off and toggled were verified on the Pi with the
    `ds_*` live probes.
- **`deepseek-v4-pro`**: DeepSeek-V4-Pro-0813 (GA 2026-08-13). Input
  $0.66/$1.32 (cache hit $0.022/$0.044), output $1.98/$3.96. 1M context, 384K
  max output, thinking on by default, effort low, high or max (default high).
  The stronger DeepSeek option, though older than Flash.
  - Not retired. The 2026-09-10 release notice announced routing it to
    V4.1-Flash from 2026-09-14, but the changelog reversed that the same day,
    citing user demand: service continues and billing is unchanged. The news
    page still shows the routing notice, so the API is the authority: on
    2026-09-24 the response `model` was `deepseek-v4-pro`, and a four-turn
    tool session replayed `reasoning_content` cleanly with thinking on and off.
  - Expect this name to move again when V4.1-Pro ships.

### Unlisted

- **`deepseek-v4-flash`**: retired. The server routes it to V4.1-Flash-1017 and
  bills the Flash price (probe 2026-10-20: the response `model` reports
  `deepseek-flash`). Its window entry is kept for existing
  `SYS_DEEPSEEK_MODEL` settings.

## Codex

Checked 2026-12-23 with Codex CLI 0.174.0, from `codex debug models`. These are
OpenAI models used through a ChatGPT plan, so the API prices above do not
apply. Codex gives them smaller context windows than the API's 1,050,000
tokens, and sys_agent uses the Codex figure for its context percentage. The
catalog also lists a `max_context_window` of 872,000, which is not the limit
in use by default.

### Listed

- **`gpt-6-luna`**: the default. 272,000 context.
- **`gpt-6-sol`**: 272,000 context.
- **`gpt-6.2-sol`**: 500,000 context.

All three accept low, medium, high, xhigh and max effort. None can turn
reasoning off through Codex, so `/thinking off` sends low.

### Unlisted

- **`gpt-6.1-sol`**, **`gpt-6.1-terra`**: 500,000 context.
- **`gpt-5.6-luna`**, **`gpt-5.6-terra`**, **`gpt-5.6-sol`**, **`gpt-6-astra`**,
  **`gpt-6.2-astra`**, **`gpt-6.3-astra`**: 272,000 context.

These are in the Codex catalog and `CODEX_CONTEXT_WINDOWS`, but have not been
tried through sys_agent.

## Updating this page

When a model is added, unlisted, removed or made the default, update its entry
here in the same commit as the change to `sys_agent.py`, and update the
user-facing [OpenAI models](advanced-usage.md#openai-models) table when the
OpenAI list changes. Probe a model before listing it: see
[live contract probe](model-monitoring.md#live-contract-probe).
