# Technical reference

[Getting started](../README.md) · [Configuration](configuration.md) ·
[Advanced usage](advanced-usage.md) ·
[Technical reference](technical-reference.md)

Implementation details for maintainers and users who want to inspect how host
information, execution, and logging work.

## Runtime snapshot: services and processes

Alongside the static host facts, startup probes capture a point-in-time
snapshot of what the machine is actually running, so the model uses real
service and process names on the first turn instead of burning a round trip to
discover them. Four keys are injected into the facts when non-empty:

- **`running_services`** — the active services. On Linux, the running `systemd`
  service units (`systemctl list-units --type=service --state=running`); empty
  on hosts without `systemd`, or where the bus is unreachable (e.g. inside a
  container). On macOS, the currently-running `launchctl` jobs with Apple
  system agents and per-GUI-app jobs filtered out (see the platform note),
  leaving the user-relevant daemons (Homebrew, vendor helpers, custom
  LaunchAgents/Daemons).
- **`running_services_user`** (Linux/systemd) — the running **per-user** units
  from `systemctl --user`, the manager where a user's own services live (e.g. a
  `bitcoind.service` you start with `systemctl --user`, invisible to the
  system-scope list above). Present only when non-empty, which requires a
  reachable user D-Bus session: present when sys_agent runs in the invoking
  user's login session (keep it alive headless with
  `loginctl enable-linger <user>`), absent under sudo, cron, or a user without
  linger. The system prompt tells the model to match scope to the list a unit
  appears in — `systemctl --user status <unit>` and `journalctl --user -u
  <unit>` for these (no sudo), `systemctl status` / `journalctl -u` for the
  system list — and that `journalctl` is the log source for a service rather
  than hunting `/var/log`.
- **`failed_services`** (Linux/systemd) — SYSTEM service units in a **failed**
  state at probe time (`systemctl list-units --type=service --state=failed`),
  empty on a healthy host and under the same conditions that empty
  `running_services` (no systemd, unreachable bus). High-signal for turn-one
  triage: a unit named here is a failure the model would otherwise spend a
  discovery pass finding. The system prompt has it confirm the unit is still
  failed and read the cause (`systemctl status <unit>`, `journalctl -u <unit>`)
  before acting, since a unit may have been restarted since startup. SYSTEM
  scope only — user-scope failures carry the same bus-availability caveat as
  `running_services_user` and are left to an explicit `systemctl --user
  --failed`.
- **`top_processes`** — the top processes by resident memory (RSS), 10 by
  default (`SYS_TOP_PROCESSES`). Processes sharing a name are aggregated into a
  single entry with summed RSS and an instance `count`, so a worker pool reads
  as one `gunicorn ×8` line rather than eight rows. On Linux this is read
  straight from `/proc` — no `ps` dependency, so it behaves identically across
  distros, init systems, and userlands; on macOS via `ps -axo rss=,comm=`.

Both are a **snapshot taken at startup**, not live state: a process that is hot
at launch may be idle later, and the service list reflects startup. The model
is instructed to use them for naming and orientation but to confirm current
state with a command before acting on a reading. `/facts refresh` re-probes.

**Privacy.** Only the process *name* is recorded — the executable basename,
never its arguments — so secrets passed on a command line (`--password=…`, API
tokens) are dropped before anything is sent to the model.

**Platform note.** The two service lists are intentionally asymmetric. Linux
includes system units (`dbus`, `polkit`, `systemd-*`); macOS drops the
equivalent Apple tier (`com.apple.*`) plus launchd's per-GUI-app jobs
(`application.*`), because launchd registers hundreds of these that would
otherwise bury the handful of services worth naming. The macOS filter lives in
the `_DARWIN_SERVICE_SKIP_PREFIXES` tuple in `sys_agent.py`; extend it if a
host's noise differs. Expect the service list to carry far more signal on a
server — where it names your actual workload — than on a desktop, where it is
mostly background updaters.

## Hardware identity

Alongside the OS facts, startup resolves what the machine *is* — not just
which OS it runs — and injects it as a `hardware` block:

```json
"hardware": {
  "model": "Raspberry Pi 5 Model B Rev 1.0",
  "platform_class": "sbc",
  "memory_gb": 7.9,
  "swap_gb": 0.2
}
```

On a recognized cloud instance the block also carries a `cloud` label:

```json
"hardware": {
  "model": "t3.micro",
  "vendor": "Amazon EC2",
  "platform_class": "vm",
  "memory_gb": 0.9,
  "swap_gb": 0.0,
  "cloud": "aws"
}
```

| Field | Source (Linux) | Source (macOS) |
|---|---|---|
| `model` | `/proc/device-tree/model` (SBCs), else DMI `product_name` | `sysctl hw.model` |
| `vendor` | DMI `sys_vendor` | `Apple` |
| `platform_class` | see below | battery in `pmset -g batt` → `laptop`, else `desktop` |
| `memory_gb` | `/proc/meminfo` MemTotal | `sysctl hw.memsize` |
| `swap_gb` | `/proc/meminfo` SwapTotal (`0` = none) | — |
| `cloud` | DMI vendor/product needle, else `bios_version`/`bios_vendor` (Xen-gen EC2), else Azure `chassis_asset_tag` | — |
| `cpu_model` | — | `machdep.cpu.brand_string` |

`platform_class` is one of `container | vm | sbc | laptop | desktop | server`,
resolved in that precedence order (a Pi inside Docker reads as `container`):
container detection (`/.dockerenv`, cgroup probe), then
`systemd-detect-virt --vm` (DMI vendor/product needles as fallback), then
device-tree presence, then the SMBIOS chassis-type code. Placeholder DMI junk
("To Be Filled By O.E.M.") is filtered out rather than surfaced as identity.
Fields are attached only when resolved; everything is static, unprivileged,
and effectively free at startup. On macOS the laptop/desktop split keys on
battery presence, not the model string — Apple Silicon identifiers
(`Mac15,6`) no longer encode the form factor.

**Why it matters.** The hardware identity tells the model which telemetry
classes are even plausible before it proposes anything: PMIC rails and
`vcgencmd` on a Raspberry Pi, battery/`pmset`/`upower` on a laptop, IPMI on
a server, "you can't measure that" inside a VM. The system prompt pairs the
block with two rules: a negative capability claim ("there is no live wattage
reading on this host") must be verified with a one-line probe before being
asserted, and on a Raspberry Pi the model is pointed directly at
`vcgencmd get_throttled` and (Pi 5) `vcgencmd pmic_read_adc` for live
undervoltage/throttle state and per-rail power draw. The startup tool probe
now also detects `vcgencmd`, `sensors`, `upower`, `dmidecode`, and
`ipmitool`, so tool presence corroborates the hardware identity.

The default facts also enumerate `/sys/class/hwmon/*/name` on Linux as
`hwmon_sensors` (e.g. `cpu_thermal`, `rpi_volt`, `pwmfan`, `nvme`) — derived
from sysfs, not a curated map — so the sensor channels that exist on the
host are listed in context rather than guessed.

**Performance history (`sar`).** The tool probe also detects `sar`, `sadf`,
`iostat`, and `mpstat` (the `sysstat` package). Because installing `sysstat`
puts `sar` on `PATH` while collection stays off until `ENABLED="true"` in
`/etc/default/sysstat` on Debian and Raspberry Pi OS, a `sar_history` fact is
added whenever `sar` is present: `data_dir` (`/var/log/sysstat` or
`/var/log/sa`, omitted if neither exists) and `daily_files`, the count of
`saDD` / `saYYYYMMDD` data files. `daily_files: 0` means installed but never
collected. It is a directory listing only; the metrics themselves stay a
`sar` command away.

**Memory policy (Linux).** A `memory_policy` block records the memory
settings the kernel is actually using, read from `/sys` and `/proc` rather
than from config files, because the two can disagree:

```json
"memory_policy": {
  "cgroup": "v2",
  "cgroup_memory": true,
  "psi": true,
  "swappiness": 25,
  "swap_kinds": ["file"],
  "zswap": true
}
```

| Field | Source | Meaning |
|---|---|---|
| `cgroup` | `/sys/fs/cgroup/cgroup.controllers` (or `unified/`) | `v2`, `hybrid`, or `v1` |
| `cgroup_memory` | v2: root `cgroup.controllers`; v1/hybrid: `/proc/cgroups` `enabled` | memory controller active |
| `psi` | `/proc/pressure/memory` readable | pressure-stall telemetry available |
| `swappiness` | `/proc/sys/vm/swappiness` | live value |
| `swap_kinds` | `/proc/swaps` (`/dev/zram*` reported as `zram`) | what backs swap; omitted with no swap |
| `zswap` | `/sys/module/zswap/parameters/enabled` | compressed swap cache; omitted if not built |

`cgroup_memory` is the field that matters most. Raspberry Pi firmware adds
`cgroup_disable=memory` to the kernel command line, so on a stock Pi OS
install systemd's `MemoryHigh=` and `MemoryMax=` limits do nothing, although
`systemctl show` still prints them. When the field is `false` the system prompt
tells the model not to count those limits as protection. Turning the controller
on takes `cgroup_enable=memory` in `/boot/firmware/cmdline.txt` and a reboot.
The Pi kernel also ships with PSI off until `psi=1` is added there. On a 6.12 Pi
kernel `/proc/cgroups` has no `memory` row even with the v2 controller active,
so on v2 the root `cgroup.controllers` is the only source checked.

`swappiness` is read live because the persisted setting may not be the one in
effect. On Debian, `/etc/sysctl.conf` is linked as
`/etc/sysctl.d/99-sysctl.conf` and loads after files such as `99-memory.conf`,
so a value set in `/etc/sysctl.conf` wins.

The raw `/proc/cmdline` is not read. It can list a setting and its opposite,
and it carries identifiers such as `root=PARTUUID`. Pressure averages,
per-cgroup `memory.events` counters, and swap in use change constantly, so they
are left to commands.

**Cloud classification.** When DMI identifies a recognized cloud platform, the
hardware block carries a `cloud` label (`aws | gcp | azure | oci |
digitalocean`). It is a *classification*, not identity — it says "an EC2
instance," never which instance or whose account — derived from the same
world-readable DMI fields VM detection already reads (vendor/product needles,
with Azure's fixed `chassis_asset_tag` as its discriminator, since Azure shares
the generic "Microsoft Corporation" vendor with on-prem Hyper-V). Nitro-
generation EC2 is caught by its `sys_vendor` of "Amazon EC2"; Xen-generation
instances (t2/m4/…) report `sys_vendor` "Xen" / `product_name` "HVM domU" with
no "amazon" string, so they fall back to the BIOS, which stamps
`bios_version` "4.11.amazon" (or `bios_vendor` "Amazon"). The world-readable
`/sys/hypervisor/uuid` would also identify Xen-EC2 but is a UUID-class file, so
it is deliberately left unread. No metadata service is contacted at startup.

The label steers command strategy: on a cloud VM, storage is network-attached
(a full root disk is a volume resize via the provider, not local `parted`) and
connectivity is governed by provider-level security groups / NACLs on top of
host `iptables`/`ufw`, so a capacity or reachability question may have its real
answer at the provider. Instance metadata (region, AZ, instance-type,
instance-id, IAM role) is deliberately **not** pre-loaded; the system prompt
has the model query IMDS (`169.254.169.254`, IMDSv2 token flow) or GCP's
`metadata.google.internal` on demand only when a task needs it, and treat
instance-id, account-id, and IAM role as sensitive.

**Temporal orientation.** The default facts include `timezone`,
`boot_time` (ISO-8601 local), and `uptime_hours`, resolved from `/proc/uptime`
on Linux and `kern.boottime` on macOS. These are stable startup facts — the
model uses them to interpret log timestamps and gauge reboot recency without a
probe, while current wall-clock and live uptime are still a `date`/`uptime`
away. `swap_gb` rounds out the memory picture: a value of `0` means no swap is
configured, so on a low-RAM host memory pressure ends in OOM-kills rather than
swapping — context the model weighs when diagnosing killed processes.

## Command shell

Commands run in `bash` when it is on `PATH`, otherwise in `/bin/sh`. The facts
report it as `command_shell` with its version, for example
`/usr/bin/bash (bash 5.2.15(1)-release)`. Your own shell is listed separately
as `login_shell`; it is not used to run commands.

Models write bash. On Debian `/bin/sh` is dash, where some bash syntax fails
with an error and some does not: `192.168.7.{60..62}` stays literal and exits
0, so a scan over it checks nothing. The version is included because macOS
ships bash 3.2, which has no associative arrays or `mapfile`.

## Sudo availability

Each approved command runs in a new session with no terminal, so sudo cannot
ask for a password there. A plain `sudo <cmd>` fails immediately with "a
terminal is required to read the password" unless the account has a
passwordless (`NOPASSWD`) rule. A password you typed into sudo in your own
terminal does not help, because sudo ties that cached credential to the
terminal it was entered on.

Startup probes this once with `sudo -n true`, spawned the same way as an
approved command, and injects the result as `sudo`:

| Value | Meaning |
|---|---|
| `passwordless` | sudo works from the agent |
| `password_required` | sudo fails from the agent, including when the user has no sudo rights |
| `running_as_root` | sys_agent itself runs as root; sudo is unnecessary |
| `not_installed` | no `sudo` on the host |

If the probe times out or cannot spawn, the key is omitted rather than
guessed. The system prompt tells the model not to propose sudo commands under
`password_required`. It should try an unprivileged command first. If root is
genuinely needed, it gives you the command as text to run yourself and asks
you to paste back the output. It must never ask for your password or work
around the prompt with `sudo -S` or an askpass helper.

Only running a command gives the right answer. Checking a cached credential
(`sudo -n -v`) fails on a passwordless Pi, and asking whether a command is
permitted (`sudo -n -l true`) succeeds on a Mac that needs a password. The
probe takes 5 to 50 ms. On a passwordless host it adds three lines to the
system auth log per startup or `/facts refresh`: the `/usr/bin/true` command
and a root session opening and closing. `test_hardware.py` checks the fact
against a real `sudo true` run through `execute()`.

## Session and configuration changes

`session_via` says how you reached the session, so the model can judge whether
a mistake would lock you out:

| Value | Meaning |
|---|---|
| `ssh` | an `SSH_*` variable is set, or `sshd` or `mosh-server` is an ancestor process |
| `local` | neither, outside tmux and screen |
| `unknown` | inside tmux or screen with no SSH variable, or the process list is unavailable |

Both signals are needed. `sudo sys_agent` strips the variables, and a tmux
server is not a child of `sshd`. The address you connect from is not collected.

Two system-prompt rules cover changes you have asked for. As with the other
prompt rules, nothing enforces them in code, so check for these steps at the
approval prompt.

- **Editing a configuration file:** back it up, check the syntax before
  reloading (`sshd -t`, `nginx -t`, and so on), restore the backup if the check
  fails, then confirm the change took effect. Sudoers is edited as a copy and
  checked with `visudo -cf` before it is installed, because a broken file
  disables `sudo` itself.
- **Changes that can cut access** (sshd, firewall, network, SSH keys): say
  what could be lost and keep the SSH port open. Where possible, schedule an
  automatic restore with a `systemd-run` timer before the change, and cancel it
  only after you confirm that a new connection works. This also covers a
  `local` session, because sys_agent cannot reach its model without a network.

**Read the undo command before you approve it.** It must reverse the same file
the change touches: `rm -f` for a file being added, or a copy from the backup
back to the original for a file being edited. Models usually get this right,
but not always. In simulated SSH changes with the three default models, 1 of
the 13 runs that made a change scheduled an undo for the wrong file, which
would have restored nothing.

If you are locked out, wait for the timer. If you are not, and the model did
not cancel it, stop it yourself:

```sh
sudo systemctl stop sys-agent-rollback.timer
```

## SMART over USB bridges

The injected host facts include a mount-first disk topology under `disks`
(mounts, sizes, fstype, and a `device` sub-record per physical disk with model,
transport, and rotational flag). On macOS, Time Machine snapshot automounts
under `/Volumes/.timemachine/` are filtered out — a host with regular local
backups mounts dozens of them, all reporting the destination volume's identical
totals — while the backup destination volumes themselves are kept. For
USB-attached disks, two extra fields are resolved at startup so the model can
read SMART/health without a probing round trip:

- **`usb_ids`** — the USB bridge's `vendor:product` (e.g. `04e8:4001`),
  resolved at runtime from `udevadm` (sysfs fallback when udevadm is absent).
- **`smartctl_device_type`** — the `smartctl -d` pass-through token for that
  bridge (e.g. `sntasmedia`), present only when the bridge is recognized.

```json
"disks": {
  "mounts": [{
    "mount": "/media/pi/T7",
    "device": {
      "name": "/dev/sda",
      "model": "PSSD T7",
      "transport": "usb",
      "rotational": false,
      "usb_ids": { "vendor": "04e8", "product": "4001" },
      "smartctl_device_type": "sntasmedia"
    }
  }]
}
```

**Why this is needed.** A USB enclosure hides whether the drive behind it is
SATA or NVMe, so a bare `smartctl -a /dev/sdX` often fails to auto-detect it and
the correct `-d` token is bridge-chip-specific. With `smartctl_device_type`
present the model goes straight to `smartctl -d sntasmedia -a /dev/sda`; when
only `usb_ids` is present (an unrecognized bridge) the prompt steers it to try
`-d sat`, then the NVMe pass-through types.

**Minimal hard-coding.** The `vendor:product` pair is derived at runtime — only
the small chip→token map (`_USB_BRIDGE_SMART_HINTS` in `sys_agent.py`) is
hard-coded, because that mapping is not derivable from anything the kernel
exposes. It mirrors the `KNOWN_BRIDGE_HINTS` table in the external companion
`disk_smart.py` (not included in this repository); maintainers using both
should keep their mappings in sync.

**Interpreting NVMe counters.** The system prompt also tells the model that
Unsafe Shutdowns, Warning/Critical Composite Temperature Time, and Error Log
Entries are *cumulative lifetime totals* — to be read as a rate of change, not
as alarming absolutes — and that an unsafe-shutdown count is low-signal on a
USB-bridged drive (many bridges never forward the NVMe shutdown notification, so
it climbs even on clean unmounts).

## Update check

At startup a background thread checks whether the running `sys_agent.py` is
the version on GitHub `main`. It reports only; it never downloads or replaces
code, because an agent that runs shell commands must not change itself
without being asked.

1. The git blob hash of the running file (what `git hash-object` prints) is
   compared with the `sha` that the GitHub contents API reports for
   `sys_agent.py` on `main`. If they match, nothing is printed. No version
   constant is involved, so the check works for a clone, a copied file, or
   `uv run`.
2. If they differ and the file is in a git checkout, `git rev-parse HEAD` gives
   the local commit, and the compare API (`compare/<HEAD>...main`) classifies
   it. GitHub answers, so the check never runs `git fetch` or touches the
   repository.

| Situation | Startup line |
|---|---|
| File matches `main` | none |
| Checkout is behind `main` | `update available: N commits behind GitHub main — run: git -C <dir> pull` |
| Checkout has diverged from `main` | `this checkout has diverged from GitHub main (N behind, M ahead)` |
| HEAD not on GitHub (unpushed commits) | `… differs from GitHub main and this checkout has commits GitHub does not` |
| Not a git checkout, or git missing | `sys_agent.py differs from GitHub main (an update, or local edits)` |
| Checkout ahead of `main`, or equal with uncommitted edits | none |

The compare direction is easy to misread: `compare/BASE...HEAD` describes
`main` relative to the local commit, so status `ahead` means the local copy is
behind.

Startup waits at most one second for the result at the banner. A slower result
is printed before a later prompt, never over the input line. Any failure
(offline, DNS, the unauthenticated 60 requests/hour limit, unexpected JSON) is
silent. Each startup makes at most two requests to `api.github.com`. They
carry your IP address, a `sys_agent-update-check` User-Agent, and, in the
second request, the local HEAD commit id. No host facts are sent. Disable with
`SYS_UPDATE_CHECK=off`.

[`/version`](advanced-usage.md#version-and-update-status) runs the same check
on demand and prints every outcome, including the ones startup keeps quiet
(up to date, ahead, local edits, and the reason a check failed). It runs even
with `SYS_UPDATE_CHECK=off`, because the user asked for it.

## Safety model

Execution controls:

1. **Approval prompt** (default-on, per-command). Every `run_command` shows
   the exact shell string, the model's stated reason, and the CWD before any
   subprocess is spawned. Default answer is `y` so casual `Enter` runs it —
   read the line. Per command: `y` run, `n` skip (the agent
   continues), `e` edit, `q` stop the whole workflow. Ctrl-C stops the
   workflow from anywhere in the turn — killing a running command's process
   group first — and returns to the prompt; it never ends the session. Under
   `/auto on` there is no per-command prompt, so Ctrl-C is the only way to
   break out of a run.
   The command and reason are shown with every control character and
   invisible Unicode format character (terminal escape sequences, carriage
   returns, bidi overrides, zero-width characters) written out as `\xNN` /
   `\uNNNN`, so a proposed command cannot erase or rewrite part of itself on
   screen. A warning line says when escapes are present, and such a command
   always gets the prompt, even under `/auto on`. Tabs and the newlines of a
   multi-line command are shown as they are.
2. **Local hard-deny list** (always-on). A short set of irrecoverable command
   patterns is blocked before the approval prompt is even shown. The model
   cannot disable this and `/auto on` cannot bypass it. Matching is
   intent-based (argv inspection through wrappers like `sudo`/`env`/`timeout`).
   Editing a command with `e` re-runs the check on the edited string, so what
   is actually spawned is always what was matched — an edit cannot walk a
   denied pattern past the gate. See `is_denied()` and the `_DENY_*` /
   `_FORKBOMB_RE` tables in `sys_agent.py`.
3. **Command timeout** (120s wall-clock per command by default, configurable
   via `SYS_COMMAND_TIMEOUT`). Prevents runaway model loops from hanging the
   REPL on a single command. The model can request a different limit for one
   command, such as a package upgrade, with the optional `timeout_seconds`
   argument. A request is capped at `SYS_COMMAND_TIMEOUT_MAX` (3600s), or at
   the default if you set that higher, and the approval prompt shows it as a
   `TIMEOUT:` line. An unusable value falls back to the default. On timeout — and on Ctrl-C — the command's entire
   process group is signalled, not just the shell: SIGTERM first, then SIGKILL
   for anything still in the group after a grace period. A descendant that
   ignores SIGTERM (or outlives the shell that spawned it) is still cleaned
   up while it remains in that process group. Descendants that create a separate
   session or group are outside this cleanup mechanism.

   Root-owned processes are a second limit. `sudo` passes SIGTERM to the
   command it started but not to that command's children, and sys_agent may not
   signal them, so stopping `sudo apt-get` can leave `dpkg` running. After
   every stop the process group is checked with `ps`, and anything left is
   named with its pid: in the result the model reads, on screen after Ctrl-C,
   and in the audit log. It is not killed with `sudo kill`, because letting
   `dpkg` finish is safer than cutting it off. The model is told that exit
   `124` does not mean nothing changed, and to check on those processes rather
   than rerun the command. A stopped command also keeps the stderr it wrote
   before the stop.
4. **No terminal input, bounded output.** A command's stdin is `/dev/null`,
   so one that asks a question (`apt-get` without `-y`, `rm -i`) fails at once
   instead of waiting unseen for keystrokes until the timeout. Captured output
   is capped at 4 MB per stream; a command that writes more (`yes`, an
   unbounded `journalctl`) is stopped the same way as a timeout and reports
   exit `125`. The model receives at most 8,000 characters per stream: when
   output is longer, the first and last 4,000 are kept and the middle is
   replaced by a marker stating how much was cut, so the end of a log or a
   failed build is never lost.

Ahead of all three sits a **stop-reason guard** in the REPL loop. A reply
that the API cut short (`stop_reason` `max_tokens` /
`model_context_window_exceeded`, `finish_reason` `length`) or declined
(`refusal`, `content_filter`) arrives as HTTP 200 with well-formed-looking
content, and a `tool_use` input truncated mid-string parses as a valid,
shorter command — one the deny list and the approval prompt would both judge
on its face. `chat()` classifies the stop into `ChatTurn.stop`
(`refusal` / `truncated`) on every provider, and the loop discards a stopped
turn's tool calls before the deny check or prompt ever sees them, printing
what happened and why (see `docs/advanced-usage.md`, "Declined and truncated
replies"). A refused turn is rolled back like Ctrl-C; a truncated tool turn
is dropped like an API error, so no dangling `tool_use` is left awaiting a
`tool_result`. Guarded by `test_consult_render.py` (fake clients through the
real `chat()`, a scripted `run_repl()` with `execute()` stubbed), with the
mutation check that removing the guard sends the cut command to the prompt.

A dimmed startup notice restates the premise of layer 1: model-proposed
commands can be confidently wrong (hallucinated flags, paths, unit names;
stale syntax), and the approval prompt is where you catch that. Suppress it
with `SYS_DISCLAIMER=off`.

Two system-prompt rules cover what the model proposes rather than how it
runs. Neither is enforced in code; the approval prompt is where a violation is
caught.

- **Sudo.** The rule keys on the `sudo` fact described in
  [Sudo availability](#sudo-availability).
- **Host data stays on the host.** The model must not send anything read from
  the machine, such as MAC or IP addresses, serial numbers, hostnames, file
  contents, logs or keys, to an external service unless you asked for that
  transfer. A MAC vendor lookup is the standard case. It resolves offline
  on systemd hosts with `systemd-hwdb query OUI:XXXXXX`, and from nmap's or
  `ieee-data`'s OUI files where installed. When no local source exists, the
  model says so and leaves the choice to you. Requests that carry nothing
  from the host, such as package updates, are unaffected.

The deny list is intentionally short and pattern-matched. It is **not** a
substitute for paying attention to the approval prompt. Sandbox the agent
(VM, container, `firejail`) if you want to test it on untrusted prompts.

## Stopped workflows

Stopping a workflow (`q`, Ctrl-C, or a declined reply) removes the whole turn
from the conversation, which keeps the message history valid for every
provider. Commands that had already run still took effect, so sys_agent keeps a
record of them and puts it ahead of your next question:

```text
[Note from sys_agent, not typed by the user. Earlier work was stopped and removed from this conversation, but these commands had already run on the host, oldest first. ...
- exit 0: "sudo systemctl stop nginx"
- interrupted, may be partly done: "sudo apt-get upgrade -y"
End of note. The user's message follows.]
```

- Each entry has the outcome and the command as it ran, including your edits,
  plus any process still running after a stop. Output is not included. Commands
  you skipped or stopped at the prompt are not listed, because they never ran.
- The model is told not to repeat, undo or resume that work unless asked.
- The record is sent once. If the next turn is stopped too, it carries over and
  grows. The latest 40 commands are listed, each cut at 300 characters.
- A line on screen says when a record is waiting. `/reset`, `/provider` and
  `/facts refresh` start a new conversation and discard it.
- `/consult` includes the record when the question it re-poses carried one.

## Audit log

A forensic record of what the agent did — **observability, not a control**. It
does not prevent anything (the approval prompt and deny list do that); it
records what was proposed and what happened, which is what you want after the
fact on a 24/7 host.

On by default. Each `run_command` the model proposes appends one JSON line to
`~/.config/sys_agent/audit.log` capturing its disposition:

| Field | When present | Meaning |
|---|---|---|
| `ts` | always | UTC timestamp, ISO-8601 (`Z`) |
| `host` / `provider` / `model` | always | active host node and backend at execution time |
| `action` | always | `run` / `edit` / `skip` / `deny` / `abort` |
| `command` | always | the command the model proposed |
| `explanation` | when given | the model's stated reason |
| `edited_command` | `action=edit`, or `action=deny` for a blocked edit | the command as you rewrote it before running |
| `returncode` | run/edit | process exit code (`124` = timeout, `125` = output limit) |
| `truncated` | run/edit | whether output to the model was clipped to `OUTPUT_MAX_CHARS` (head and tail kept) |
| `reason` | `action=deny` | which hard-deny rule matched (on the proposed command, or on your edit) |
| `timeout_seconds` | run/edit | the time limit, only when it differs from the default |
| `note` | as needed | e.g. `interrupted (workflow stopped)`, or the processes still running after a stop |
| `stdout` / `stderr` | only with `SYS_AUDIT_BODY=on` | command output, capped at `OUTPUT_MAX_CHARS` |

`abort` records a workflow stopped at the approval prompt (`q` / Ctrl-C)
before that command ran. A command interrupted *mid-execution* by Ctrl-C is
logged as `run`/`edit` with `note: interrupted (workflow stopped)` — it did
start, so its disposition is not `abort`.

Output **bodies are not logged by default** — stdout/stderr can carry secrets.
Enable with `SYS_AUDIT_BODY=on` only if you accept that.

Disable the log, send it elsewhere, or opt into output bodies:

```sh
SYS_AUDIT_LOG=off sys_agent
SYS_AUDIT_LOG=/var/log/sys_agent.jsonl sys_agent
SYS_AUDIT_BODY=on sys_agent
```

At runtime: `/audit` shows status; `/audit on|off` toggles. Disposition follows
provider/model/host live, so a mid-session `/provider`, `/model`, or `/facts`
switch is reflected in subsequent records. The log is not rotated (one short
line per command); truncate with `> ~/.config/sys_agent/audit.log`.

## Architecture

```
                  ┌────────────────────────────────────┐
                  │           User REPL                │
                  │  (sys_agent.py: run_repl)          │
                  └──────────────┬─────────────────────┘
                                 │
                 host_facts +    │     command output
                 conversation    │     (stdout, stderr, exit)
                                 ▼
                  ┌─────────────────────────────────────────────┐
                  │            Provider abstraction             │
                  │ OpenAIProvider (Responses) |                │
                  │ AnthropicProvider |                         │
                  │ CodexProvider (ChatGPT via Codex CLI)       │
                  │ DeepSeekProvider (Chat Completions)         │
                  └──────────────┬──────────────────────────────┘
                                 │  HTTPS + tool calling
                                 ▼
                  ┌────────────────────────────────────┐
                  │       Remote LLM API               │
                  └────────────────────────────────────┘
                                 ▲
                                 │  run_command(cmd, reason)
                                 │  ──┐
                                 │    │ approval gate
                                 │    │ deny-list check
                                 │    │ subprocess.Popen(...)
                                 │    │
                                 ▼    ▼
                  ┌────────────────────────────────────┐
                  │         Local host                 │
                  └────────────────────────────────────┘
```

The provider abstraction normalizes tool-call/tool-result message structure
across the APIs. DeepSeek sends one `role: tool` message per call. OpenAI,
on the Responses API, sends one `function_call_output` item per call.
Anthropic batches all `tool_result` blocks into a single user message.
`DeepSeekProvider` builds on `ChatCompletionsProvider`, which holds the Chat
Completions message format, and adds DeepSeek's client (base URL + key) and
thinking path (`reasoning_effort` plus `reasoning_content` preservation).
`CodexProvider` uses the same transcript format as DeepSeek, sends it on
stdin to `codex exec`, and converts structured command proposals into
`ToolCall` objects after a completed turn. The CLI handles ChatGPT sign-in.
Reconnect notices are ignored if the turn then completes. A failed or
incomplete turn is an error, and none of its commands are proposed.
`test_codex.py` runs the installed CLI against a fake local API to check which
tools the model is offered and that a write is refused.
`OpenAIProvider` uses the Responses API for every OpenAI model, so one
provider name always means one message format. That is what lets `/model`
keep the conversation. The system prompt is sent as a developer message at the
start of each request's input. Requests use `store=false`, so OpenAI keeps no
conversation state and the whole history is re-sent each call, as on the other
providers. One assistant turn is stored as all of that response's output items (reasoning, message,
function calls). The reasoning items come back encrypted and are sent back
unchanged; leaving them out is not an error, but the model reasons again from
scratch. The REPL is provider-agnostic.

### Prompt caching (Anthropic)

Every Anthropic request is sent with two cache markers. One sits on the system
prompt (instructions plus host facts), which is identical on every call. The
other is a top-level `cache_control` field, which asks the API to cache the
conversation as it grows. Each step of a tool loop re-sends the whole history,
so without the second marker every earlier command's output was billed again
at the full input rate on each step. With it, the earlier history is billed at
the cache-read rate (a tenth of the input rate or less, depending on the
model) and only the newly added part is written to the cache, at a premium
over the input rate that the later reads more than repay.

In a session probed on 2026-11-16, each call after the first sent 2 to 4
uncached input tokens; the rest of an 8,000 to 10,000 token prompt was read
from the cache. Cache entries last five minutes and are refreshed by each
call, so a pause longer than that writes the conversation again once.
Changing `/thinking` or `/effort` mid-conversation also re-writes it once.
`/consult` does not cache the conversation on the providers it consults,
because that transcript is sent only once.

With `/tokens on`, the per-turn line shows `in` (uncached), `cache(r=… w=…)`
(read and written), and a session input total that counts all three. DeepSeek is
the exception: its cache hits are not split out, so its `in` is the whole prompt
and no `cache` part is shown. OpenAI, Codex
and DeepSeek cache on their own; sys_agent sends them no cache settings. For
OpenAI the position of the system prompt still matters: GPT-6.2 never caches the
`instructions` field, so sys_agent sends the prompt as a developer message
instead. OpenAI's API input total includes cache reads and writes. sys_agent
subtracts both from the per-call `in` figure and shows them as `r` and `w`,
including zeros. Missing cache counts default to zero. The context and session
totals include each token once. In `/info`, `last_call_input_tokens` is the
remaining input after subtracting the two reported cache counts.

### Packaging

Everything lives in one file. `sys_agent.py` declares its dependencies in a
PEP 723 inline metadata block, so `uv` builds and caches the environment on
first run with nothing installed system-wide; `requirements.txt` mirrors the
same set for the pip path. Dependencies are the provider SDKs plus
`gnureadline` on macOS and Linux — no agent framework.

### Runtime state

The REPL tracks active provider, active model, host facts, verbosity, token
counters, and conversation messages as mutable runtime state. `/provider`,
`/model`, and `/facts` update that state without restarting the process.
