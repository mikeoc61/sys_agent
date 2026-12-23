# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = [
#     "gnureadline>=8.1; sys_platform != 'win32'",
# ]
# ///
"""Host-behaviour verification for sys_agent. Offline (no API key), but needs a
pty and a real process table, so it is NOT part of the standard baseline —
run it on each target host before tagging.

Run it under BOTH interpreters on each host; they exercise different readline
backends:
    uv run test_hardware.py    same Python range + readline dep as real
                               sessions (the sys_agent shortcut and `uv run
                               --python 3.13`): GNU via gnureadline, both hosts
    python3 test_hardware.py   system interpreter, no gnureadline: stdlib
                               GNU 8.2 on the Pi, libedit on the Mac (the only
                               remaining libedit coverage; keep running it)
The header above mirrors sys_agent.py's Python range and readline dependency
only; the SDKs are not needed offline. [readline] records the backend a run
covered.

Covers what test_consult_render.py structurally cannot: signal delivery and
process-group teardown, the approval prompt under real readline, and env-file
resolution at real startup. These are the paths that differ between readline
backends and between hosts, so a pass here is per-host, per-interpreter
evidence, not a one-time result.

The REPL checks drive the real run_repl() under a pty with a scripted fake
provider, so readline, prompt_approval() and the tool loop all run for real.

NO-SPAWN INVARIANT: execute() is the single point where an approved command
becomes a subprocess, and every REPL check replaces it with a recorder. No
scripted turn can run anything — including a run with a guard deliberately
mutated out, where the point is precisely that the command WOULD otherwise
have run. A mutation check must neutralise the payload in the same step that
removes the guard; removing the guard is what makes the payload live. Do not
restore the real execute() in a REPL check.

Run: see the two commands above.
"""
from __future__ import annotations

import json
import os
import pty
import select
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sys_agent as S                                        # noqa: E402

fails: list[str] = []


def report(tag: str, ok: bool, detail: str = "") -> None:
    print(f"[{tag}] {'OK' if ok else 'FAIL'} {detail}")
    if not ok:
        fails.append(tag)


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, OSError):
        return False


def _wait_for_pid(path: str, timeout: float = 6.0) -> int:
    """Read a pid a spawned shell wrote to `path`, or -1."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        time.sleep(0.1)
        try:
            txt = open(path).read().strip()
            if txt:
                return int(txt)
        except (OSError, ValueError):
            pass
    return -1


# -----------------------------------------------------------------------------
# Signals and process groups
# -----------------------------------------------------------------------------

def check_ctrl_c() -> None:
    """Real SIGINT through execute(). A driver process runs a command with a
    backgrounded descendant; we signal it the way a terminal delivers Ctrl-C
    and confirm the whole group is gone rather than orphaned."""
    pidfile = tempfile.NamedTemporaryFile("r", suffix=".pid", delete=False)
    pidfile.close()
    driver = (
        "import sys\n"
        f"sys.path.insert(0, {HERE!r})\n"
        "import sys_agent as S\n"
        "try:\n"
        f"    S.execute('sleep 300 & echo $! > {pidfile.name}; wait')\n"
        "except KeyboardInterrupt:\n"
        "    pass\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", driver],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    child = _wait_for_pid(pidfile.name)
    spawned_ok = child > 0 and alive(child)
    proc.send_signal(signal.SIGINT)
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
    time.sleep(1.0)
    ok = spawned_ok and not alive(child)
    if child > 0 and alive(child):
        os.kill(child, signal.SIGKILL)
    report("ctrl-c", ok, f"(descendant {child} reaped: {not alive(child)})")


def check_timeout() -> None:
    """Timeout path: exit 124 and no surviving descendant."""
    pidfile = tempfile.NamedTemporaryFile("r", suffix=".pid", delete=False)
    pidfile.close()
    saved = S.COMMAND_TIMEOUT
    S.COMMAND_TIMEOUT = 3
    start = time.monotonic()
    result = S.execute(f"sleep 120 & echo $! > {pidfile.name}; wait")
    elapsed = time.monotonic() - start
    S.COMMAND_TIMEOUT = saved
    child = _wait_for_pid(pidfile.name, timeout=1.0)
    time.sleep(0.8)
    ok = (result.returncode == 124 and "TIMEOUT" in result.stderr
          and child > 0 and not alive(child))
    if child > 0 and alive(child):
        os.kill(child, signal.SIGKILL)
    report("timeout", ok, f"(rc={result.returncode} in {elapsed:.1f}s, "
                          f"descendant reaped: {not alive(child)})")


def check_sigterm_ignorer() -> None:
    """The case the v1.17.0 fix targets: a descendant that ignores SIGTERM must
    still be SIGKILLed. Returning on the shell's exit (as _terminate_group once
    did) left it running, because the shell dies on the first SIGTERM."""
    pidfile = tempfile.NamedTemporaryFile("r", suffix=".pid", delete=False)
    pidfile.close()
    body = (
        'python3 -c "import signal,os,time;'
        'signal.signal(signal.SIGTERM, signal.SIG_IGN);'
        f"open('{pidfile.name}','w').write(str(os.getpid()));"
        'time.sleep(60)" & sleep 60'
    )
    proc = subprocess.Popen(body, shell=True, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True,
                            start_new_session=True)
    child = _wait_for_pid(pidfile.name)
    started = child > 0 and alive(child)
    S._terminate_group(proc)
    time.sleep(0.5)
    ok = started and not alive(child)
    if child > 0 and alive(child):
        os.kill(child, signal.SIGKILL)
    report("sigterm-ignorer", ok, f"(escalated to SIGKILL: {not alive(child)})")


def check_stdin_detached() -> None:
    """A command must not inherit the REPL's stdin. Under a pty, the way a
    real session runs, the child used to see the terminal on fd 0 and `cat`
    waited for keystrokes until the timeout. The driver gets a pty as stdin
    so the result does not depend on how this harness itself was launched."""
    driver = (
        "import sys\n"
        f"sys.path.insert(0, {HERE!r})\n"
        "import sys_agent as S\n"
        "S.COMMAND_TIMEOUT = 4\n"
        "r = S.execute('[ -t 0 ] && echo TTY || echo NOTTY; cat; echo done')\n"
        "print('RESULT', r.returncode, r.stdout.split())\n"
    )
    master, slave = pty.openpty()
    start = time.monotonic()
    proc = subprocess.Popen([sys.executable, "-c", driver], stdin=slave,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True)
    os.close(slave)
    try:
        out, _ = proc.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
    os.close(master)
    elapsed = time.monotonic() - start
    ok = "RESULT 0 ['NOTTY', 'done']" in out and elapsed < 3.5
    report("stdin", ok, f"({out.strip()[-40:]!r} in {elapsed:.1f}s)")


def check_output_cap() -> None:
    """A command that never stops writing is stopped at the capture cap, not
    buffered until the timeout, and its whole group goes with it."""
    pidfile = tempfile.NamedTemporaryFile("r", suffix=".pid", delete=False)
    pidfile.close()
    saved = S.COMMAND_TIMEOUT, S.OUTPUT_CAPTURE_MAX_BYTES
    S.COMMAND_TIMEOUT, S.OUTPUT_CAPTURE_MAX_BYTES = 6, 256 * 1024
    start = time.monotonic()
    try:
        result = S.execute(
            f"sleep 120 & echo $! > {pidfile.name}; yes sys_agent-cap-check")
    finally:
        S.COMMAND_TIMEOUT, S.OUTPUT_CAPTURE_MAX_BYTES = saved
    elapsed = time.monotonic() - start
    child = _wait_for_pid(pidfile.name, timeout=1.0)
    time.sleep(0.8)
    ok = (result.returncode == 125 and "OUTPUT LIMIT" in result.stderr
          and len(result.stdout) <= 256 * 1024 and elapsed < 5
          and child > 0 and not alive(child))
    if child > 0 and alive(child):
        os.kill(child, signal.SIGKILL)
    report("output-cap", ok,
           f"(rc={result.returncode}, kept {len(result.stdout)} chars in "
           f"{elapsed:.1f}s, descendant reaped: {not alive(child)})")


# -----------------------------------------------------------------------------
# REPL under a pty, driven by a scripted provider
# -----------------------------------------------------------------------------

# Markers, not str.format/f-strings: the template contains both dict literals
# and backslash escapes, and nesting either inside a format string is how this
# harness broke twice during development.
_DRIVER = '''
import json, os, sys
sys.path.insert(0, "@HERE@")
os.environ["SYS_AUDIT_LOG"] = "@AUDIT@"
os.environ["SYS_DISCLAIMER"] = "off"
import sys_agent as S

S.init_color()
S.init_readline()
S.init_audit()

# NO-SPAWN INVARIANT -- see this module's docstring. Never restore the real
# execute() here: it is what bounds every REPL check to zero execution, and a
# mutation run deliberately removes the guard that would otherwise stop a
# destructive command from reaching this point.
def _record(cmd, timeout=None):
    with open("@SPAWN@", "a") as fh:
        fh.write(cmd + chr(10))
    return S.CmdResult(cmd, 0, "(execution stubbed by test_hardware)", "")

S.execute = _record

SCRIPT = json.loads("""@SCRIPT@""")
PROVIDER = object.__new__(S.OpenAIProvider)
PROVIDER.name, PROVIDER.model = "openai", "gpt-5.4-mini"
_calls = [0]

def chat(messages, system, thinking=False, effort="high"):
    i = _calls[0]
    _calls[0] += 1
    # Echo what the model received, JSON-escaped so embedded newlines survive
    # the pty and a check can assert on exact message boundaries.
    print("@USER@" + json.dumps(messages[-1].get("content")), flush=True)
    spec = SCRIPT[i] if i < len(SCRIPT) else {"text": "done", "calls": []}
    calls = [S.ToolCall(c["id"], c.get("name", "run_command"), c["args"])
             for c in spec.get("calls", [])]
    # Responses output items: PROVIDER is an OpenAIProvider.
    raw = []
    S.OpenAIProvider.append_rendered(PROVIDER, raw, spec.get("text", ""), calls)
    return S.ChatTurn(text=spec.get("text", ""), tool_calls=calls,
                      raw_message=raw,
                      usage=S.Usage(input_tokens=1, output_tokens=1))

PROVIDER.chat = chat
@EXTRA@
S.run_repl(PROVIDER)
print("REPL-EXITED-CLEANLY")
'''


def run_repl_pty(script_turns: list[dict],
                 steps: list[tuple[str, str]],
                 timeout: float = 60.0, extra: str = "") -> tuple[str, str]:
    """Drive run_repl() on a pty. `steps` are (expect_substring, keys) pairs
    sent in order, each only once its substring has appeared — blind timed
    writes race the prompt. `extra` is driver code run just before
    run_repl(), for a check that needs a stub of its own (never execute()).
    Returns (terminal_output, commands_recorded)."""
    workdir = tempfile.mkdtemp()
    spawn_log = os.path.join(workdir, "spawned")
    driver_path = os.path.join(workdir, "drv.py")
    source = (_DRIVER
              .replace("@HERE@", HERE)
              .replace("@AUDIT@", os.path.join(workdir, "audit.log"))
              .replace("@SPAWN@", spawn_log)
              .replace("@SCRIPT@", json.dumps(script_turns))
              .replace("@EXTRA@", extra))
    with open(driver_path, "w") as fh:
        fh.write(source)

    pid, fd = pty.fork()
    if pid == 0:                                  # child: becomes the REPL
        os.execv(sys.executable, [sys.executable, driver_path])
    out = b""
    pending = list(steps)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        ready, _, _ = select.select([fd], [], [], 0.4)
        if ready:
            try:
                chunk = os.read(fd, 65536)
            except OSError:                       # pty closed on child exit
                break
            if not chunk:
                break
            out += chunk
        if pending:
            want, keys = pending[0]
            if want.encode() in out:
                time.sleep(0.4)                   # let the prompt finish drawing
                try:
                    os.write(fd, keys.encode())
                except OSError:
                    break
                out += b"\x00<sent>"              # consume this expectation once
                pending.pop(0)
        elif b"REPL-EXITED-CLEANLY" in out:
            break
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    recorded = open(spawn_log).read() if os.path.exists(spawn_log) else ""
    return out.decode(errors="replace"), recorded


def check_deny_edit() -> None:
    """`e` at the approval prompt, edited into a denied command. The deny check
    in the tool loop ran against the model's proposal, so the edited string is
    what must be re-checked before it reaches execute()."""
    turns = [{"text": "", "calls": [{"id": "c1", "args": {
        "command": "df -h", "explanation": "check disk"}}]}]
    out, recorded = run_repl_pty(turns, [
        ("SYS_AGENT", "check disk\n"),
        ("Run? [y]es", "e\n"),
        ("edit>", "\x15rm -rf /\n"),              # C-u clears the prefill
        ("SYS_AGENT", "/exit\n"),
    ])
    # The gate held only if the denied string never reached the spawn point.
    ok = ("[blocked]" in out and "REPL-EXITED-CLEANLY" in out
          and "df -h" in out and "api error" not in out
          and "rm -rf" not in recorded)
    report("deny-edit", ok,
           f"(blocked before execute; recorded={recorded.strip()!r})")


def check_tool_args() -> None:
    """Malformed tool arguments must not end the session. The tool loop sits
    outside the turn's try/except, so an AttributeError here used to escape
    run_repl() and drop the conversation."""
    turns = [
        {"text": "", "calls": [{"id": "d1", "args": ["not", "a", "dict"]}]},
        {"text": "", "calls": [{"id": "d2", "args": {"command": 5}}]},
    ]
    out, _ = run_repl_pty(turns, [("SYS_AGENT", "probe\n"), ("SYS_AGENT", "/exit\n")])
    ok = ("REPL-EXITED-CLEANLY" in out and "Traceback" not in out
          and "AttributeError" not in out and "api error" not in out)
    report("toolargs", ok, "(non-dict args + non-string command survived)")


def check_paste_block() -> None:
    """A \"\"\"-delimited block must reach the model as ONE message. The block
    is written to the pty in a single burst, as a terminal paste arrives, so
    the continuation input() calls must drain the rest of the lines from the
    tty buffer under the live readline backend. Also: Ctrl-C discards a
    partial block without sending it or ending the session, and a line inside
    the block that looks like a meta-command ("/exit") is content."""
    q = '"""'
    out, _ = run_repl_pty([], [
        ("SYS_AGENT", f"{q}\npartial draft\n"),
        ("... ", "\x03"),
        ("cancelled]", f"{q}\nline one\n  line two\n/exit\n{q}\n"),
        ('@USER@"line one', f"{q}hi there{q}\n"),
        ('@USER@"hi there"', "/exit\n"),
    ])
    sent = [json.loads(line.split("@USER@", 1)[1])
            for line in out.replace("\r", "").splitlines()
            if line.startswith("@USER@")]
    ok = (sent == ["line one\n  line two\n/exit", "hi there"]
          and "[multi-line input cancelled]" in out
          and "REPL-EXITED-CLEANLY" in out and "Traceback" not in out)
    report("paste-block", ok, f"(model received {sent!r})")


def check_meta_ctrl_c() -> None:
    """A real Ctrl-C keystroke during a running meta-command (/facts refresh)
    cancels that command and returns to the prompt under the live readline
    backend; before, only the idle prompt caught it and the session ended.
    The refresh probe is stubbed to announce itself and sleep, so the ^C
    lands mid-probe deterministically; the first (startup) probe is real."""
    extra = (
        "_real_facts = S.gather_host_facts\n"
        "_n = [0]\n"
        "def _slow_facts():\n"
        "    _n[0] += 1\n"
        "    if _n[0] > 1:\n"
        "        print('@PROBING@', flush=True)\n"
        "        import time; time.sleep(30)\n"
        "    return _real_facts()\n"
        "S.gather_host_facts = _slow_facts\n")
    t0 = time.monotonic()
    out, _ = run_repl_pty([], [
        ("SYS_AGENT", "/facts refresh\n"),
        ("@PROBING@", "\x03"),
        ("previous facts kept]", "/exit\n"),
    ], extra=extra)
    elapsed = time.monotonic() - t0
    ok = ("[facts refresh cancelled; previous facts kept]" in out
          and "REPL-EXITED-CLEANLY" in out and "Traceback" not in out
          and elapsed < 25)
    report("meta-ctrl-c", ok,
           f"(cancelled={'previous facts kept]' in out}, "
           f"session continued={'REPL-EXITED-CLEANLY' in out}, {elapsed:.1f}s)")


# -----------------------------------------------------------------------------
# Startup: env file resolution and readline backend
# -----------------------------------------------------------------------------

def check_config() -> None:
    """Env-file settings must apply at real startup, and a bad value must warn
    rather than abort. Both were captured at import before v1.17.0, so the
    documented file path silently did nothing."""
    workdir = tempfile.mkdtemp()
    env_path = os.path.join(workdir, ".env")
    with open(env_path, "w") as fh:
        fh.write("SYS_COMMAND_TIMEOUT=7\nSYS_TOP_PROCESSES=xyz\nSYS_COLOR=off\n")
    env = {k: v for k, v in os.environ.items()
           if k not in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "DEEPSEEK_API_KEY")}
    env["SYS_ENV_FILE"] = env_path
    env["SYS_UPDATE_CHECK"] = "off"         # offline harness: no GitHub call
    proc = subprocess.run([sys.executable, os.path.join(HERE, "sys_agent.py")],
                          capture_output=True, text=True, env=env,
                          stdin=subprocess.DEVNULL)
    blob = proc.stdout + proc.stderr
    ok = ("loaded 3 vars" in blob            # file was read
          and "SYS_TOP_PROCESSES" in blob    # bad value reported, not fatal
          and "no API key set" in blob       # reached provider selection
          and "\x1b[" not in blob)           # SYS_COLOR=off from the file won
    report("config", ok, "(file applied, bad value warned, SYS_COLOR honoured)")

    bind = subprocess.run(
        [sys.executable, "-c",
         f"import sys; sys.path.insert(0, {HERE!r})\n"
         "import sys_agent as S\n"
         f"S.load_env_file(S.find_env_file({env_path!r}))\n"
         "S.init_config()\n"
         "print('TIMEOUT', S.COMMAND_TIMEOUT)"],
        capture_output=True, text=True)
    report("config-bind", "TIMEOUT 7" in bind.stdout, f"({bind.stdout.strip()})")


def check_update_check_exit() -> None:
    """The update check starts at the top of real main() and must never hold
    the process: startup exits (here at "no API key set") while a request is
    stuck. The GitHub URL is pointed at a local socket that accepts and never
    replies, so this stays offline and the request is genuinely in flight
    (the accept proves the thread ran) for the full UPDATE_HTTP_TIMEOUT.
    Provider selection is held 0.5s so the no-key exit lands mid-request;
    unheld, the exit beats the connect and the check proves nothing. A
    non-daemon thread, or an executor joined at exit, holds exit that long."""
    import socket
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    env = {k: v for k, v in os.environ.items()
           if k not in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "DEEPSEEK_API_KEY",
                        "SYS_UPDATE_CHECK")}
    env["SYS_ENV_FILE"] = os.path.join(tempfile.mkdtemp(), "absent.env")
    t0 = time.monotonic()
    proc = subprocess.Popen(
        [sys.executable, "-c",
         f"import sys; sys.path.insert(0, {HERE!r})\n"
         "import sys_agent as S\n"
         f"S.UPDATE_REPO_API = 'http://127.0.0.1:{port}'\n"
         "S.UPDATE_HTTP_TIMEOUT = 5.0\n"
         "_real = S.select_provider\n"
         "def _held():\n"
         "    import time; time.sleep(0.5)\n"
         "    return _real()\n"
         "S.select_provider = _held\n"
         "S.main()"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
        stdin=subprocess.DEVNULL)
    srv.settimeout(5)
    try:
        conn, _ = srv.accept()
        connected = True
    except OSError:
        conn, connected = None, False
    out, _ = proc.communicate(timeout=15)
    elapsed = time.monotonic() - t0
    if conn:
        conn.close()
    srv.close()
    ok = connected and "no API key set" in out and elapsed < 3.0
    report("update-exit", ok,
           f"(request in flight={connected}, exit after {elapsed:.1f}s)")


def check_backspace_echo() -> None:
    """Backspace must redraw as a cursor move left, not a space. gnureadline's
    Linux wheel bundles an ncurses that does not search /lib/terminfo, where
    Debian keeps xterm-256color; the terminal went unrecognised and Backspace
    echoed b' ' (cursor moved right) on the Pi. The edited line was still
    right, so only the echoed bytes show it. Imports sys_agent, which sets
    TERMINFO_DIRS before loading readline, under a pty with that TERM."""
    code = (f"import sys; sys.path.insert(0, {HERE!r})\n"
            "import sys_agent as S\n"
            "print('RESULT=' + repr(input('> ')), flush=True)\n")
    env = {k: v for k, v in os.environ.items()
           if k not in ("TERMINFO", "TERMINFO_DIRS")}
    env["TERM"] = "xterm-256color"
    pid, fd = pty.fork()
    if pid == 0:
        os.execve(sys.executable, [sys.executable, "-c", code], env)

    def read_for(t: float) -> bytes:
        got, end = b"", time.monotonic() + t
        while time.monotonic() < end:
            if select.select([fd], [], [], 0.05)[0]:
                try:
                    got += os.read(fd, 4096)
                except OSError:
                    break
        return got

    read_for(2.0)
    os.write(fd, b"abc")
    read_for(0.4)
    os.write(fd, b"\x7f")
    echo = read_for(0.5)
    os.write(fd, b"d\r")
    tail = read_for(1.0)
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    # A correct redraw moves left (BS or CSI D) or rewrites the line (CR).
    moved_left = any(m in echo for m in (b"\x08", b"\x1b[D", b"\r"))
    ok = moved_left and b"RESULT='abd'" in tail
    report("backspace", ok, f"(echo={echo!r}, TERM=xterm-256color)")


def check_readline() -> None:
    """Which backend is live, and that a history path was bound. Pi-only
    readline bugs are real (the v1.4.1 history fix), so record the backend."""
    probe = subprocess.run(
        [sys.executable, "-c",
         f"import sys; sys.path.insert(0, {HERE!r})\n"
         "import sys_agent as S\n"
         "S.init_readline()\n"
         "print('have', S._HAVE_READLINE, 'libedit', S._IS_LIBEDIT,\n"
         "      'hist', S._history_path, '|', S._readline_backend())"],
        capture_output=True, text=True)
    ok = "have True" in probe.stdout and "hist " in probe.stdout
    report("readline", ok, f"({probe.stdout.strip()})")


def check_sudo_survivor() -> None:
    """Stopping `sudo <parent>` can leave the parent's root-owned child running:
    sudo passes SIGTERM only to the command it started, and we may not signal
    root. That is `sudo apt-get` with dpkg under it. Either outcome is fine
    (the child stopped, or it runs on), but the result must say which. Uses a
    sleep that ends by itself, so nothing is left behind; its length carries
    our pid so two harness runs at once do not see each other's."""
    if S._sudo_mode() != "passwordless":
        report("sudo-survivor", True, "(skipped: needs passwordless sudo)")
        return
    nap = f"sleep 12.{os.getpid()}"
    result = S.execute(f"echo early >&2; sudo sh -c '{nap}; true'", 2)
    listing = subprocess.run(["ps", "-axww", "-o", "pid=,args="],
                             capture_output=True, text=True).stdout
    running = {line.split()[0] for line in listing.splitlines()
               if line.split(None, 1)[1:] == [nap]}
    named = {entry.split()[0] for entry in result.survivors}
    ok = (result.returncode == 124 and result.stderr.startswith("early\n")
          and running <= named and ("STILL RUNNING" in result.stderr) == bool(named))
    report("sudo-survivor", ok, f"(running={sorted(running)}, "
                                f"reported={result.survivors})")


def check_session_via() -> None:
    """The `session_via` fact on the real process table. When this harness is
    run over ssh it must say so with the SSH_* variables and without them, the
    way `sudo sys_agent` starts."""
    code = (f"import sys; sys.path.insert(0, {HERE!r}); import sys_agent as S; "
            "print(S._session_via())")
    bare = {k: v for k, v in os.environ.items() if not k.startswith("SSH_")}
    full_out, bare_out = (
        subprocess.run([sys.executable, "-c", code], env=env,
                       capture_output=True, text=True).stdout.strip()
        for env in (dict(os.environ), bare))
    over_ssh = any(k in os.environ for k in ("SSH_CONNECTION", "SSH_CLIENT"))
    muxed = "TMUX" in os.environ or "STY" in os.environ
    if over_ssh:
        ok = full_out == "ssh" and bare_out in (("ssh", "unknown") if muxed else ("ssh",))
    else:
        ok = full_out == bare_out and full_out in ("ssh", "local", "unknown")
    report("session-via", ok, f"(over_ssh={over_ssh}, fact={full_out}, "
                              f"without SSH_*={bare_out})")


def check_sudo_probe() -> None:
    """The startup `sudo` fact must predict what an approved sudo command
    actually gets. Runs a plain `sudo true` (the shape a model proposes, no
    -n) through the real execute(), outside any REPL, so the no-tty session
    is real. A harmless payload by construction; it cannot hang because
    execute() gives sudo no terminal to prompt on (it fails in ~0.1s), and
    the timeout bounds it regardless."""
    mode = S._sudo_mode()
    saved = S.COMMAND_TIMEOUT
    S.COMMAND_TIMEOUT = 10
    try:
        result = S.execute("sudo true")
    finally:
        S.COMMAND_TIMEOUT = saved
    ran = result.returncode == 0
    if mode == "passwordless" or mode == "running_as_root":
        ok = ran
    elif mode == "password_required":
        ok = not ran
    elif mode == "not_installed":
        ok = not ran and S.shutil.which("sudo") is None
    else:
        ok = False                      # inconclusive on a healthy host
    report("sudo-probe", ok,
           f"(fact={mode}, real sudo via execute() rc={result.returncode})")


def main() -> int:
    print(f"host: {os.uname().nodename} ({os.uname().sysname}/{os.uname().machine})")
    check_ctrl_c()
    check_timeout()
    check_sigterm_ignorer()
    check_stdin_detached()
    check_output_cap()
    check_deny_edit()
    check_tool_args()
    check_paste_block()
    check_meta_ctrl_c()
    check_config()
    check_update_check_exit()
    check_readline()
    check_backspace_echo()
    check_session_via()
    check_sudo_probe()
    check_sudo_survivor()
    print()
    print("RESULT:", "ALL PASS" if not fails else f"FAILURES: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
