# SPDX-License-Identifier: MIT
"""Run the launcher's diagnostic functions with isolated, local-only clients."""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest


SOURCE = (Path(__file__).resolve().parents[1] / "run.sh").read_text()


def fragment(pattern):
    match = re.search(pattern, SOURCE, re.MULTILINE | re.DOTALL)
    if match is None:
        raise ValueError("missing diagnostic fragment")
    return match[0] + "\n"


VALIDATE = fragment(r"^LOG_PROBE_TIMEOUT=.*?^fi$")
FUNCTIONS = "".join(fragment(rf"^{name}\(\) \{{\n.*?^}}$") for name in (
    "begin_log_probes", "launch_probe", "launch_container", "launch_logs",
    "worker_state", "save_worker_logs", "fail_worker_exited", "save_local_logs",
    "cleanup_worker_on_failure", "audit_engagement", "close_ssh_mux",
))

SETUP = r"""
set -euo pipefail
umask 022
SCRIPT_DIR="$PWD"
RUN_STATE="$PWD/state"
SSH_MUX_SOCK=""
WORKER_HOST=mock-worker
WORKER_STARTED=1
HEAD_STARTED=1
GATEWAY_STARTED=1
LAUNCH_READY=0
WORKER_LOG=""
DSV41_LAUNCH_ID=mock-123
CONTAINER_NAME=rank
GATEWAY_CONTAINER_NAME=api
SERVED_NAME=model
FORWARD_ENVS=()
ENFORCE_EAGER=0
API_GATEWAY=1
NNODES=2
PATCH_DIR=patch
PREFIX_CACHE_RETENTION_INTERVAL=4096
DSV41_GATEWAY_TOKEN_WORKERS=1
log_probe_deadline=""
exec 8>"$PWD/sentinel"
exec 9>"$PWD/sentinel"
"""

# These programs are the only docker, ssh and stop commands on the test PATH.
# No real socket, container, lock, ASGI listener or device is needed.
CLIENT = r'''#!/usr/bin/env python3
import json
import os
from pathlib import Path
import shlex
import signal
import stat
import sys
import time


def event(*items):
    with open("events", "a") as log:
        print(json.dumps(items), file=log)


def step(label):
    if os.getenv("FAIL") == label:
        sys.exit(21)
    if os.getenv("HANG") == label:
        # Bound the fixture itself in case the production guard regresses.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        time.sleep(5)
        sys.exit(22)


kind = Path(sys.argv[0]).name
args = sys.argv[1:]
if kind == "stop.sh":
    event("stop", args, os.environ["ORCHESTRATE"], os.environ["DSV41_LAUNCH_ID"])
    sys.exit(int(os.getenv("DRAIN_RESULT", "0")))
if kind == "engagement_audit.py":
    event("audit", args)
    sys.exit(int(os.getenv("AUDIT_RESULT", "0")))
for fd in (8, 9):
    try:
        os.fstat(fd)
    except OSError:
        continue
    event("inherited", fd)
for fd in (1, 2):
    if stat.S_ISFIFO(os.fstat(fd).st_mode):
        event("pipe", fd)
if os.read(0, 1):
    event("stdin")
if kind == "ssh":
    end = args.index("--")
    assert args[end + 1] == "mock-worker"
    if "-O" in args:
        assert args[args.index("-O") + 1] == "exit"
        event("ssh.close")
        step("ssh.close")
        sys.exit(0)
    assert "ControlMaster=no" in args and "ControlPersist=no" in args
    assert len(args) == end + 3
    cmd, *args = shlex.split(args[-1])
    assert cmd == "docker"
    ids = {"b"*64: "rank"}
else:
    assert kind == "docker"
    ids = {"a"*64: "rank", "c"*64: "api"}
label = kind + "." + args[0]
event(label, args[1:])
if args[0] == "ps":
    assert "--no-trunc" in args
    assert args[args.index("--filter") + 1] == "label=dsv41.recipe.launch=mock-123"
    print(os.getenv("LISTING", "\n".join(f"{key} {name}" for key, name in ids.items())), flush=True)
else:
    assert args[0] == "logs" and len(args) == 2 and args[1] in ids
    print("synthetic-marker-" + ids[args[1]], flush=True)
    print("synthetic-stderr", file=sys.stderr, flush=True)
step(label)
'''


class LogGuardTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.state = self.root / "state"
        self.state.mkdir()
        (self.root / "tools").mkdir()
        self.bin = self.root / "bin"
        self.bin.mkdir()
        (self.bin / "python3").symlink_to(sys.executable)
        for tool in ("timeout", "tail", "mkdir", "rm", "env"):
            (self.bin / tool).symlink_to(shutil.which(tool))
        for program in ("bin/docker", "bin/ssh", "stop.sh", "tools/engagement_audit.py"):
            path = self.root / program
            path.write_text(CLIENT)
            path.chmod(0o700)

    def invoke(self, script, **opts):
        events = self.root / "events"
        events.write_text("")
        env = dict(PATH=str(self.bin), TMPDIR=str(self.root), AUDIT="strict")
        env.update(opts)
        result = subprocess.run(
            [shutil.which("bash"), "-c", SETUP + VALIDATE + FUNCTIONS + script],
            cwd=self.root, env=env, capture_output=True, text=True, timeout=5,
        )
        self.events = [json.loads(record) for record in events.read_text().splitlines()]
        self.assertFalse(any(row[0] in ("inherited", "pipe", "stdin") for row in self.events))
        self.assertFalse(any(self.root.glob("tmp*")), "temporary probe output was not removed")
        return result

    def labels(self):
        return [event[0] for event in self.events]

    def test_override_validated_before_dry_run(self):
        self.assertLess(SOURCE.index(VALIDATE), SOURCE.index('if [[ "${VALIDATE_ONLY:-0}" == "1" ]]'))
        for value in ("", "0", "01", "+1", "-1", "1.5", " 1", "1s", "1\n2",
                      "1$(echo exposed >BAD)", "9" * 100):
            with self.subTest(value=value):
                result = self.invoke("exit 0", LOG_PROBE_TIMEOUT=value)
                self.assertEqual(result.returncode, 2)
                self.assertIn("LOG_PROBE_TIMEOUT", result.stderr)
                self.assertNotIn("exposed", result.stderr)
                self.assertFalse((self.root / "BAD").exists())
        result = self.invoke('printf "%s" "$LOG_PROBE_TIMEOUT"')
        self.assertEqual((result.returncode, result.stdout), (0, "10"))
        self.assertEqual(self.invoke("exit 0", LOG_PROBE_TIMEOUT="30").returncode, 0)

    def test_status_distinguishes_absent_unknown_and_running(self):
        result = self.invoke("worker_state")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.labels(), ["ssh.ps"])
        self.assertNotIn("-a", self.events[0][1])
        self.assertEqual(self.invoke("worker_state", LISTING="").returncode, 1)
        self.assertEqual(self.invoke("worker_state", FAIL="ssh.ps").returncode, 2)
        for listing in ("-a rank", "bad;id rank", "bad\n", "aa rank\nbb rank"):
            with self.subTest(listing=listing):
                result = self.invoke("launch_logs worker rank", LISTING=listing)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(self.labels(), ["ssh.ps"])
        result = self.invoke("DSV41_LAUNCH_ID='x; echo exposed >BAD'; worker_state")
        self.assertEqual(result.returncode, 2)
        self.assertFalse(self.events)
        self.assertFalse((self.root / "BAD").exists())

    def test_complete_audit_uses_exact_ids_and_private_files(self):
        result = self.invoke('audit_engagement\n[[ -z "$log_probe_deadline" ]]')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.labels(), [
            "docker.ps", "docker.logs", "ssh.ps", "ssh.logs", "docker.ps", "docker.logs", "audit",
        ])
        for i, key in enumerate("abc"):
            self.assertIn("-a", self.events[2 * i][1])
            self.assertEqual(self.events[2 * i + 1][1], [key * 64])
        logs = sorted(self.state.glob("audit-*.log"))
        self.assertEqual(len(logs), 3)
        for path in logs:
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertIn("synthetic-stderr", path.read_text())
        self.assertNotIn("synthetic", result.stdout + result.stderr)

    def test_partial_read_never_certifies_audit_or_publishes_log(self):
        for mode, status in (("strict", 1), ("warn", 0)):
            with self.subTest(mode=mode):
                result = self.invoke("audit_engagement", AUDIT=mode, FAIL="ssh.logs")
                self.assertEqual(result.returncode, status)
                self.assertIn("incomplete", result.stderr)
                self.assertNotIn("audit", self.labels())
                self.assertNotIn("synthetic", result.stdout + result.stderr)
                self.assertFalse(list(self.state.glob("audit-worker-*")))
                for path in self.state.iterdir():
                    path.unlink()

    def test_failed_warmup_bounds_stalled_ssh_before_graceful_stop(self):
        result = self.invoke("LAUNCH_READY=1\ntrap cleanup_worker_on_failure EXIT\nexit 37",
                             HANG="ssh.ps", LOG_PROBE_TIMEOUT="1", DRAIN_RESULT="1")
        self.assertEqual(result.returncode, 37, result.stderr)
        self.assertEqual(self.labels(), ["ssh.ps", "stop"])
        self.assertEqual(self.events[-1][1:], [["--failed-audit"], "auto", "mock-123"])
        self.assertIn("Graceful cleanup incomplete", result.stderr)
        self.assertFalse(list(self.state.iterdir()))

    def test_one_deadline_covers_strict_audit_and_exit_cleanup(self):
        result = self.invoke("LAUNCH_READY=1\ntrap cleanup_worker_on_failure EXIT\naudit_engagement",
                             HANG="docker.logs", LOG_PROBE_TIMEOUT="1")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(self.labels(), ["docker.ps", "docker.logs", "stop"])
        self.assertEqual(self.events[-1][1:], [["--failed-audit"], "auto", "mock-123"])
        self.assertNotIn("synthetic", result.stdout + result.stderr)
        self.assertFalse(list(self.state.iterdir()))

    def test_worker_exit_uses_one_deadline_and_no_partial_tail(self):
        result = self.invoke("trap cleanup_worker_on_failure EXIT\nfail_worker_exited",
                             HANG="ssh.logs", LOG_PROBE_TIMEOUT="1")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(self.labels(), ["ssh.ps", "ssh.logs", "stop"])
        self.assertEqual(self.events[-1][1:], [["--failed-launch"], "auto", "mock-123"])
        self.assertNotIn("synthetic", result.stdout + result.stderr)
        self.assertFalse(list(self.state.iterdir()))

    def test_local_only_failure_keeps_status_and_never_requests_remote_action(self):
        result = self.invoke("WORKER_STARTED=0\ntrap cleanup_worker_on_failure EXIT\nexit 41",
                             FAIL="docker.ps")
        self.assertEqual(result.returncode, 41, result.stderr)
        self.assertEqual(self.labels(), ["docker.ps", "docker.ps", "stop"])
        self.assertEqual(self.events[-1][1:], [["--failed-launch"], "0", "mock-123"])

    def test_preexisting_worker_log_is_never_overwritten_or_tailed(self):
        prior = self.root / "prior"
        prior.write_text("old unrelated content")
        (self.state / "worker-mock-123.log").symlink_to(prior)
        result = self.invoke("trap cleanup_worker_on_failure EXIT\nfail_worker_exited")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(prior.read_text(), "old unrelated content")
        self.assertNotIn("old unrelated content", result.stdout + result.stderr)
        self.assertEqual(self.labels().count("ssh.logs"), 1)
        self.assertEqual(self.labels()[-1], "stop")

    def test_expired_window_starts_no_probe_even_for_mux_close(self):
        result = self.invoke('log_probe_deadline=1\nSSH_MUX_SOCK=test\nlaunch_probe worker "" close')
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.events)
        result = self.invoke('SSH_MUX_SOCK=test\nlaunch_probe worker "" close')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.labels(), ["ssh.close"])


if __name__ == "__main__":
    unittest.main()
