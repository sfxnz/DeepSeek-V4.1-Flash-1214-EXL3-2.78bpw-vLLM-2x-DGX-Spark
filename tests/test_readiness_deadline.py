# SPDX-License-Identifier: MIT
"""Check the actual readiness loop against isolated clients and a silent pipe.

No Docker, network, listener, service, GPU, external lock or signal to a
model process. The only live peer is a Python child waiting for stdin EOF.
"""
from contextlib import contextmanager
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

SOURCE = (Path(__file__).resolve().parents[1] / "run.sh").read_text()


def function(name):
    match = re.search(rf"^{name}\(\) \{{\n.*?^}}$", SOURCE, re.MULTILINE | re.DOTALL)
    if match is None:
        raise ValueError("missing launcher function " + name)
    return match[0] + "\n"


FUNCTIONS = "".join(map(function, (
    "readiness_clock", "readiness_active", "readiness_interval", "wait_ready",
    "require_worker_running", "launch_probe", "launch_container", "worker_state",
    "cleanup_worker_on_failure",
)))

SETUP = r"""
set -euo pipefail
SCRIPT_DIR=$PWD
WORKER_HOST=dummy
CONTAINER_NAME=rank
GATEWAY_CONTAINER_NAME=api
SERVED_NAME=model
DSV41_LAUNCH_ID=fixture
SSH_MUX_SOCK=""
LOG_PROBE_TIMEOUT=10
log_probe_deadline=""
ready_deadline_cs=""
HEAD_STARTED=1
WORKER_STARTED=1
GATEWAY_STARTED=0
MAX_MODEL_LEN=1024
log() { echo "$*"; }
begin_log_probes() { echo diagnostics >>events; }
save_worker_logs() { echo save-worker >>events; }
save_local_logs() { echo save-local >>events; }
launch_logs() { echo failure-log; }
close_ssh_mux() { echo close >>events; }

curl() {
  local endpoint="${!#}" limit
  while (( $# )); do
    if [[ $1 == --max-time ]]; then limit=$2; break; fi
    shift
  done
  printf '%s %s\n' "${endpoint##*/}" "$limit" >>events
  if [[ "$SCENARIO" == cancel ]]; then exit 143; fi
  if [[ "$SCENARIO" == silent ]]; then
    # The peer remains alive and never supplies a complete response.
    read -r -u "$PEER_FD" -t "$limit" line || return 28
    return 1
  fi
  if [[ $endpoint == */health ]]; then return 0; fi
  if [[ "$SCENARIO" == late-http ]]; then sleep 1.10; fi
  echo '{"data":[{"id":"model"}]}'
  if [[ "$SCENARIO" == partial ]]; then return 28; fi
  return 0
}

trap cleanup_worker_on_failure EXIT
wait_ready 0 rank "$SECONDS_ALLOWED"
trap - EXIT
"""

# Isolate launch_probe's exact timeout/ps handling. Neither real tool can
# be found on this PATH. The slow client is unrelated to the silent peer.
MOCK_CLIENT = r"""#!/bin/bash
printf '%s\n' "${0##*/}" >>events
if [[ "${0##*/}" == ssh && "$SCENARIO" == late-worker ]]; then exec sleep 5; fi
printf 'owned-id rank\n'
"""
STOP = r"""#!/bin/bash
printf 'drain %s %s %s\n' "$1" "$DSV41_LAUNCH_ID" "$ORCHESTRATE" >>events
"""


@contextmanager
def silent_peer():
    code = "import sys; print('ready', flush=True); sys.stdin.buffer.read()"
    with subprocess.Popen([sys.executable, "-IBS", "-c", code], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as child:
        try:
            if child.stdout.readline() != b"ready\n":
                raise AssertionError("silent peer did not start")
            yield child
        finally:
            child.stdin.close()
            if child.wait(timeout=5) != 0:
                raise AssertionError("silent peer did not exit on EOF")


class ReadinessTests(unittest.TestCase):
    def exercise(self, scenario, *, budget=1, ready=False):
        with tempfile.TemporaryDirectory() as path, silent_peer() as peer:
            root = Path(path)
            for name in ("tail", "sleep", "timeout"):
                (root / name).symlink_to(shutil.which(name))
            (root / "python3").symlink_to(sys.executable)
            for name, source in (("docker", MOCK_CLIENT), ("ssh", MOCK_CLIENT), ("stop.sh", STOP)):
                (root / name).write_text(source)
                (root / name).chmod(0o700)
            fd = peer.stdout.fileno()
            env = dict(PATH=path, LC_ALL="C", PEER_FD=str(fd), SCENARIO=scenario,
                       LAUNCH_READY=str(int(ready)), SECONDS_ALLOWED=str(budget))
            start = time.monotonic()
            result = subprocess.run(["/bin/bash", "-c", FUNCTIONS + SETUP], env=env,
                                    pass_fds=(fd,), cwd=path, text=True, capture_output=True, timeout=8)
            elapsed = time.monotonic() - start
            self.assertIsNone(peer.poll(), "deadline must not terminate the peer")
            events = (root / "events").read_text().splitlines()
            for line in events:
                if line.startswith(("health ", "models ")):
                    seconds = float(line.split()[1])
                    self.assertGreater(seconds, 0)
                    self.assertLessEqual(seconds, min(5, budget))
            return result, events, elapsed

    def refusal(self, scenario, *, ready=False):
        result, events, elapsed = self.exercise(scenario, ready=ready)
        self.assertEqual(result.returncode, 143 if scenario == "cancel" else 1, result.stderr)
        self.assertNotIn("Ready ->", result.stdout)
        mode = "--failed-audit" if ready else "--failed-launch"
        self.assertEqual([line for line in events if line.startswith("drain ")],
                         [f"drain {mode} fixture auto"])
        self.assertEqual(events[-1], "close")
        return result, events, elapsed

    def test_live_silent_peer_expires_with_positive_bounded_curl(self):
        result, events, elapsed = self.refusal("silent")
        self.assertIn("Timed out waiting for API", result.stderr)
        self.assertTrue(events[0].startswith("health "))
        self.assertFalse(any(event.startswith("models ") for event in events))
        self.assertIn("save-worker", events)
        self.assertGreaterEqual(elapsed, 0.9)
        self.assertLess(elapsed, 4)  # shorter than four full polling intervals of one second

    def test_late_http_success_and_partial_transfer_cannot_admit(self):
        for scenario in ("late-http", "partial"):
            with self.subTest(scenario=scenario):
                result, events, _ = self.refusal(scenario, ready=True)
                self.assertIn("Timed out waiting for API", result.stderr)
                self.assertTrue(any(line.startswith("models ") for line in events))
                self.assertNotIn("ssh", events)

    def test_late_worker_check_is_cut_off_before_its_own_timeout(self):
        _, events, elapsed = self.refusal("late-worker")
        self.assertIn("docker", events)
        self.assertIn("ssh", events)
        self.assertLess(elapsed, 5)  # the client otherwise waits five seconds

    def test_caller_status_survives_cleanup(self):
        self.refusal("cancel")

    def test_timely_pair_succeeds_without_cleanup(self):
        result, events, _ = self.exercise("normal", budget=5)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Ready ->", result.stdout)
        self.assertEqual([line.split()[0] for line in events], ["health", "models", "docker", "ssh"])


if __name__ == "__main__":
    unittest.main()
