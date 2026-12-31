"""CPU fixtures for the two historical 1214 rebuild wrappers. No Docker or model files."""

import importlib.util
from pathlib import Path
import shlex
import subprocess
import sys
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
LOCK = "/tmp/inference-hillclimb.lock"
ARGS = ["--node", "worker", "--layers", "1", "--work", "/work", "--alloc", "unused"]


def load_driver():
    spec = importlib.util.spec_from_file_location("_phase_c_fixture", ROOT / "tools" / "phase_c.py")
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {"build_pack_1214": mock.Mock()}), mock.patch.object(sys, "path", sys.path[:]):
        spec.loader.exec_module(module)
    module.subprocess = mock.Mock()
    return module


class HistoricalCalibration(unittest.TestCase):
    def setUp(self):
        home = mock.patch.object(Path, "home", return_value=Path("/example/home"))
        home.start()
        self.addCleanup(home.stop)
        self.phase = load_driver()
        self.d = self.phase.Driver.__new__(self.phase.Driver)
        self.d.node = "worker"
        self.d.in_step = False
        self.d.stop_requested = False

    def test_no_opt_in_no_driver_or_source_access(self):
        with mock.patch.object(self.phase, "os") as runtime, mock.patch.object(self.phase, "Driver") as driver:
            runtime.environ = {}
            with self.assertRaisesRegex(SystemExit, "CALIB_MOUNT_HOME"):
                self.phase.main(["run", *ARGS])
            driver.assert_not_called()
        self.assertFalse(self.phase.subprocess.mock_calls)

    def test_status_does_not_require_docker_or_mount_consent(self):
        with mock.patch.object(self.phase, "Driver") as driver, mock.patch.object(self.phase, "calibration_home") as home, \
                mock.patch("builtins.print"):
            driver.return_value.store.return_value.ls.return_value = []
            driver.return_value.write_status.return_value = {}
            self.assertEqual(self.phase.main(["status", *ARGS]), 0)
            home.assert_not_called()
        self.assertFalse(self.phase.subprocess.mock_calls)

    def test_standard_lock_and_operator_override(self):
        for options, lock in [([], LOCK), (["--gpu-lock", "/lab/shared.lock"], "/lab/shared.lock")]:
            with mock.patch.object(self.phase, "Driver") as driver, mock.patch.object(self.phase, "signal"), \
                    mock.patch.object(self.phase, "calibration_home"):
                self.phase.main(["run", *ARGS, *options])
                self.assertEqual(driver.call_args.args[0].gpu_lock, lock)

    def test_conflict_or_failed_inventory_never_changes_a_container(self):
        run = self.phase.subprocess.run
        for result, raises in [("other-dsv41-1214-phasec-worker-x\n", False),
                               ("dsv41-1214-phasec-head-enc01-01\n", True)]:
            run.reset_mock()
            run.return_value.stdout = result
            if raises:
                with self.assertRaisesRegex(SystemExit, "Phase C"):
                    self.d.refuse_leftovers()
            else:
                self.d.refuse_leftovers()
            run.assert_called_once()
            self.assertEqual(run.call_args.args[0][:2], ["docker", "ps"])
            self.assertTrue(run.call_args.kwargs["check"])
        run.side_effect = OSError("inventory unavailable")
        with self.assertRaises(OSError):
            self.d.refuse_leftovers()
        self.phase.subprocess.Popen.assert_not_called()

    def test_conflict_before_resume_pin_under_lock(self):
        self.d.a = mock.Mock(gpu_lock=LOCK)
        self.d.layers = [1]
        self.d.code = self.d.out = Path("/unused")
        self.d.log = mock.Mock()
        with mock.patch.object(self.phase, "calibration_home"), mock.patch.object(self.phase, "fcntl") as locks, \
                mock.patch("builtins.open", mock.mock_open()) as fake_open:
            def inspect(*args, **kwargs):
                locks.flock.assert_called_once_with(fake_open.return_value, locks.LOCK_EX)
                return mock.Mock(stdout="dsv41-1214-phasec-worker-enc01-01\n")
            self.phase.subprocess.run.side_effect = inspect
            with self.assertRaisesRegex(SystemExit, "Phase C"):
                self.d.run()
            fake_open.assert_called_once_with(LOCK, "a")
            self.phase.B.load_alloc.assert_not_called()

    def test_interrupt_waits_for_attached_client_before_exit(self):
        popen = self.phase.subprocess.Popen

        def finish(timeout=None):
            self.assertTrue(self.d.in_step)
            self.d.stop_child()
            self.d.stop_child()
            self.assertTrue(self.d.in_step)
            return 0

        popen.return_value.wait.side_effect = finish
        with mock.patch.object(self.phase.tempfile, "TemporaryDirectory") as private, self.assertRaises(SystemExit) as exit_code:
            private.return_value.__enter__.return_value = "/tmp/mockid"
            self.d.run_step(["docker", "run"], mock.Mock())
        self.assertEqual(exit_code.exception.code, 130)
        self.assertFalse(self.d.in_step)
        self.assertTrue(popen.call_args.kwargs["start_new_session"])
        self.phase.subprocess.run.assert_not_called()

    def test_interrupt_only_targets_full_id_and_keeps_waiting_on_failure(self):
        runner = self.phase.subprocess
        runner.TimeoutExpired = subprocess.TimeoutExpired
        runner.CalledProcessError = subprocess.CalledProcessError
        self.d.log = mock.Mock()
        cid = "ac" * 32
        states = [FileNotFoundError(), b"", b"1234567890ab", b"x" * 64, cid.encode("ascii")]
        waits = iter([1] * len(states) + [None])

        def wait(timeout=None):
            self.assertEqual(timeout, next(waits))
            self.assertTrue(self.d.in_step)
            if timeout is None:
                return 0
            self.d.stop_child()
            raise subprocess.TimeoutExpired("fixture", timeout)

        runner.Popen.return_value.wait.side_effect = wait
        runner.run.side_effect = OSError("stop failed")
        with mock.patch.object(self.phase.tempfile, "TemporaryDirectory") as private, \
                mock.patch.object(Path, "read_bytes", side_effect=states), self.assertRaises(SystemExit) as exit_code:
            private.return_value.__enter__.return_value = "/tmp/mockid"
            self.d.run_step(["docker", "run", "--name", "fixture"], mock.Mock())
        self.assertEqual(exit_code.exception.code, 130)
        self.assertFalse(self.d.in_step)
        private.assert_called_once_with(prefix="phasec-", dir="/tmp")
        launch = runner.Popen.call_args.args[0]
        self.assertEqual(launch[:4], ["docker", "run", "--cidfile", "/tmp/mockid/cid"])
        runner.run.assert_called_once_with(["docker", "stop", "-t", "-1", cid], capture_output=True, check=True)
        self.assertEqual(runner.Popen.return_value.wait.call_count, len(states) + 1)

    def check_flags(self, argv):
        self.assertIn("--init", argv)
        self.assertIn("--stop-signal=SIGTERM", argv)
        self.assertIn("--stop-timeout=-1", argv)
        self.assertEqual(argv[argv.index("--oom-score-adj") + 1], "500")

    def test_local_and_remote_modes(self):
        self.d.a = mock.Mock(image="fixture")
        self.d.log = mock.Mock()
        self.d.logs = Path("/unused")
        self.d.code = Path("/example/home/checkout")
        self.d.run_step = mock.Mock(return_value=0)
        for network in ("none", "host"):
            with mock.patch.object(self.phase, "calibration_home", return_value=Path("/example/home")), \
                    mock.patch("builtins.open", mock.mock_open()), mock.patch.object(self.phase, "os"):
                self.assertEqual(self.d.docker("fixture", "1g", ["fixture"], network=network), 0)
            argv = self.d.run_step.call_args.args[0]
            self.check_flags(argv)
            self.assertEqual(argv[argv.index("--network") + 1], network)

    def test_shell_invocation_static(self):
        source = (ROOT / "tools" / "calib" / "run_gpu.sh").read_text()
        self.assertIn('os.environ.get("CALIB_MOUNT_HOME") != "1"', source)
        self.assertIn(LOCK, source)
        argv = shlex.split(source[source.index("exec flock"):].replace("\\\n", " "))
        self.assertEqual(argv[:6], ["exec", "flock", "--", "$LOCK", "docker", "run"])
        self.check_flags(argv)
        self.assertEqual(argv[argv.index("--network") + 1], "none")


if __name__ == "__main__":
    unittest.main()
