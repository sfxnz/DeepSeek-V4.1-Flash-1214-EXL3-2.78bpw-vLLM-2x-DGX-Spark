"""Offline tests for owned launch listeners, verification and cleanup."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


drain = load_module("startup_drain", "docker/patch/launch_drain.py")
harness = load_module("startup_harness", "tests/run_sh_harness.py")
with patch.object(sys, "path", sys.path.copy()):
    warmup = load_module("startup_warmup", "tools/warmup.py")


def preflight(**env):
    with tempfile.TemporaryDirectory() as home:
        return subprocess.run(
            [str(ROOT / "run.sh")], cwd=home, capture_output=True, text=True, timeout=30,
            env={"HOME": home, "PATH": os.environ["PATH"], "VALIDATE_ONLY": "1", **env},
        )


class ListenerTests(unittest.TestCase):
    def test_reject_conflicts_in_validate_only(self):
        for extra in ("--port 9000", "--por=8000", "--host=0.0.0.0", "--uds test.sock",
                      "--headless", "--grpc", "--disable_log_stats", "--disable-log-s",
                      "--no-enable-server-load-tracking"):
            with self.subTest(extra=extra):
                result = preflight(EXTRA_ARGS=extra)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("EXTRA_ARGS", result.stderr)

    def test_preserve_effective_values_and_unrelated_options(self):
        for extra in ("--port 09001 --host 127.0.0.1",
                      "--port=9002 --port 9001 --no-enable-server-load-tracking --enable-server-load-tracking",
                      "--disable-uvicorn-access-log --max-logprobs 21",
                      "--config image-only.yaml"):
            with self.subTest(extra=extra):
                result = preflight(VLLM_PORT="9001", EXTRA_ARGS=extra)
                self.assertEqual(result.returncode, 0, result.stderr)
        direct = preflight(PORT="9000", VLLM_PORT="0", API_GATEWAY="0", EXTRA_ARGS="--port 9000")
        self.assertEqual(direct.returncode, 0, direct.stderr)

    def test_no_random_or_colliding_listener_ports(self):
        for env in (dict(PORT="0"), dict(VLLM_PORT="65536"), dict(PORT="08001"),
                    dict(PORT="18446744073709551617")):
            with self.subTest(env=env):
                self.assertNotEqual(preflight(**env).returncode, 0)

    def test_reject_before_any_rank(self):
        result = harness.dry_run(EXTRA_ARGS="--disable-log-stats")
        self.assertNotEqual(result["returncode"], 0)
        self.assertFalse(any(result[role] for role in ("head", "worker", "gateway")))

    @staticmethod
    def namespace(**changes):
        values = dict(host="127.0.0.1", port=8001, middleware=["other", "launch_drain.DrainGate"],
                      uds=None, ssl_keyfile=None, ssl_certfile=None, headless=False, grpc=False,
                      api_server_count=None, data_parallel_multi_port_external_lb=False,
                      disable_log_stats=False, enable_server_load_tracking=True)
        return SimpleNamespace(**{**values, **changes})

    def test_final_namespace_rejects_config_or_alias_conflicts(self):
        for change in (dict(host="0.0.0.0"), dict(port=9000), dict(uds="test.sock"),
                       dict(ssl_certfile="cert"), dict(ssl_keyfile="key"), dict(headless=True),
                       dict(grpc=True), dict(api_server_count=0), dict(data_parallel_multi_port_external_lb=True),
                       dict(middleware=[]), dict(disable_log_stats=True), dict(enable_server_load_tracking=False)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                drain._check_serve_args(self.namespace(**change), "127.0.0.1", 8001)

    def test_namespace_hook_after_parse_before_dispatch(self):
        events = []

        class Serve:
            def validate(self, args):
                events.append("validated")
                return True

        argv = ["vllm", "serve", "local", "--host", "127.0.0.1", "--port", "8001",
                "--config", "image-only.yaml", "--port", "9000"]
        modules = {"vllm.entrypoints.cli.serve": SimpleNamespace(ServeSubcommand=Serve)}
        output = io.StringIO()
        with (patch.dict(sys.modules, modules), patch.object(sys, "argv", argv),
              contextlib.redirect_stdout(output)):
            drain.install_serve_guard()
            drain.install_serve_guard()
            with self.assertRaises(ValueError):
                Serve().validate(self.namespace(port=9000))
            with self.assertRaises(ValueError):
                Serve().validate(self.namespace(disable_log_stats=True))
            self.assertEqual(output.getvalue(), "")
            self.assertTrue(Serve().validate(self.namespace()))
        self.assertEqual(events, ["validated"] * 3)
        self.assertEqual(output.getvalue().count("drain guard verified"), 1)
        self.assertNotIn("image-only.yaml", output.getvalue())


@unittest.skipUnless(os.environ.get("DSV41_TEST_E23_PARSER") == "1", "requires the e23 parser")
class PinnedParserTests(unittest.TestCase):
    def test_config_against_effective_serve_namespace(self):
        # Run explicitly in the reference image. Only parse and validate.
        from vllm.entrypoints.cli.serve import ServeSubcommand
        from vllm.utils.argparse_utils import FlexibleArgumentParser

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "launch.yaml"
            argv = ["vllm", "serve", "local", "--host", "127.0.0.1", "--port", "8001",
                    "--enable-server-load-tracking", "--middleware", "launch_drain.DrainGate",
                    "--config", str(cfg)]
            with patch.object(sys, "argv", argv), patch.object(ServeSubcommand, "validate", ServeSubcommand.validate):
                drain.install_serve_guard()
                cmd = ServeSubcommand()
                parser = FlexibleArgumentParser()
                cmd.subparser_init(parser.add_subparsers(dest="subparser"))
                # The pinned parser prepends YAML options. The launcher wins.
                cfg.write_text("port: 9000\ndisable_uvicorn_access_log: true\n")
                args = parser.parse_args(argv[1:])
                self.assertEqual(args.port, 8001)
                cmd.validate(args)
                cfg.write_text("disable_log_stats: true\n")
                with self.assertRaisesRegex(ValueError, "scheduler metrics"):
                    cmd.validate(parser.parse_args(argv[1:]))
                cfg.write_text("uds: test.sock\n")
                with self.assertRaisesRegex(ValueError, "HTTP listener"):
                    cmd.validate(parser.parse_args(argv[1:]))


class WarmupWindowTests(unittest.TestCase):
    endpoint = "http://127.0.0.1:8000/v1/chat/completions"

    @staticmethod
    def body():
        return dict(model="local", max_tokens=8, temperature=0.0, chat_template_kwargs={"thinking": False},
                    messages=[dict(role="user", content=warmup._prefill("abc", "x" * 4096))])

    def test_normal_window_does_no_extra_http_work(self):
        body = self.body()
        with patch.object(warmup, "post") as post:
            warmup._fit_prefill(self.endpoint, body, 500000)
        post.assert_not_called()
        self.assertEqual(body, self.body())

    def test_extra_args_can_shrink_effective_window(self):
        for limit in (-1, 500000):
            body = self.body()
            with patch.object(warmup, "post", side_effect=[
                dict(count=n, tokens=[1] * n, max_model_len=2048) for n in (2200, 1100)
            ]):
                warmup._fit_prefill(self.endpoint, body, limit, resolve=True)
            self.assertEqual(body["messages"][0]["content"], warmup._prefill("abc", "x" * 2048))

    def test_only_document_shrinks_with_room_for_reply(self):
        body = self.body()
        attempts = []

        def count(url, data):
            self.assertTrue(url.endswith("/tokenize"))
            self.assertEqual(set(data), {"model", "messages", "chat_template_kwargs"})
            prompt = data["messages"][0]["content"]
            attempts.append(prompt)
            n = 2041 if len(attempts) == 1 else 2040
            return dict(count=n, tokens=[1] * n, max_model_len=2048)

        with patch.object(warmup, "post", side_effect=count):
            warmup._fit_prefill(self.endpoint, body, 4096)
        self.assertEqual(len(attempts), 2)
        self.assertEqual(body["messages"][0]["content"], warmup._prefill("abc", "x" * 2048))
        self.assertEqual(body["max_tokens"], 8)

    def test_configured_window_and_valid_receipt_required(self):
        for result in (dict(count=True, tokens=[1], max_model_len=500000),
                       dict(count=1, tokens=[], max_model_len=2048),
                       dict(count=1, tokens=[1], max_model_len=0),
                       dict(count=24, tokens=[1] * 24, max_model_len=500000)):
            with (self.subTest(result=result), patch.object(warmup, "post", return_value=result),
                  self.assertRaises(SystemExit)):
                warmup._fit_prefill(self.endpoint, self.body(), 31)


def dry_launch(fault, gateway="1"):
    """Use an offline warmup failure. Inject one subsequent fault, then permit a real fence in the stubs."""
    python = rf'''#!/bin/sh
case "$1" in
  */tools/warmup.py)
    printf '%s\n' "$@" >"$STUB_STATE/warmup"
    exit 1 ;;
esac
exec {shlex.quote(sys.executable)} "$@"
'''
    curl = harness.STUBS["curl"].replace('if url.endswith("/load"):', '''
from pathlib import Path
state = Path(os.environ["STUB_STATE"])
fault = os.environ["STUB_FAULT"]
if (state / "warmup").exists() and not (state / "injected").exists():
    if fault == "missing_gauge" and url.endswith("/metrics"):
        (state / "injected").touch()
        print("vllm:num_requests_running 0")
        sys.exit(0)
    if fault == "bad_load" and url.endswith("/load"):
        (state / "injected").touch()
        print("{}")
        sys.exit(0)
    if fault == "busy" and url.endswith("/metrics"):
        print('vllm:num_requests_running{engine="0"} 1.0')
        print('vllm:num_requests_waiting{engine="0"} 2.0')
        sys.exit(0)
    for name, env in (("head_unhealthy", "VLLM_PORT"), ("gateway_unhealthy", "PORT")):
        if fault == name and url.endswith(":" + os.environ[env] + "/health"):
            (state / "injected").touch()
            sys.exit(22)
if url.endswith("/load"):''')
    docker = harness.STUBS["docker"].replace('    if "--filter" in sys.argv:', '''
    if "--filter" in sys.argv and (state.parent / "warmup").exists() and "-a" not in sys.argv:
        fault = os.environ["STUB_FAULT"]
        if fault == "dead_worker" and ROLE == "worker":
            names = []
        if fault == "dead_gateway":
            names = [name for name in names if name != gateway]
    if "--filter" in sys.argv:''')
    with patch.dict(harness.STUBS, {"curl": curl, "docker": docker, "python3": python}):
        return harness.dry_run(WARMUP="1", AUDIT="warn", API_GATEWAY=gateway,
                               STUB_FAULT=fault, STOP_TIMEOUT="10")


class LaunchHealthTests(unittest.TestCase):
    def test_warning_requires_both_owned_ranks_and_listeners(self):
        for fault in ("dead_worker", "dead_gateway", "head_unhealthy", "gateway_unhealthy",
                      "missing_gauge", "bad_load"):
            with self.subTest(fault=fault):
                result = dry_launch(fault)
                self.assertNotEqual(result["returncode"], 0)
                self.assertIn("Draining this launch", result["stderr"])
                self.assertNotIn("Graceful cleanup incomplete", result["stderr"])
                calls = result["calls"]
                fences = [i for i, c in enumerate(calls) if c["tool"] == "curl" and "--header" in c["argv"]]
                stops = [(i, c["role"]) for i, c in enumerate(calls)
                         if c["tool"] == "docker" and c["argv"][:1] == ["stop"]
                         and "gateway" not in c["argv"][-1]]
                self.assertEqual(len(fences), 1)
                self.assertCountEqual([role for _, role in stops], ["head", "worker"])
                self.assertTrue(all(i > fences[0] for i, _ in stops))

    def test_warmup_error_with_live_server_stays_a_warning(self):
        for gateway in ("0", "1"):
            with self.subTest(gateway=gateway):
                result = dry_launch("busy", gateway=gateway)
                self.assertEqual(result["returncode"], 0, result["stderr"])
                self.assertIn("WARNING: warmup failed", result["stderr"])
                self.assertFalse(any("--header" in c["argv"] for c in result["calls"]))
                self.assertFalse(any(c["tool"] == "docker" and c["argv"][:1] == ["stop"]
                                     for c in result["calls"]))


if __name__ == "__main__":
    unittest.main()
