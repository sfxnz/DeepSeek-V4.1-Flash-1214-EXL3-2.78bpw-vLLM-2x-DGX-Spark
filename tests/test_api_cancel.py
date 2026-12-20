# SPDX-License-Identifier: MIT
"""Exercise the loopback probe without contacting a running server."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_api_cancel as check  # noqa: E402


def gauges(running, waiting=0):
    return (f'vllm:num_requests_running{{engine="0"}} {running}\n'
            f'vllm:num_requests_waiting{{engine="0"}} {waiting}.0\n'
            'vllm:num_requests_waiting_by_reason{engine="0"} 23\n').encode()


class CancelTests(unittest.TestCase):
    def run_fixture(self, gateway=False, live=1, after=0, load=0, stop=False):
        connections = []
        token = ({"delta": {"reasoning_content": "hello"}} if gateway else {"text": "hello"})
        chunk = b"data: " + json.dumps({"choices": [token]}).encode() + b"\n"
        bodies = iter([
            b'{"data":[{"id":"model"}]}',
            gauges(0), b'{"server_load":0}',
            (b"" if stop else chunk) + b"data: [DONE]\n",
            gauges(live), b'{"server_load":1}',
            gauges(after), json.dumps({"server_load": load}).encode(),
            b"",
            b'{"choices":[{"text":"resolved"}],"usage":{"completion_tokens":3}}',
        ])

        def connect(host, port, **kwargs):
            self.assertEqual(host, "127.0.0.1")
            conn = Mock()
            conn.port = port
            response = io.BytesIO(next(bodies))
            response.status = 200
            conn.getresponse.return_value = response
            connections.append(conn)
            return conn

        buf = io.StringIO()
        with patch.object(check, "HTTPConnection", side_effect=connect), redirect_stdout(buf), \
                patch.object(check.time, "monotonic", side_effect=[0, 8 if after else .1]):
            check.probe(8100, 8000 if gateway else None)
        self.assertEqual(connections[3].port, 8000 if gateway else 8100)
        connections[3].sock.shutdown.assert_called_once()
        self.assertTrue(all(conn.close.called for conn in connections))
        return json.loads(buf.getvalue())

    def test_direct(self):
        self.assertEqual(self.run_fixture()["resumed_tokens"], 3)

    def test_gateway(self):
        self.assertEqual(self.run_fixture(gateway=True)["cancel_ms"], 100)

    def test_empty(self):
        with self.assertRaisesRegex(RuntimeError, "before generated"):
            self.run_fixture(stop=True)

    def test_inactive(self):
        with self.assertRaisesRegex(RuntimeError, "one active"):
            self.run_fixture(live=0)

    def test_leak(self):
        with self.assertRaisesRegex(RuntimeError, "did not drain"):
            self.run_fixture(after=1)

    def test_negative_load(self):
        with self.assertRaisesRegex(RuntimeError, "negative"):
            self.run_fixture(load=-1)


if __name__ == "__main__":
    unittest.main()
