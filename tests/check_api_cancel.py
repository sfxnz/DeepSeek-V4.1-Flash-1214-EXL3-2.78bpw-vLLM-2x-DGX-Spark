# SPDX-License-Identifier: MIT
"""Loopback-only stream cancellation probe for an idle vLLM server.

--port selects the direct vLLM listener. --gateway-port additionally routes
the cancelled request through the gateway. Metrics always come from vLLM.
The probe disconnects after one streamed token and expects the scheduler
to become idle well before a 1024-token, ignore-EOS completion could finish.
"""
import argparse
from contextlib import contextmanager
from http.client import HTTPConnection
import json
import re
import socket
import time


@contextmanager
def request(port, path, payload=None):
    conn = HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        if payload is None:
            conn.request("GET", path)
        else:
            conn.request("POST", path, json.dumps(payload), {"Content-Type": "application/json"})
        response = conn.getresponse()
        try:
            if response.status != 200:
                raise RuntimeError(f"{path} HTTP {response.status}")
            yield conn, response
        finally:
            response.close()
    finally:
        conn.close()


def fetch(port, path, payload=None):
    with request(port, path, payload) as (_, response):
        return response.read()


def counts(port):
    metrics = fetch(port, "/metrics").decode()
    result = {}
    for state in ("running", "waiting"):
        matches = re.findall(rf"^vllm:num_requests_{state}(?:\{{[^}}]*\}})?\s+(\S+)",
                             metrics, re.MULTILINE)
        if not matches:
            raise RuntimeError(f"Missing {state} scheduler gauge")
        result[state] = sum(float(x) for x in matches)
    result["load"] = json.loads(fetch(port, "/load"))["server_load"]
    return result


def probe(port, gateway_port=None):
    model = json.loads(fetch(port, "/v1/models"))["data"][0]["id"]
    before = counts(port)
    if any(before.values()):
        raise RuntimeError(f"Probe requires idle server {before}")
    body = dict(model=model, stream=True, max_tokens=1024, ignore_eos=True, temperature=0)
    prompt = "Count aloud from 1 to 1000 in words. Start with one, two, three,"
    if gateway_port:
        body["messages"] = [{"role": "user", "content": prompt}]
        path = "/v1/chat/completions"
    else:
        body["prompt"] = prompt
        path = "/v1/completions"
    with request(gateway_port or port, path, body) as (conn, response):
        seen = False
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line[6:].strip() == b"[DONE]":
                break
            event = json.loads(line[6:])
            if event.get("error"):
                raise RuntimeError("Stream signaled error")
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                seen = bool(choice.get("text") or delta.get("reasoning_content")
                            or delta.get("reasoning") or delta.get("content"))
                if seen:
                    break
            if seen:
                break
        if not seen:
            raise RuntimeError("Stream ended before generated content")
        live = counts(port)
        if live["running"] != 1 or live["waiting"] != 0:
            raise RuntimeError(f"Expected one active request {live}")
        start = time.monotonic()
        if conn.sock is not None:
            conn.sock.shutdown(socket.SHUT_RDWR)
    while True:
        after = counts(port)
        elapsed = time.monotonic() - start
        if elapsed > 6:
            raise RuntimeError(f"Stream cancellation did not drain promptly {live} -> {after}")
        if after["running"] == after["waiting"] == 0 and after["load"] <= 0:
            break
        time.sleep(.05)
    fetch(port, "/health")
    check = json.loads(fetch(port, "/v1/completions",
                             dict(model=model, prompt="Two and two equals", temperature=0,
                                  max_tokens=3, ignore_eos=True)))
    if not check["choices"][0]["text"] or check["usage"]["completion_tokens"] != 3:
        raise RuntimeError("Follow-up generation failed")
    print(json.dumps(dict(gateway=bool(gateway_port), cancel_ms=round(1000 * elapsed, 2),
                          live=live, after=after, resumed_tokens=3)))
    if after["load"] < 0:
        raise RuntimeError("Native API load counter became negative")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--gateway-port", type=int)
    args = parser.parse_args()
    probe(args.port, args.gateway_port)
