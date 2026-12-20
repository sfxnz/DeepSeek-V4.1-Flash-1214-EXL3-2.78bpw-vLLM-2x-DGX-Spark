"""Live image identity and ordering checks for the 1214 Chat Completions endpoint.

Run while holding the lab lock on an already running multimodal server.
The first two calls use the same text and different pixels to detect a
stale cached embedding. The last call assigns multiple images to one TP rank.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import re
import sys
import time
import urllib.error

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smoke_chat import post  # noqa: E402
from smoke_vision import solid_png  # noqa: E402


COLORS = {"red": (255, 0, 0), "blue": (0, 0, 255), "green": (0, 255, 0)}
CASES = (("blue",), ("red",), ("blue", "red"), ("red", "blue"), ("green", "blue", "red"))


def body(model, colors):
    prompt = ("What color is this image? Reply with one word only." if len(colors) == 1 else
              "Identify the solid color of each image in the order shown. "
              "Reply only with the color names in order, separated by commas.")
    parts = [{"type": "text", "text": prompt}]
    for color in colors:
        png = solid_png(rgb=COLORS[color])
        url = "data:image/png;base64," + base64.b64encode(png).decode()
        parts.append({"type": "image_url", "image_url": {"url": url}})
    return {
        "model": model,
        "messages": [{"role": "user", "content": parts}],
        "max_tokens": 32,
        "temperature": 0,
        "chat_template_kwargs": {"thinking": False, "reasoning_effort": "low"},
    }


def check(response, expected):
    choice = response["choices"][0]
    message = choice["message"]
    content = message.get("content") or ""
    tokens = tuple(re.findall(r"\w+", content.casefold()))
    ok = tokens == expected and choice.get("finish_reason") == "stop" and not message.get("tool_calls")
    return {"expected": expected, "content": content, "finish": choice.get("finish_reason"), "pass": ok}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    args = parser.parse_args()
    passed = True
    for expected in CASES:
        request = body(args.model, expected)
        t0 = time.monotonic()
        try:
            result = check(post(args.url, request), expected)
        except urllib.error.HTTPError as exc:
            result = {"expected": expected, "http_status": exc.code, "pass": False}
        result["wall_s"] = round(time.monotonic() - t0, 3)
        print(json.dumps(result), flush=True)
        passed &= result["pass"]
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
