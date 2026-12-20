"""Check structural tool tokens before deepseek-recipe 0.2.0 can expose them as text.

The gateway gets IDs, including DSpark deltas spanning several tags. Detect actual
DSML tokens only. A quotation encoded as ordinary BPE text must stay ordinary text.
"""
from __future__ import annotations

import json
import math
from collections import deque
from functools import lru_cache


class MalformedToolCall(ValueError):
    """The upstream token stream violated the requested tool protocol."""


def _finite_number(value):
    # json.loads accepts NaN, Infinity and overflowing exponents by default.
    if not math.isfinite(float(value)):
        raise ValueError("non-finite number")
    return value


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


_ATOM = "｜DSML｜"
_NAMES = ("invoke", "parameter", "calls", "tool_call", "tool_calls")
_TAGS = {}
for _name in _NAMES:
    for _space in (" ", ""):
        _start = _ATOM + _space + _name
        _end = ' name="' if _name in ("invoke", "parameter") else ">"
        _TAGS["<" + _start + _end] = (False, _name)
        _TAGS["</" + _start + ">"] = (True, _name)
_PREFIXES = {tag[:end] for tag in _TAGS for end in range(1, len(tag))}


@lru_cache(maxsize=1)
def tool_vocabulary(path: str) -> dict[int, str]:
    """Retain only the 1214 ByteLevel pieces needed for DSML, including merged punctuation."""
    with open(path, "rb") as f:
        data = json.load(f)
    words = (tag.split(_ATOM)[1].replace(" ", "Ġ") for tag in _TAGS)
    pieces = {name[i:j] for name in words
              for i in range(len(name)) for j in range(i + 1, len(name) + 1)}
    symbols = {t["id"]: t["content"] for t in data["added_tokens"] if t["content"] in (_ATOM, "</think>")}
    for piece, tid in data["model"]["vocab"].items():
        if piece.endswith(("<", "</")) or piece.startswith((">", '="')) or piece == "/" or piece in pieces:
            symbols[tid] = piece.replace("Ġ", " ")
    return symbols


class ToolGuard:
    """One request. Delay only deltas ending in a possible tag until it is disambiguated."""

    def __init__(self, symbols: dict[int, str], options, parallel: bool, tools, required: bool):
        self.symbols = symbols
        self.parallel, self.required = parallel, required
        self.declared = {tool.name for tool in tools or ()}
        self.called = False
        self.arguments = None
        stage = options.thinking_initial_stage
        self.reasoning = stage is not None and stage.starts_in_reasoning()
        self.invoking = self.seen_call = self.in_parameter = False
        self.prefix = ""
        self.start = self.offset = self.index = 0
        self.pending = deque()

    def tag(self, closing: bool, name: str):
        # Values can contain literal examples of tool invocations. Only the
        # parameter's own terminator ends this region in the Rust parser.
        if self.in_parameter:
            if closing and name == "parameter":
                self.in_parameter = False
            return
        # A tool opener can end reasoning without an explicit </think>.
        if self.reasoning and closing:
            return
        self.reasoning = False
        if closing:
            if not self.seen_call:
                raise MalformedToolCall("Tool-call closer without an invocation")
            if name != "parameter":
                self.invoking = False
        elif name == "invoke":
            self.invoking = self.seen_call = True
        elif name == "parameter":
            if not self.invoking:
                raise MalformedToolCall("Tool parameter outside an invocation")
            self.in_parameter = True

    def _finish_call(self):
        if self.arguments is None:
            return
        try:
            raw = "".join(self.arguments)
            args = json.loads(raw, object_pairs_hook=_unique_object, parse_int=_finite_number,
                              parse_constant=_finite_number, parse_float=_finite_number)
            if not isinstance(args, dict):
                raise ValueError("expected object")
            if "\\u" in raw:  # Python accepts unpaired surrogate escapes that the wheel drops.
                json.dumps(args, ensure_ascii=False).encode("utf-8")
        except (ValueError, RecursionError):
            raise MalformedToolCall("Invalid JSON tool arguments") from None
        self.arguments = None

    def checked(self, chunks, *, truncated=False):
        """Validate parsed calls before Messages can turn broken JSON into an empty input.

        Use the wheel's actual call boundaries, even when a parameter quotes
        DSML. A length finish can legitimately interrupt the last JSON object.
        """
        for chunk in chunks:
            text = chunk.to_json()
            if (self.arguments is None and (self.called or not self.required)
                    and not any(k in text for k in ('"tool_calls":', '"tool_use"', '"function_call"'))):
                yield chunk
                continue
            obj = json.loads(text)
            name, field, key = ToolArguments.slot(obj)
            if name is not None:
                self._finish_call()
                if name not in self.declared:
                    raise MalformedToolCall("Undeclared tool name")
                if self.called and not self.parallel:
                    raise MalformedToolCall("Multiple calls when parallel tool use is disabled")
                self.called = True
                self.arguments = []
            if field is not None and self.arguments is not None:
                self.arguments.append(field[key])
            if not truncated:
                done = obj.get("choices") and obj["choices"][0].get("finish_reason")
                if done or obj.get("type") in ("content_block_stop", "response.function_call_arguments.done"):
                    self._finish_call()
                if (self.required and not self.called
                        and (done or obj.get("type") in ("message_delta", "response.completed"))):
                    raise MalformedToolCall("Missing required tool invocation")
            yield chunk

    def feed(self, ids):
        for offset, tid in enumerate(ids):
            symbol = self.symbols.get(tid)
            if symbol is None:
                self.prefix = ""
                continue
            if symbol == "</think>":
                self.reasoning = False
            if self.prefix:
                # Closing punctuation can share a token with the next tag or a newline.
                part = ">" if symbol.startswith(">") else '="' if symbol.startswith('="') else symbol
                candidate = self.prefix + part
                if candidate in _TAGS:
                    self.tag(*_TAGS[candidate])
                elif candidate in _PREFIXES:
                    self.prefix = candidate
                    continue
            self.prefix = ""
            if symbol.endswith(("<", "</")):
                self.prefix = "<" if symbol.endswith("<") else "</"
                self.start, self.offset = self.index, offset

    def chunks(self, ids, lps, finished):
        # Do not coalesce or split upstream deltas. Their logprobs, usage and the
        # chunk boundaries of valid tool streams must survive unchanged.
        self.index += 1
        self.pending.append((self.index, ids, lps))
        try:
            self.feed(ids)
        except MalformedToolCall:
            # A client stop string earlier in the same speculative delta wins.
            # Give the processor that prefix before raising the parse error.
            for index, batch, probs in self.pending:
                if index == self.start:
                    if self.offset:
                        yield batch[:self.offset], probs and probs[:self.offset]
                    break
                yield batch, probs
            raise
        while self.pending and (finished or not self.prefix or self.pending[0][0] < self.start):
            _, batch, probs = self.pending.popleft()
            yield batch, probs


class ToolArguments:
    """Resolve a redundant arguments wrapper against the current tool's schema.

    deepseek-recipe 0.2.0 emits calls in wire order, including parallel calls.
    Keep the invocation name even when two adjacent calls have identical JSON.
    """

    _PREFIX = '{"arguments"'

    def __init__(self, tools):
        self.properties = {}
        self.required = {}
        for tool in tools or ():
            params = tool.parameters
            props = params.get("properties") if isinstance(params, dict) else None
            if not isinstance(props, dict) or not props or "arguments" in props:
                continue
            required = params.get("required", [])
            if not isinstance(required, list) or not all(isinstance(k, str) for k in required):
                continue
            # Never rewrite a potentially valid literal property. Avoid guessing
            # about pattern or composite schemas and optional open objects.
            if ("arguments" in required or (not required and params.get("additionalProperties") is not False)
                    or any(key in params for key in ("patternProperties", "$ref", "oneOf", "allOf", "anyOf"))):
                continue
            self.properties[tool.name] = props.keys()
            self.required[tool.name] = set(required)
        self.name = None
        self.pending = []
        self.prefix = ""

    def unwrap(self, name, args):
        if name not in self.properties:
            return None
        if isinstance(args, str):
            # Validate the inner object as one complete JSON value. A second
            # field, duplicate key, or truncated call must stay untouched.
            if not args.startswith(self._PREFIX + ":") or not args.endswith("}"):
                return None
            original = args[len(self._PREFIX) + 1:-1].strip()
            try:
                inner = json.loads(original)
            except (ValueError, RecursionError):
                return None
        elif isinstance(args, dict) and args.keys() == {"arguments"}:
            original = inner = args["arguments"]
        else:
            return None
        if not isinstance(inner, dict) or not inner or not self.required[name] <= inner.keys() <= self.properties[name]:
            return None
        return original  # keep the generated spelling, including full-precision numbers

    def fix(self, obj):
        """Update only tool fields of complete responses and Responses done events."""
        changed = False
        response = obj.get("response", obj)
        for choice in response.get("choices", ()):
            for call in choice.get("message", {}).get("tool_calls") or ():
                fn = call["function"]
                value = self.unwrap(fn["name"], fn.get("arguments"))
                if value is not None:
                    fn["arguments"], changed = value, True
        for block in response.get("content") or ():
            if isinstance(block, dict) and block.get("type") == "tool_use":
                value = self.unwrap(block["name"], block.get("input"))
                if value is not None:
                    block["input"], changed = value, True
        for item in response.get("output") or [obj.get("item", {})]:
            if item.get("type") == "function_call":
                value = self.unwrap(item["name"], item.get("arguments"))
                if value is not None:
                    item["arguments"], changed = value, True
        if obj.get("type") == "response.function_call_arguments.done":
            value = self.unwrap(self.name, obj.get("arguments"))
            if value is not None:
                obj["arguments"], changed = value, True
        return changed

    @staticmethod
    def slot(obj):
        """Return (new invocation name, mutable argument fragment, field name)."""
        if obj.get("choices"):
            calls = obj["choices"][0].get("delta", {}).get("tool_calls")
            if calls:
                fn = calls[0]["function"]
                return fn.get("name"), fn, "arguments"
        kind = obj.get("type")
        if kind == "content_block_start":
            return obj["content_block"].get("name"), None, None
        if kind == "content_block_delta" and "partial_json" in obj["delta"]:
            return None, obj["delta"], "partial_json"
        if kind == "response.output_item.added":
            return obj["item"].get("name"), None, None
        if kind == "response.function_call_arguments.delta":
            return None, obj, "delta"
        return None, None, None

    def _flush(self):
        # Preserve the number and order of SSE frames, particularly Responses
        # sequence_number. On non-wrapper arguments replay every original byte.
        value = self.unwrap(self.name, "".join(part for _, _, part in self.pending))
        count = len(self.pending)
        for i, (event, text, _) in enumerate(self.pending):
            if value is not None:
                obj = json.loads(text)
                _, field, key = self.slot(obj)
                field[key] = value[i * len(value) // count:(i + 1) * len(value) // count]
                text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
            yield event, text
        self.pending.clear()
        self.prefix = ""

    def stream(self, event, text):
        # Rust emits the name first. Normal calls need only the first key to
        # disambiguate them. Only a possible wrapper waits for the entire value.
        if self.name is None and not any(k in text for k in ('"tool_calls":', '"tool_use"', '"function_call"')):
            yield event, text
            return
        obj = json.loads(text)
        name, field, key = self.slot(obj)
        if name is None and field is not None and self.name is not None:
            part = field[key]
            self.pending.append((event, text, part))
            if len(self.prefix) < len(self._PREFIX):
                self.prefix = (self.prefix + part)[:len(self._PREFIX)]
                if not self._PREFIX.startswith(self.prefix):
                    yield from self._flush()
                    self.name = None
            return
        if self.pending:
            yield from self._flush()
        if name is not None:
            self.name = name if name in self.properties else None
        if self.fix(obj):
            text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        yield event, text
