"""Opt-in parallel encoding for plain 1214 chat requests.

The API comes from DeepSeek deepseek-recipe 0.2.0, MIT, commit
93b0fd229cc9ffa6b1a8c63d42b0bf741bbec170 at
https://github.com/deepseek-ai/deepseek-recipe. The tokenizer is the MIT 1214
sfxnz EXL3 pack tokenizer. No upstream implementation is copied.

Construct SplitEncoder once per gateway with the exact tokenizer bytes
and a dedicated ThreadPoolExecutor. A failed submission retires this pool.
Call encode from
outside that pool after the original request conversion and render. Always
pass the exact conversation and RenderedPrompt for this request. The native
API exposes no path property and no link from a render back to its producer.
These two provenance conditions must hold at the integration site.

These properties apply only to the exact tokenizer fingerprint below.

* RenderedPrompt.special_ranges are disjoint Python code-point ranges.
  The native prompt encoder treats each marker separately and ignores added
  vocabulary in the gaps. Full Tokenizer.encode is equivalent in a gap only
  when no added spelling can match. The normalizer is empty. All 1,283
  spellings begin with '<' or U+FF5C. Reject either character in any gap.
* The first isolated Split isolates numbers. The second isolates CJK text.
  Neither consumes LF nor an ASCII letter. At LF followed by an ASCII
  letter, the third Split's punctuation/newline and whitespace/newline
  branches consume the LF before any whitespace lookahead can see a new
  end of string. Neither word branch admits LF before the letter. Each side
  therefore has identical isolated pieces when encoded independently.
  The final ByteLevel step has no prefix space or regex, BPE is deterministic
  per piece, and the ByteLevel postprocessor adds no IDs.
* Only the verified user gap can be subdivided. Every cut is immediately after
  LF and before an ASCII letter. Explicit native markers must each produce
  their registered singleton ID. All results are consumed in prompt order.

There is no application cache of prompt text or encoded IDs. The object owns
only the gateway, pool, static tokenizer metadata and configuration. Any shape
outside this proof uses the original native conversation encoder.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import re
import threading

import deepseek_recipe as d


NATIVE_SHA256 = "958e1562acfb484e6b834f8b2e6430b2b31af44a17afd32668b13a49527cd421"
TOKENIZER_SHA256 = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
_METADATA_BYTES = 268231  # File prefix ending immediately before model.vocab.
_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
_CUT = re.compile(r"\n(?=[A-Za-z])")
_BOS = "<｜begin▁of▁sentence｜>"
_SYSTEM, _USER, _ASSISTANT = "<｜System｜>", "<｜User｜>", "<｜Assistant｜>"
_THINK, _END = "<think>", "</think>"
_FIELDS = frozenset(("model", "messages", "max_tokens", "temperature", "stream",
                     "stream_options", "chat_template_kwargs", "thinking", "reasoning_effort"))


class _Native(Exception):
    """A redacted, fixed reason to use the conversation encoder."""


def _check(ok, reason):
    if not ok:
        raise _Native(reason)


def token_fanout(requested):
    """Use the CPU time and cores assigned to this process for one conversion."""
    try:
        requested = min(requested, len(os.sched_getaffinity(0)))
    except (OSError, AttributeError):
        requested = min(requested, os.cpu_count() or 1)
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max" and int(period) > 0:
            requested = min(requested, max(1, -(-int(quota) // int(period))))
    except (OSError, ValueError):
        pass
    return requested


def _metadata(path):
    # Hash the complete artifact with bounded reads. Parse just the metadata,
    # never the large BPE vocabulary or merge array.
    # A live gateway passes the bytes that built the tokenizer.
    with (io.BytesIO(path) if isinstance(path, bytes) else open(path, "rb")) as source:
        prefix = source.read(_METADATA_BYTES)
        digest = hashlib.sha256(prefix)
        while block := source.read(65536):
            digest.update(block)
    _check(digest.hexdigest() == TOKENIZER_SHA256, "tokenizer_fingerprint")
    meta = json.loads(prefix + b'"vocab": {}}}')
    _check(meta["normalizer"] == {"type": "Sequence", "normalizers": []}
           and meta["truncation"] is None and meta["padding"] is None
           and meta["post_processor"]["type"] == "ByteLevel"
           and meta["model"]["type"] == "BPE" and meta["model"]["dropout"] is None,
           "tokenizer_transform")
    pre = meta["pre_tokenizer"]
    steps = pre["pretokenizers"]
    # The full SHA above also pins the complete third pattern and its order.
    _check(pre["type"] == "Sequence" and len(steps) == 4
           and all(step["type"] == "Split" and step["behavior"] == "Isolated"
                   and step["invert"] is False and set(step["pattern"]) == {"Regex"}
                   for step in steps[:3])
           and steps[0]["pattern"]["Regex"] == r"\p{N}{1,3}"
           and steps[1]["pattern"]["Regex"] == "[一-龥぀-ゟ゠-ヿ]+"
           and steps[2]["pattern"]["Regex"].endswith("\\s*[\r\n]+|\\s+(?!\\S)|\\s+")
           and steps[3] == {"type": "ByteLevel", "add_prefix_space": False,
                            "trim_offsets": True, "use_regex": False}, "pretokenizer")
    added = meta["added_tokens"]
    _check(len(added) == 1283 and all(
        x["content"].startswith("<") or x["content"] == "｜DSML｜" for x in added
    ), "added_vocabulary")
    controls = {_BOS, _SYSTEM, _USER, _ASSISTANT, _THINK, _END, "<｜deepseek_image｜>", "｜DSML｜"}
    ids = {entry["content"]: entry["id"] for entry in added if entry["content"] in controls}
    _check(ids.keys() == controls, "added_controls")
    return ids


def _cuts(text, workers):
    """Use the nearest proven cut to each equally spaced code-point target."""
    offsets = (m.end() for m in _CUT.finditer(text))
    right = next(offsets, None)
    if right is None:
        return []
    left, selected = None, []
    workers = min(workers, len(text))
    for i in range(1, workers):
        target = (len(text) * i + workers // 2) // workers
        while right is not None and right < target:
            left, right = right, next(offsets, None)
        cut = left if right is None or (left is not None and target - left <= right - target) else right
        if not selected or cut > selected[-1]:
            selected.append(cut)
        if right is None:
            break
    return selected


class SplitEncoder:
    """A stateless per-request adapter. The caller creates and closes the thread pool."""

    def __init__(self, gw, tokenizer_path, executor, workers=4):
        if not isinstance(executor, ThreadPoolExecutor) or type(workers) is not int or workers < 2:
            raise ValueError("Pass a ThreadPoolExecutor and at least two workers")
        self.gw = gw
        self.executor = executor
        self.workers = workers
        self.tokenizer = gw.tokenizer
        self.encoding = gw.encoding
        self.disabled = None
        self._ids = {}
        try:
            _check(d.__version__ == "0.2.0" and type(self.tokenizer) is d.Tokenizer
                   and type(self.encoding) is d.DeepseekV41Encoding, "native_binding")
            with Path(d.__file__).with_name("_native.abi3.so").open("rb") as f:
                _check(hashlib.file_digest(f, "sha256").hexdigest() == NATIVE_SHA256, "native_fingerprint")
            self._ids = _metadata(tokenizer_path)
            for marker, token_id in self._ids.items():
                _check(self.tokenizer.encode(marker) == [token_id], "bound_tokenizer")
        except _Native as error:
            self.disabled = str(error)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, AttributeError):
            self.disabled = "metadata_error"

    def encode(self, conversation, rendered, *, protocol="chat", body, include_prompt=False):
        reason = self.disabled
        if reason is None:
            try:
                return self._attempt(conversation, rendered, protocol, body, include_prompt)
            except _Native as error:
                reason = str(error)
            except (RuntimeError, ValueError, TypeError, AttributeError, IndexError, KeyError):
                reason = "native_failure"
        # Leave the exception scope first to release request-local temporaries.
        return self.gw.encoding.encode(conversation), dict(
            mode="native", reason=reason, jobs=0, cuts=0, specials=0)

    def _attempt(self, conversation, rendered, protocol, body, include_prompt):
        _check(include_prompt is False and protocol == "chat" and type(body) is dict
               and body.keys() <= _FIELDS and body.get("model") == self.gw.served_name == _MODEL,
               "request_shape")
        _check(self.gw.tokenizer is self.tokenizer and self.gw.encoding is self.encoding
               and type(conversation) is d.Conversation and type(rendered) is d.RenderedPrompt,
               "binding_changed")
        messages = body.get("messages")
        _check(type(messages) is list and len(messages) == 1 and type(messages[0]) is dict
               and messages[0].keys() == {"role", "content"} and messages[0]["role"] == "user"
               and type(messages[0]["content"]) is str, "message_shape")
        text = messages[0]["content"]
        _check(not rendered.image_sources and not conversation.tools
               and conversation.response_format == "text" and conversation.response_schema is None
               and conversation.response_regex is None, "media_or_tools")
        _check("<" not in text and "｜" not in text, "literal_control")
        cuts = _cuts(text, self.workers)
        _check(cuts, "no_lf_cut")
        _check(threading.current_thread() not in getattr(self.executor, "_threads", ()), "nested_pool")

        prompt, ranges = rendered.prompt, rendered.special_ranges
        expected = ((_BOS, _SYSTEM, _USER, _ASSISTANT, _THINK) if conversation.thinking_mode
                    else (_BOS, _USER, _ASSISTANT, _END))
        _check(len(ranges) == len(expected), "native_layout")
        prefix, suffix = [], []
        output = prefix
        previous, position = None, 0
        for marker, (start, end) in zip(expected, ranges, strict=True):
            _check(type(start) is type(end) is int and position <= start < end <= len(prompt)
                   and prompt[start:end] == marker, "marker_range")
            if previous == _USER:
                _check(start - position == len(text) and prompt.startswith(text, position, start), "user_gap")
                output = suffix
            elif position != start:
                _check(previous == _SYSTEM, "unexpected_gap")
                gap = prompt[position:start]
                _check("<" not in gap and "｜" not in gap, "literal_control")
                output.extend(self.tokenizer.encode(gap))
            explicit = self.tokenizer.encode(prompt[start:end])
            _check(explicit == [self._ids[marker]], "not_singleton")
            output.extend(explicit)
            previous, position = marker, end
        _check(position == len(prompt) and output is suffix, "trailing_gap")

        futures = []
        try:
            start = 0
            try:
                for end in (*cuts, len(text)):
                    futures.append(self.executor.submit(self.tokenizer.encode, text[start:end]))
                    start = end
            except BaseException:
                # A thread start failure can leave a slice in the queue
                # without returning its Future. Drain the dedicated pool
                # before the caller releases the conversion lease.
                self.disabled = "submission_failed"
                self.executor.shutdown(wait=True, cancel_futures=True)
                raise
            for future in futures:
                prefix.extend(future.result())
        finally:
            # Join every submitted worker before releasing the conversion
            # lease. Cancelled queued items can retain slices of user text.
            for future in futures:
                if not future.cancelled():
                    future.exception()
        prefix.extend(suffix)
        return prefix, dict(mode="split", reason="ok", jobs=len(futures),
                            cuts=len(cuts), specials=len(ranges))
