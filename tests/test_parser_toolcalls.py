# SPDX-License-Identifier: MIT
"""CPU-only regression tests for the DeepSeek V4.1 tool-call parser.

Run inside dsv41-flash-exl3-sm121:e23-1214 with docker/patch mounted as
/opt/dsv41-patch and docker/patch/sitecustomize.py mounted at
/usr/lib/python3.12/sitecustomize.py (see docs/TOOL_PARSER_PORT.md).

Covers vLLM PRs #75792 (parallel calls with identical raw args use their own
tool schema) and #73873 / issue #73872 (genuine-token orphan DSML closers and
headless parameters raise a retryable 503, while plain-text BPE quotes stay
verbatim). Helpers are adapted from vLLM's tests/parser/engine/replay_harness.py
(Apache-2.0, Copyright contributors to the vLLM project).
"""

from __future__ import annotations

import importlib.util
import inspect
import json
from dataclasses import dataclass, field

import pytest

if importlib.util.find_spec("vllm") is None:
    pytest.skip(
        "vllm is not installed on this host; run this suite in "
        "dsv41-flash-exl3-sm121:e23-1214",
        allow_module_level=True,
    )

from vllm.entrypoints.generate.base.protocol import DeltaMessage
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.parser_manager import ParserManager

CALLS = (
    '\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="get_weather">\n'
    '<｜DSML｜ parameter name="city" string="true">杭州</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="count" string="false">42</｜DSML｜ parameter>\n'
    '</｜DSML｜ invoke>\n<｜DSML｜ invoke name="add">\n'
    '<｜DSML｜ parameter name="x" string="false">1.5</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="y" string="false">2.25</｜DSML｜ parameter>\n'
    "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
)

DUMMY_TOOLS = [
    {
        "type": "function",
        "function": {"name": "stub", "parameters": {"type": "object"}},
    },
]


@dataclass(slots=True)
class ParseOutput:
    reasoning: str = ""
    content: str = ""
    tool_calls: list[dict] = field(default_factory=list)


class MockTokenizer:
    """Minimal tokenizer mock: no model, no tokenizer files, CPU only."""

    __slots__ = (
        "_vocab",
        "_token_ids",
        "_token_decode_map",
        "_special_ids",
        "eos_token_id",
        "bos_token_id",
        "pad_token_id",
        "_all_special_tokens",
    )

    def __init__(self, vocab: dict[str, int], tokens: list[tuple[int, str]]) -> None:
        self._vocab = vocab
        self._token_ids = [tid for tid, _ in tokens]
        self._token_decode_map = {tid: text for tid, text in tokens}
        self._special_ids = set(vocab.values())
        self._all_special_tokens = list(vocab.keys())
        self.eos_token_id = None
        self.bos_token_id = None
        self.pad_token_id = None

    def get_vocab(self) -> dict[str, int]:
        return self._vocab

    @property
    def all_special_tokens(self) -> list[str]:
        return self._all_special_tokens

    @property
    def all_special_ids(self) -> list[int]:
        return [
            self._vocab[token]
            for token in self._all_special_tokens
            if token in self._vocab
        ]

    def encode(self, text: str, **kwargs) -> list[int]:
        return self._token_ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        parts: list[str] = []
        for tid in ids:
            if skip_special_tokens and tid in self._special_ids:
                continue
            parts.append(self._token_decode_map.get(tid, f"?{tid}?"))
        return "".join(parts)


def _test_request(tools: list[dict] | None = None) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "test"}],
        tools=tools,
    )


def replay_streaming(
    parser,
    tokens: list[tuple[int, str]],
    chunk_size: int | None = None,
    finished_on_last: bool = False,
    tools: list[dict] | None = None,
    prompt_token_ids: list[int] | None = None,
) -> list[DeltaMessage | None]:
    if chunk_size is None:
        chunk_size = len(tokens)
    results: list[DeltaMessage | None] = []
    all_ids = [tid for tid, _ in tokens]
    all_texts = [text for _, text in tokens]
    request = _test_request(tools=tools)
    first_prompt_ids = prompt_token_ids if prompt_token_ids is not None else []
    chunks = list(range(0, len(tokens), chunk_size))
    for i, start in enumerate(chunks):
        batch_end = min(start + chunk_size, len(tokens))
        batch_ids = all_ids[start:batch_end]
        delta_text = "".join(all_texts[start:batch_end])
        is_last = i == len(chunks) - 1
        results.append(
            parser.parse_delta(
                delta_text,
                batch_ids,
                request,
                prompt_token_ids=first_prompt_ids if start == 0 else None,
                finished=finished_on_last and is_last,
            )
        )
    return results


def collect_output(results: list[DeltaMessage | None]) -> ParseOutput:
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_calls_by_idx: dict[int, dict] = {}
    for delta in results:
        if delta is None:
            continue
        if delta.reasoning:
            reasoning_parts.append(delta.reasoning)
        if delta.content:
            content_parts.append(delta.content)
        if delta.tool_calls:
            for tc in delta.tool_calls:
                if tc.function and tc.function.name:
                    existing = tool_calls_by_idx.get(tc.index)
                    if existing is None:
                        tool_calls_by_idx[tc.index] = {
                            "name": tc.function.name,
                            "_args_parts": [tc.function.arguments or ""],
                        }
                    else:
                        existing["_args_parts"].append(tc.function.arguments or "")
                elif tc.function and tc.function.arguments:
                    existing = tool_calls_by_idx.get(tc.index)
                    if existing is not None:
                        existing["_args_parts"].append(tc.function.arguments)
    return ParseOutput(
        reasoning="".join(reasoning_parts),
        content="".join(content_parts),
        tool_calls=[
            {"name": tc["name"], "arguments": "".join(tc["_args_parts"])}
            for tc in tool_calls_by_idx.values()
        ],
    )


def tokenizer_for(text, special_calls):
    vocab = {"<think>": 50, "</think>": 51, "<｜User｜>": 54, "<｜Assistant｜>": 55}
    if special_calls:
        vocab |= {"<｜DSML｜ calls>": 52, "</｜DSML｜ calls>": 53}
    tokens: list[tuple[int, str]] = []
    remaining = text
    while remaining:
        special = next((marker for marker in vocab if remaining.startswith(marker)), None)
        piece = special or remaining[0]
        tokens.append((vocab[piece] if special else 100 + len(tokens), piece))
        remaining = remaining[len(piece) :]
    return MockTokenizer(vocab, tokens), tokens


def parser_for(tokenizer, controls):
    cls = ParserManager.get_parser(
        tool_parser_name="deepseek_v41",
        reasoning_parser_name="deepseek_v41",
        enable_auto_tools=True,
    )
    assert cls is not None
    return cls(tokenizer, chat_template_kwargs=controls)


def _dsml_atom_tokenizer(segments: list[tuple[str, bool]]):
    vocab = {
        "<think>": 50,
        "</think>": 51,
        "<｜User｜>": 54,
        "<｜Assistant｜>": 55,
        "｜DSML｜": 56,
    }
    tokens: list[tuple[int, str]] = []
    next_id = 100
    for text, genuine in segments:
        i = 0
        while i < len(text):
            if text.startswith("<think>", i):
                tokens.append((50, "<think>"))
                i += len("<think>")
            elif text.startswith("</think>", i):
                tokens.append((51, "</think>"))
                i += len("</think>")
            elif genuine and text.startswith("｜DSML｜", i):
                tokens.append((56, "｜DSML｜"))
                i += len("｜DSML｜")
            else:
                tokens.append((next_id, text[i]))
                next_id += 1
                i += 1
    full_text = "".join(text for text, _ in segments)
    tokenizer = MockTokenizer(vocab, tokens)
    tokenizer._all_special_tokens = [key for key in vocab if key != "｜DSML｜"]
    return tokenizer, tokens, full_text


def _retryable_error_cls():
    import vllm.exceptions as exc_mod

    return getattr(exc_mod, "RetryableRequestError", None)


def _expect_retryable_503(fn):
    try:
        result = fn()
    except Exception as exc:
        return exc, None
    return None, result


def _assert_retryable_503(exc, leaked, context):
    cls = _retryable_error_cls()
    assert exc is not None, (
        f"{context}: parser leaked raw DSML instead of retryable 503; "
        f"leaked={leaked!r}"
    )
    assert getattr(exc, "status_code", None) == 503, (
        f"{context}: expected 503, got {type(exc).__name__}: {exc!r}"
    )
    if cls is not None:
        assert isinstance(exc, cls), (
            f"{context}: expected RetryableRequestError, got {type(exc).__name__}"
        )


# ---------------------------------------------------------------------------
# PR #75792: parallel calls with identical raw args use their own schema
# ---------------------------------------------------------------------------


def test_parallel_calls_identical_raw_args_use_own_schema():
    param = (
        '<｜DSML｜ parameter name="arguments" string="false">'
        '{"x": 1}</｜DSML｜ parameter>\n'
    )
    text = (
        "<｜DSML｜ calls>\n"
        '<｜DSML｜ invoke name="tool_wrapped">\n'
        f"{param}"
        "</｜DSML｜ invoke>\n"
        '<｜DSML｜ invoke name="tool_literal">\n'
        f"{param}"
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>"
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "tool_wrapped",
                "parameters": {
                    "type": "object",
                    "properties": {"x": {"type": "integer"}},
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "tool_literal",
                "parameters": {
                    "type": "object",
                    "properties": {"arguments": {"type": "object"}},
                },
            },
        },
    ]
    tokenizer, tokens = tokenizer_for(text, False)
    output = collect_output(
        replay_streaming(
            parser_for(tokenizer, {"thinking": False}),
            tokens,
            chunk_size=13,
            finished_on_last=True,
            tools=tools,
        )
    )
    assert [call["name"] for call in output.tool_calls] == [
        "tool_wrapped",
        "tool_literal",
    ]
    assert [json.loads(call["arguments"]) for call in output.tool_calls] == [
        {"x": 1},
        {"arguments": {"x": 1}},
    ]


def test_parallel_calls_identical_raw_args_non_streaming_engine():
    from vllm.parser.deepseek_v41 import DeepSeekV41Parser

    param = (
        '<｜DSML｜ parameter name="arguments" string="false">'
        '{"x": 1}</｜DSML｜ parameter>\n'
    )
    text = (
        "<｜DSML｜ calls>\n"
        '<｜DSML｜ invoke name="tool_wrapped">\n'
        f"{param}"
        "</｜DSML｜ invoke>\n"
        '<｜DSML｜ invoke name="tool_literal">\n'
        f"{param}"
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>"
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "tool_wrapped",
                "parameters": {
                    "type": "object",
                    "properties": {"x": {"type": "integer"}},
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "tool_literal",
                "parameters": {
                    "type": "object",
                    "properties": {"arguments": {"type": "object"}},
                },
            },
        },
    ]
    tokenizer, _ = tokenizer_for(text, False)
    parser = DeepSeekV41Parser(
        tokenizer, tools=tools, chat_template_kwargs={"thinking": False}
    )
    result = parser.extract_tool_calls(text, _test_request(tools=tools))
    assert [tc.function.name for tc in result.tool_calls] == [
        "tool_wrapped",
        "tool_literal",
    ]
    assert [json.loads(tc.function.arguments) for tc in result.tool_calls] == [
        {"x": 1},
        {"arguments": {"x": 1}},
    ]


def test_parallel_calls_identical_raw_args_v32_engine():
    from vllm.parser.deepseek_v32 import DeepSeekV32Parser

    param = (
        '<｜DSML｜parameter name="arguments" string="false">'
        '{"x": 1}</｜DSML｜parameter>\n'
    )
    text = (
        "<｜DSML｜function_calls>\n"
        '<｜DSML｜invoke name="tool_wrapped">\n'
        f"{param}"
        "</｜DSML｜invoke>\n"
        '<｜DSML｜invoke name="tool_literal">\n'
        f"{param}"
        "</｜DSML｜invoke>\n"
        "</｜DSML｜function_calls>"
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "tool_wrapped",
                "parameters": {
                    "type": "object",
                    "properties": {"x": {"type": "integer"}},
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "tool_literal",
                "parameters": {
                    "type": "object",
                    "properties": {"arguments": {"type": "object"}},
                },
            },
        },
    ]
    tokenizer, _ = tokenizer_for(text, False)
    parser = DeepSeekV32Parser(tokenizer, tools=tools)
    result = parser.extract_tool_calls(text, _test_request(tools=tools))
    assert [tc.function.name for tc in result.tool_calls] == [
        "tool_wrapped",
        "tool_literal",
    ]
    assert [json.loads(tc.function.arguments) for tc in result.tool_calls] == [
        {"x": 1},
        {"arguments": {"x": 1}},
    ]


# ---------------------------------------------------------------------------
# PR #73873 / issue #73872: genuine-token orphan DSML guard
# ---------------------------------------------------------------------------

ORPHAN_RAWS = [
    "</think>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
    (
        '</think><｜DSML｜ parameter name="timeout_ms" string="false">'
        "5000</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
    ),
    (
        '</think><｜DSML｜ parameter name="content" string="true">abc'
        "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n"
        '<｜DSML｜ invoke name="get_weather">\n'
        '<｜DSML｜ parameter name="city" string="true">Hangzhou'
        "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
    ),
    (
        '</think><｜DSML｜ calls>\n<｜DSML｜ invoke name="get_weather">\n'
        '<｜DSML｜ parameter name="city" string="true">Hangzhou'
        "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n"
        '<｜DSML｜ parameter name="content" string="true">orphan2'
        "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
    ),
]


@pytest.mark.parametrize("chunk_size", [1, 7, 10000])
@pytest.mark.parametrize("raw", ORPHAN_RAWS)
def test_orphan_genuine_dsml_raises_retryable_error(chunk_size, raw):
    tokenizer, tokens, text = _dsml_atom_tokenizer([(raw, True)])
    parser = parser_for(tokenizer, {"thinking": True})
    exc, leaked = _expect_retryable_503(
        lambda: collect_output(
            replay_streaming(
                parser,
                tokens,
                chunk_size=chunk_size,
                finished_on_last=True,
                tools=DUMMY_TOOLS,
                prompt_token_ids=[50],
            )
        )
    )
    _assert_retryable_503(exc, leaked, f"streaming chunk_size={chunk_size}")

    parser_full = parser_for(tokenizer, {"thinking": True})
    exc_full, leaked_full = _expect_retryable_503(
        lambda: parser_full.parse(
            text,
            _test_request(tools=DUMMY_TOOLS),
            enable_auto_tools=True,
            model_output_token_ids=[tid for tid, _ in tokens],
        )
    )
    _assert_retryable_503(exc_full, leaked_full, f"parse chunk_size={chunk_size}")


@pytest.mark.parametrize("chunk_size", [1, 7, 10000])
def test_plain_text_dsml_prose_is_preserved_even_before_genuine_call(chunk_size):
    prose = "Example closer: </｜DSML｜ invoke>\n</｜DSML｜ calls>\n"
    tokenizer, tokens, text = _dsml_atom_tokenizer(
        [("Plan.</think>", True), (prose, False), (CALLS, True)]
    )
    parser = parser_for(tokenizer, {"thinking": True})
    output = collect_output(
        replay_streaming(
            parser,
            tokens,
            chunk_size=chunk_size,
            finished_on_last=True,
            tools=DUMMY_TOOLS,
            prompt_token_ids=[50],
        )
    )
    assert output.reasoning == "Plan."
    assert output.content.strip() == prose.strip()
    assert [call["name"] for call in output.tool_calls] == ["get_weather", "add"]

    parser_full = parser_for(tokenizer, {"thinking": True})
    reasoning, content, calls = parser_full.parse(
        text,
        _test_request(tools=DUMMY_TOOLS),
        enable_auto_tools=True,
        model_output_token_ids=[tid for tid, _ in tokens],
    )
    assert reasoning == "Plan."
    assert (content or "").strip() == prose.strip()
    assert [call.name for call in calls or []] == ["get_weather", "add"]


def test_orphan_dsml_ignored_when_tools_disabled():
    raw = "</think>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
    tokenizer, tokens, text = _dsml_atom_tokenizer([(raw, True)])
    output_ids = [tid for tid, _ in tokens]

    req_none = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        tools=DUMMY_TOOLS,
        tool_choice="none",
    )
    p_none = parser_for(tokenizer, {"thinking": True})
    _, content_none, calls_none = p_none.parse(
        text, req_none, enable_auto_tools=True, model_output_token_ids=output_ids
    )
    assert "</｜DSML｜ invoke>" in (content_none or "")
    assert not calls_none

    req_no_tools = _test_request(tools=None)
    p_no_tools = parser_for(tokenizer, {"thinking": True})
    _, content_no_tools, calls_no_tools = p_no_tools.parse(
        text, req_no_tools, enable_auto_tools=True, model_output_token_ids=output_ids
    )
    assert "</｜DSML｜ invoke>" in (content_no_tools or "")
    assert not calls_no_tools


def test_retryable_error_maps_to_http_503():
    from vllm.entrypoints.serve.exception_handling.error_response import (
        create_error_response,
    )
    from vllm.exceptions import RetryableRequestError

    exc = RetryableRequestError("Malformed tool-call markup without an opener")
    assert exc.status_code == 503
    response = create_error_response(exc)
    assert response.error.code == 503


@pytest.mark.parametrize("chunk_size", [1, 7, 10000])
@pytest.mark.parametrize(
    ("opener", "closer"),
    [
        ("<｜DSML｜ tool_calls>", "</｜DSML｜ tool_calls>"),
        ("<｜DSML｜tool_calls>", "</｜DSML｜tool_calls>"),
        ("<｜DSML｜ tool_call>", "</｜DSML｜ tool_call>"),
        ("<｜DSML｜tool_call>", "</｜DSML｜tool_call>"),
    ],
)
def test_drifted_wrapper_variants_parse_without_leaking_closers(
    chunk_size, opener, closer
):
    raw = (
        f"Plan.</think>Checking.{opener}\n"
        '<｜DSML｜ invoke name="get_weather">\n'
        '<｜DSML｜ parameter name="city" string="true">Hangzhou</｜DSML｜ parameter>\n'
        f"</｜DSML｜ invoke>\n{closer}"
    )
    tokenizer, tokens, text = _dsml_atom_tokenizer([(raw, True)])
    output = collect_output(
        replay_streaming(
            parser_for(tokenizer, {"thinking": True}),
            tokens,
            chunk_size=chunk_size,
            finished_on_last=True,
            tools=DUMMY_TOOLS,
            prompt_token_ids=[50],
        )
    )
    assert output.reasoning == "Plan."
    assert output.content.strip() == "Checking."
    assert [call["name"] for call in output.tool_calls] == ["get_weather"]

    p_full = parser_for(tokenizer, {"thinking": True})
    reasoning, content, calls = p_full.parse(
        text,
        _test_request(tools=DUMMY_TOOLS),
        enable_auto_tools=True,
        model_output_token_ids=[tid for tid, _ in tokens],
    )
    assert reasoning == "Plan."
    assert (content or "").strip() == "Checking."
    assert [call.name for call in calls or []] == ["get_weather"]


def test_stray_closers_absorbed_in_reasoning_and_after_valid_call():
    raw_reason = "Thinking </｜DSML｜ invoke> ok.</think>Final answer."
    tok_r, tokens_r, _ = _dsml_atom_tokenizer([(raw_reason, True)])
    out_r = collect_output(
        replay_streaming(
            parser_for(tok_r, {"thinking": True}),
            tokens_r,
            chunk_size=1,
            finished_on_last=True,
            tools=DUMMY_TOOLS,
            prompt_token_ids=[50],
        )
    )
    assert "</｜DSML｜ invoke>" not in out_r.reasoning
    assert out_r.content == "Final answer."
    assert out_r.tool_calls == []

    raw_after = CALLS + "\n</｜DSML｜ invoke>\n</｜DSML｜ parameter>\n</｜DSML｜ calls>"
    tok_a, tokens_a, _ = _dsml_atom_tokenizer([("</think>" + raw_after, True)])
    out_a = collect_output(
        replay_streaming(
            parser_for(tok_a, {"thinking": True}),
            tokens_a,
            chunk_size=7,
            finished_on_last=True,
            tools=DUMMY_TOOLS,
            prompt_token_ids=[50],
        )
    )
    assert not out_a.content.strip()
    assert [call["name"] for call in out_a.tool_calls] == ["get_weather", "add"]


# ---------------------------------------------------------------------------
# Positive controls: existing valid parsing and the legacy parser contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("special_calls", [False, True])
@pytest.mark.parametrize("chunk_size", [1, 7, 10000])
def test_valid_parallel_calls_still_parse(thinking, special_calls, chunk_size):
    text = ("Plan.</think>" if thinking else "") + "Checking." + CALLS
    tokenizer, tokens = tokenizer_for(text, special_calls)
    parser = parser_for(tokenizer, {"thinking": thinking})
    output = collect_output(
        replay_streaming(
            parser,
            tokens,
            chunk_size=chunk_size,
            finished_on_last=True,
            tools=DUMMY_TOOLS,
            prompt_token_ids=[50 if thinking else 51],
        )
    )
    assert output.reasoning == ("Plan." if thinking else "")
    assert output.content.strip() == "Checking."
    assert [call["name"] for call in output.tool_calls] == ["get_weather", "add"]
    assert [json.loads(call["arguments"]) for call in output.tool_calls] == [
        {"city": "杭州", "count": 42},
        {"x": 1.5, "y": 2.25},
    ]


def test_legacy_engine_based_parsers_accept_model_output_token_ids():
    from vllm.tool_parsers.k2_horizon_tool_parser import K2HorizonToolParser

    assert (
        "model_output_token_ids"
        in inspect.signature(K2HorizonToolParser.extract_tool_calls).parameters
    )
