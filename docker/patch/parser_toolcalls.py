# SPDX-License-Identifier: MIT
"""Runtime fixes for DeepSeek V4.1 tool-call parsing in the e23-1214 image.

Ports two upstream vLLM changes onto the parser package installed in
dsv41-flash-exl3-sm121:e23-1214 (vLLM 0.1.dev20904+g179dd0fa9):

* PR #75792: ParserEngine argument conversion receives the ToolCallSlot so
  parallel calls with identical raw argument text use their own tool schema.
  https://github.com/vllm-project/vllm/pull/75792
  head 5ca00bf9cf53239bb95a3568bef2c8badf017df7
* PR #73873 (issue #73872): guard genuine-token DSML orphan closers and
  headless parameters in DeepSeek V4.1. Genuine token orphans raise a
  retryable 503 while plain-text BPE quotes of the same markup stay content.
  https://github.com/vllm-project/vllm/pull/73873
  https://github.com/vllm-project/vllm/issues/73872
  head 5cce60f84f11e296cc4c435eddca97a7338c63e7

Portions are adapted from vLLM, Copyright contributors to the vLLM project,
licensed under Apache-2.0. The installed image predates both changes, so the
fix is applied at runtime by sitecustomize hooks (one install function per
vLLM module). No installed file is rewritten on disk.

The module also covers the second commit of #73873: engine-based legacy tool
parsers accept ``model_output_token_ids`` so the non-streaming content token
stream can reach the parser engine.
"""

from __future__ import annotations

import functools
import json
from collections import deque
from dataclasses import replace
from http import HTTPStatus
from typing import NamedTuple

DSML_ATOM = "｜DSML｜"
DSML_TOOL_START_VARIANTS = (
    "<｜DSML｜ tool_calls>",
    "<｜DSML｜tool_calls>",
    "<｜DSML｜ tool_call>",
    "<｜DSML｜tool_call>",
)
DSML_TOOL_END_VARIANTS = (
    "</｜DSML｜ tool_calls>",
    "</｜DSML｜tool_calls>",
    "</｜DSML｜ tool_call>",
    "</｜DSML｜tool_call>",
)

_DONE: set[str] = set()


class ReasoningEnd(NamedTuple):
    """Where reasoning ends in a token sequence (upstream #73873 helper)."""

    offset: int
    implicit: bool


def _flatten_literal_values(values):
    for value in values:
        if isinstance(value, str):
            yield value
        else:
            yield from value


def install_exceptions() -> str:
    """Expose vllm.exceptions.RetryableRequestError (HTTP 503)."""
    key = "exceptions"
    if key in _DONE:
        return "already installed"
    import vllm.exceptions as exc_mod

    if not hasattr(exc_mod, "RetryableRequestError"):

        class RetryableRequestError(exc_mod.GenerationError):
            """A transient request-level failure that is safe to retry."""

            def __init__(self, message: str = "Request failed; please retry"):
                super().__init__(message)
                self.status_code = HTTPStatus.SERVICE_UNAVAILABLE

        RetryableRequestError.__module__ = exc_mod.__name__
        exc_mod.RetryableRequestError = RetryableRequestError
    _DONE.add(key)
    return "armed"


def install_lexer() -> str:
    """Let terminals_from_literals accept tuple[str, ...] spellings."""
    key = "lexer"
    if key in _DONE:
        return "already installed"
    import vllm.parser.engine.incremental_lexer as lex

    def terminals_from_literals(literals):
        defs = []
        for name, value in literals.items():
            spellings = (value,) if isinstance(value, str) else tuple(value)
            for lit in spellings:
                defs.append(
                    lex.TerminalDef(
                        name=name,
                        pattern=lex.re.compile(lex.re.escape(lit)),
                        is_literal=True,
                        literal=lit,
                    )
                )
        return defs

    terminals_from_literals._dsv41_tuple_literals = True  # type: ignore[attr-defined]
    lex.terminals_from_literals = terminals_from_literals
    _DONE.add(key)
    return "armed"


def install_config() -> str:
    """Give every ParserEngineConfig the new orphan-guard attributes."""
    key = "config"
    if key in _DONE:
        return "already installed"
    import vllm.parser.engine.parser_engine_config as cfg_mod

    cls = cfg_mod.ParserEngineConfig
    for name, value in (
        ("orphan_guard_token", None),
        ("absorb_reasoning_terminals", frozenset()),
        ("orphan_tool_error_terminals", frozenset()),
    ):
        if not hasattr(cls, name):
            setattr(cls, name, value)
    _DONE.add(key)
    return "armed"


def install_streaming() -> str:
    """Port the genuine-token orphan guard to StreamingParserEngine."""
    key = "streaming"
    if key in _DONE:
        return "already installed"
    import vllm.parser.engine.streaming_parser_engine as spe
    from vllm.logger import init_logger
    from vllm.parser.engine.parser_engine_config import ParserState

    logger = init_logger("vllm.parser.engine.streaming_parser_engine")
    engine_cls = spe.StreamingParserEngine

    def _build_drop_info(config, tokenizer):
        try:
            special_tokens = list(tokenizer.all_special_tokens)
            special_ids = list(tokenizer.all_special_ids)
        except (AttributeError, NotImplementedError):
            return None

        if not special_tokens:
            return None

        configured_texts = (
            set(_flatten_literal_values(config.token_id_terminals.values()))
            | set(_flatten_literal_values(config.terminals.values()))
            | set(config.preserve_tokens)
        )
        guard = getattr(config, "orphan_guard_token", None)
        if guard is not None:
            configured_texts.add(guard)

        extra_token_ids: dict[int, str] = {}
        drop_texts: set[str] = set()
        for text, tid in zip(special_tokens, special_ids):
            if text not in configured_texts:
                extra_token_ids[tid] = spe.DROP_TERMINAL
                drop_texts.add(text)

        if not drop_texts:
            return None

        import regex as re

        drop_terminal_defs = [
            spe.TerminalDef(
                name=spe.DROP_TERMINAL,
                pattern=re.compile(re.escape(text)),
                is_literal=True,
                literal=text,
            )
            for text in drop_texts
        ]

        all_terminal_defs = list(config.terminal_defs) + drop_terminal_defs
        lexer_shape = spe.LexerShape(all_terminal_defs)

        return spe._DropInfo(
            lexer_shape=lexer_shape,
            extra_token_ids=extra_token_ids,
        )

    def _is_genuine_orphan_terminal(self, value: str) -> bool:
        """True iff *value* at the current position carries the guard token ID."""
        guard_id = getattr(self, "_orphan_guard_token_id", None)
        if (
            guard_id is None
            or not self._ever_had_token_ids
            or self._scanner.tokenizer is None
        ):
            return False

        tok = self._scanner.tokenizer
        span = max(len(value), 12)
        if self._bulk_token_ids:
            ids = self._bulk_token_ids
            target = self._bulk_char_offset
            lo, hi = 0, len(ids)
            while lo < hi:
                mid = (lo + hi) // 2
                if len(tok.decode(ids[:mid], skip_special_tokens=False)) < target:
                    lo = mid + 1
                else:
                    hi = mid
            start = max(0, lo - 4)
            end = min(len(ids), lo + span + 4)
            window = ids[start:end]
        else:
            window = tuple(self._orphan_token_window)

        if guard_id not in window:
            return False
        for idx, tid in enumerate(window):
            if tid != guard_id:
                continue
            snippet = tok.decode(
                window[max(0, idx - 4) : idx + span], skip_special_tokens=False
            )
            if value in snippet:
                return True
        return False

    original_init = engine_cls.__init__
    original_reset = engine_cls.reset
    original_on_terminal = engine_cls._on_terminal

    def _init(self, config, tokenizer, initial_state=None, vocab=None):
        original_init(self, config, tokenizer, initial_state=initial_state, vocab=vocab)
        guard = getattr(config, "orphan_guard_token", None)
        guard_id = None
        if guard is not None and tokenizer is not None:
            if vocab is None:
                try:
                    vocab = tokenizer.get_vocab()
                except Exception:
                    vocab = None
            if vocab is not None:
                guard_id = vocab.get(guard)
        self._orphan_guard_token_id = guard_id
        self.orphan_tool_errors_enabled = True

    def _reset(self, initial_state=None):
        original_reset(self, initial_state=initial_state)
        self._orphan_token_window = deque(maxlen=64)
        self._bulk_token_ids = ()
        self._bulk_char_offset = 0

    def _feed(self, delta_text, delta_token_ids):
        if delta_token_ids:
            self._ever_had_token_ids = True
            if getattr(self, "_orphan_guard_token_id", None) is not None:
                if len(delta_token_ids) > 64:
                    self._bulk_token_ids = delta_token_ids
                    self._bulk_char_offset = 0
                else:
                    self._bulk_token_ids = ()
                    self._orphan_token_window.extend(delta_token_ids)

        # Fast path: skip scanner and lexer when the delta is plain
        # content with no special tokens and no terminal-starting chars.
        if (
            delta_text
            and not self._lexer.buffer
            and not self._scanner._deferred_terminals
            and self._lexer._literal_first_chars.isdisjoint(delta_text)
        ):
            has_special = False
            for tid in delta_token_ids:
                if tid in self._resolved_token_ids:
                    has_special = True
                    break
            if not has_special:
                events = self._emit_for_state(
                    delta_text, token_count=len(delta_token_ids)
                )
                self._record_reasoning_tokens(events)
                return events

        scanner_items = self._scanner.scan(delta_text, delta_token_ids)

        if len(scanner_items) == 1 and isinstance(scanner_items[0], spe.TextChunk):
            item = scanner_items[0]
            lex_tokens = self._lexer.feed(item.text, item.token_texts, item.token_count)
            if len(lex_tokens) == 1 and lex_tokens[0].terminal == spe.CONTENT_TERMINAL:
                events = self._emit_for_state(
                    lex_tokens[0].value,
                    token_count=lex_tokens[0].token_count,
                )
                if self._bulk_token_ids:
                    self._bulk_char_offset += len(lex_tokens[0].value)
            else:
                events = self._process_lex_tokens(lex_tokens)
            self._record_reasoning_tokens(events)
            return events

        events = self._process_scanner_items(scanner_items)
        self._record_reasoning_tokens(events)
        return events

    def _process_scanner_items(self, items):
        events = []
        for item in items:
            if isinstance(item, spe.PreLexedTerminal):
                events.extend(self._process_lex_tokens(self._lexer.flush()))
                events.extend(self._on_terminal(item.terminal, item.text))
                if self._bulk_token_ids:
                    self._bulk_char_offset += len(item.text)
            elif isinstance(item, spe.TextChunk):
                if not item.text and item.token_count:
                    events.extend(
                        self._emit_for_state("", token_count=item.token_count)
                    )
                else:
                    events.extend(
                        self._process_lex_tokens(
                            self._lexer.feed(
                                item.text, item.token_texts, item.token_count
                            )
                        )
                    )
        return events

    def _process_lex_tokens(self, tokens):
        events = []
        strict = self._token_id_terminal_names if self._ever_had_token_ids else None
        for tok in tokens:
            if tok.terminal == spe.CONTENT_TERMINAL or (
                strict and tok.terminal in strict
            ):
                events.extend(self._on_content(tok.value, tok.token_count))
            else:
                events.extend(
                    self._on_terminal(tok.terminal, tok.value, tok.token_count)
                )
            if self._bulk_token_ids:
                self._bulk_char_offset += len(tok.value)
        return events

    def _on_terminal(self, terminal, value, token_count=0):
        transition = self.config.transitions.get((self.state, terminal))
        if transition is None and not (
            self._has_drops and terminal == spe.DROP_TERMINAL
        ):
            absorb = getattr(
                self.config, "absorb_reasoning_terminals", frozenset()
            )
            orphan_errors = getattr(
                self.config, "orphan_tool_error_terminals", frozenset()
            )
            if (
                self.state == ParserState.REASONING
                and not self.skip_reasoning_parsing
                and terminal in absorb
                and self._is_genuine_orphan_terminal(value)
            ):
                logger.warning(
                    "Orphan structural closer absorbed in REASONING: terminal=%s "
                    "reasoning_tokens=%d",
                    terminal,
                    self._reasoning_token_count,
                )
                return []
            if (
                not self.skip_tool_parsing
                and getattr(self, "orphan_tool_errors_enabled", True)
                and self.state
                in (
                    ParserState.CONTENT,
                    ParserState.TOOL_PREAMBLE,
                    ParserState.TOOL_BETWEEN,
                )
                and terminal in orphan_errors
                and self._is_genuine_orphan_terminal(value)
            ):
                if (
                    self.state == ParserState.TOOL_PREAMBLE
                    and self.tool_index >= 0
                    and terminal in absorb
                ):
                    return []
                logger.warning(
                    "Orphan structural tool markup in %s: terminal=%s "
                    "tool_index=%d reasoning_tokens=%d",
                    self.state.name,
                    terminal,
                    self.tool_index,
                    self._reasoning_token_count,
                )
                from vllm.exceptions import RetryableRequestError

                raise RetryableRequestError(
                    "Malformed tool-call markup without an opener; please retry"
                )
        return original_on_terminal(self, terminal, value, token_count)

    spe._build_drop_info = _build_drop_info
    engine_cls.__init__ = _init
    engine_cls.reset = _reset
    engine_cls.feed = _feed
    engine_cls._process_scanner_items = _process_scanner_items
    engine_cls._process_lex_tokens = _process_lex_tokens
    engine_cls._on_terminal = _on_terminal
    engine_cls._is_genuine_orphan_terminal = _is_genuine_orphan_terminal
    _DONE.add(key)
    return "armed"


def install_engine() -> str:
    """Port slot-aware conversion, orphan toggle, and token-id plumbing."""
    key = "engine"
    if key in _DONE:
        return "already installed"
    import vllm.parser.engine.parser_engine as pe

    logger = pe.logger

    def _convert_slot_args(self, slot, raw_args, partial):
        converter = self._arg_converter
        if converter is None:
            converter = self.parser_engine_config.arg_converter
        if converter is None:
            return raw_args
        return converter(raw_args, partial)

    def _compute_arg_delta(self, idx, raw_delta):
        converter = self._arg_converter
        if converter is None:
            return raw_delta

        if not self._stream_arg_deltas:
            return None

        structural = self._arg_structural_chars
        if structural is not None and structural.isdisjoint(raw_delta):
            return None

        slot = self._tool_slots[idx]
        try:
            current_json = self._convert_slot_args(slot, slot.args, True)
        except (json.JSONDecodeError, ValueError, TypeError):
            logger.debug("arg converter failed (streaming): %s", slot.args[:80])
            return None

        if not current_json:
            return None

        if slot.name:
            current_json = self._fix_arg_types(current_json, slot.name)

        prev = slot.streamed_json
        safe_json = self._safe_arg_prefix(current_json, slot.string_keys)

        if not safe_json or safe_json == prev:
            return None

        if prev:
            if not safe_json.startswith(prev):
                return None
            diff = safe_json[len(prev) :]
        else:
            diff = safe_json

        if diff:
            slot.streamed_json = safe_json
            return diff
        return None

    def _flush_arg_converter(self, idx):
        converter = self._arg_converter
        if converter is None:
            return None

        slot = self._tool_slots[idx]
        try:
            final_json = self._convert_slot_args(slot, slot.args, False)
        except (json.JSONDecodeError, ValueError, TypeError):
            logger.debug("arg converter failed (flush): %s", slot.args[:80])
            return None

        if final_json:
            final_json = self._fix_arg_types(final_json, slot.name)

        prev = slot.streamed_json
        if final_json and len(final_json) > len(prev):
            if prev and not final_json.startswith(prev):
                return None
            diff = final_json[len(prev) :]
            slot.streamed_json = final_json
            return diff
        return None

    def _build_extracted_result(self, *deltas):
        content_parts = []
        for delta in deltas:
            if delta is not None and delta.content:
                content_parts.append(delta.content)

        tool_calls = []
        for idx, slot in enumerate(self._tool_slots):
            if not slot.name and not slot.args:
                continue

            name = slot.name.strip()
            raw_body = slot.args

            if not name and raw_body.strip():
                name, args_json = self._extract_name_and_args(raw_body)
            elif raw_body.strip():
                converter = self._arg_converter
                if converter is not None:
                    try:
                        args_json = self._convert_slot_args(slot, raw_body, False)
                    except (json.JSONDecodeError, ValueError, TypeError):
                        logger.debug(
                            "arg converter failed (extract): %s", raw_body[:80]
                        )
                        args_json = self._extract_args_json(raw_body, name)
                else:
                    args_json = self._extract_args_json(raw_body, name)
            else:
                args_json = "{}"

            if self._accept_tool_name(name):
                self._ensure_tool_id(slot, name)
                args_json = self._fix_arg_types(args_json, name)
                tool_calls.append(
                    pe.ToolCall(
                        id=slot.id,
                        function=pe.FunctionCall(name=name, arguments=args_json),
                    )
                )

        content_str = "".join(content_parts)
        content = self._strip_content_whitespace(content_str, len(tool_calls) > 0)

        return pe.ExtractedToolCallInformation(
            tools_called=len(tool_calls) > 0,
            tool_calls=tool_calls,
            content=content,
        )

    def _check_skip_tool_parsing(self, request):
        tools = getattr(request, "tools", None)
        if tools:
            self._tools = tools
        tool_choice = getattr(request, "tool_choice", None)
        self._engine.orphan_tool_errors_enabled = (
            bool(tools) and tool_choice != "none"
        )
        if (
            not self.skip_tool_parsing
            and not self._suppress_tool_calls
            and tool_choice == "none"
            and tools
        ):
            self._suppress_tool_calls = True

    def extract_tool_calls_from_content(self, content, request, content_token_ids=()):
        self._check_skip_tool_parsing(request)
        _, parsed_content, tool_call_info = self._single_pass_parse(
            content,
            content_token_ids,
            initial_state=pe.ParserState.CONTENT,
        )
        if parsed_content is not None and tool_call_info.content is None:
            tool_call_info = pe.ExtractedToolCallInformation(
                tools_called=tool_call_info.tools_called,
                tool_calls=tool_call_info.tool_calls,
                content=parsed_content,
            )
        return tool_call_info

    def _reasoning_end_token_map(self):
        config = self.parser_engine_config
        end_terminals: dict[str, pe.ParserState] = {}
        for (state, terminal), transition in config.transitions.items():
            if state != pe.ParserState.REASONING:
                continue
            if pe.EventType.REASONING_END in transition.events:
                end_terminals.setdefault(terminal, transition.next_state)
            elif transition.next_state != pe.ParserState.REASONING:
                return {}
        token_ids: dict[int, str] = {}
        vocab = self.vocab
        for terminal, next_state in end_terminals.items():
            text = config.token_id_terminals.get(terminal)
            token_id = vocab.get(text) if text is not None else None
            if token_id is not None:
                token_ids[token_id] = terminal
            elif next_state == pe.ParserState.CONTENT:
                return {}
        return token_ids

    def find_reasoning_end(self, token_ids):
        end_token_ids = self._reasoning_end_token_map()
        if not end_token_ids:
            return None
        explicit = self._reasoning_end_token_id
        for offset, token_id in enumerate(token_ids):
            if token_id in end_token_ids:
                return ReasoningEnd(offset, token_id != explicit)
        return ReasoningEnd(len(token_ids), False)

    pe.ParserEngine._convert_slot_args = _convert_slot_args
    pe.ParserEngine._compute_arg_delta = _compute_arg_delta
    pe.ParserEngine._flush_arg_converter = _flush_arg_converter
    pe.ParserEngine._build_extracted_result = _build_extracted_result
    pe.ParserEngine._check_skip_tool_parsing = _check_skip_tool_parsing
    pe.ParserEngine.extract_tool_calls_from_content = extract_tool_calls_from_content
    pe.ParserEngine._reasoning_end_token_map = _reasoning_end_token_map
    pe.ParserEngine.find_reasoning_end = find_reasoning_end
    pe.ReasoningEnd = ReasoningEnd
    _DONE.add(key)
    return "armed"


def install_adapters() -> str:
    """Port adapter token-id plumbing and reasoning-end lookup."""
    key = "adapters"
    if key in _DONE:
        return "already installed"
    import vllm.parser.engine.adapters as ad

    def find_reasoning_end(self, token_ids):
        return self._parser_engine.find_reasoning_end(list(token_ids))

    def extract_tool_calls(self, model_output, request, model_output_token_ids=()):
        return self._parser_engine.extract_tool_calls_from_content(
            model_output, request, content_token_ids=model_output_token_ids
        )

    ad.ParserEngineReasoningAdapter.find_reasoning_end = find_reasoning_end
    ad.ParserEngineToolAdapter.extract_tool_calls = extract_tool_calls
    _DONE.add(key)
    return "armed"


def install_abstract() -> str:
    """Port content_token_ids through DelegatingParser non-streaming parsing."""
    key = "abstract"
    if key in _DONE:
        return "already installed"
    import vllm.parser.abstract_parser as ap

    DelegatingParser = ap.DelegatingParser

    def _extract_tool_calls(
        self,
        content,
        request,
        enable_auto_tools=False,
        content_token_ids=(),
    ):
        tool_parser = self._tool_parser
        if tool_parser is None:
            return [], content

        if request.tool_choice == "none":
            if self._engine_based:
                result = self.extract_tool_calls(content or "", request=request)
                return [], result.content
            return [], content

        supports_required_and_named = tool_parser.supports_required_and_named
        is_named_tool_choice = request.tool_choice and isinstance(
            request.tool_choice,
            (ap.ToolChoiceFunction, ap.ChatCompletionNamedToolChoiceParam),
        )
        is_required_tool_choice = request.tool_choice == "required"
        is_auto_tool_choice = enable_auto_tools and (
            request.tool_choice == "auto"
            or request.tool_choice is None
            or (
                not supports_required_and_named
                and (is_named_tool_choice or is_required_tool_choice)
            )
        )

        tool_calls = list[ap.FunctionCall]()
        if is_named_tool_choice and supports_required_and_named:
            if content is None or (isinstance(content, str) and not content.strip()):
                return [], None
            function_name = self._get_function_name(request)
            tool_calls.append(
                ap.FunctionCall(
                    id=self._make_tool_call_id(function_name),
                    name=function_name,
                    arguments=content,
                )
            )
            content = None
        elif is_required_tool_choice and supports_required_and_named:
            parsed_calls = []
            with ap.contextlib.suppress(ap.ValidationError):
                content = content or ""
                parsed_calls = ap.TypeAdapter(list[ap.FunctionDefinition]).validate_json(
                    content
                )
            for tc in parsed_calls:
                tool_calls.append(
                    ap.FunctionCall(
                        id=self._make_tool_call_id(tc.name),
                        name=tc.name,
                        arguments=json.dumps(tc.parameters, ensure_ascii=False),
                    )
                )
            content = None
        elif is_auto_tool_choice:
            tool_call_info = self.extract_tool_calls(
                content if content is not None else "",
                request=request,
                content_token_ids=content_token_ids,
            )
            if tool_call_info is not None and tool_call_info.tools_called:
                tool_calls.extend(
                    ap.FunctionCall(
                        id=tc.id,
                        name=tc.function.name,
                        arguments=tc.function.arguments,
                    )
                    for tc in tool_call_info.tool_calls
                )
                content = tool_call_info.content
                if content and content.strip() == "":
                    content = None
            else:
                if (is_required_tool_choice or is_named_tool_choice) and (
                    content is None
                    or (isinstance(content, str) and not content.strip())
                ):
                    return [], None
                if self._engine_based and tool_call_info is not None:
                    return None, tool_call_info.content or None
                return None, content

        return tool_calls, content

    def extract_tool_calls(self, model_output, request, content_token_ids=()):
        if self._tool_parser is None:
            return ap.ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )
        result = None
        is_tool_called = False
        try:
            if content_token_ids and getattr(
                self._tool_parser, "engine_based_streaming", False
            ):
                result = self._tool_parser.extract_tool_calls(
                    model_output,
                    request=request,
                    model_output_token_ids=content_token_ids,
                )
            else:
                result = self._tool_parser.extract_tool_calls(
                    model_output,
                    request=request,
                )
            is_tool_called = bool(result.tools_called)
        except Exception as e:
            is_tool_called = e
            raise
        finally:
            ap.record_tool_parser_invocation(
                is_tool_called=is_tool_called,
                is_streaming=False,
                request=request,
            )
        return result

    def parse(
        self,
        model_output,
        request,
        enable_auto_tools=False,
        model_output_token_ids=(),
    ):
        self._initialize_history_tool_call_cnt(request)
        reasoning, content = self.extract_reasoning(model_output, request)
        content_token_ids = model_output_token_ids
        find_end = getattr(self._reasoning_parser, "find_reasoning_end", None)
        if find_end is not None and model_output_token_ids:
            end = find_end(model_output_token_ids)
            if end is not None and end.offset < len(model_output_token_ids):
                start = end.offset if end.implicit else end.offset + 1
                content_token_ids = model_output_token_ids[start:]
        tool_calls, content = self._extract_tool_calls(
            content=content,
            request=request,
            enable_auto_tools=enable_auto_tools,
            content_token_ids=content_token_ids,
        )
        return reasoning, content, tool_calls

    DelegatingParser._extract_tool_calls = _extract_tool_calls
    DelegatingParser.extract_tool_calls = extract_tool_calls
    DelegatingParser.parse = parse
    _DONE.add(key)
    return "armed"


def install_v4() -> str:
    """Add V4 TOOL_BETWEEN absorb transitions and slot-aware conversion."""
    key = "v4"
    if key in _DONE:
        return "already installed"
    install_config()
    import vllm.parser.deepseek_v4 as dv4
    import vllm.parser.engine.parser_engine_config as cfg

    unwrap = dv4._unwrap_wrapper_args
    original = dv4.deepseek_v4_config

    @functools.cache
    def deepseek_v4_config(thinking: bool = False):
        config = original(thinking=thinking)
        transitions = dict(config.transitions)
        # Prerequisite V4 transitions already present at PR #73873's base
        # (324d14dd3d) but missing from the older e23-1214 parser. They make a
        # genuine invoke opener valid in CONTENT and keep TOOL_BETWEEN after a
        # wrapper closer so redundant genuine closers are absorbed, not 503'd.
        transitions[(cfg.ParserState.CONTENT, "INVOKE_PREFIX")] = cfg.Transition(
            cfg.ParserState.TOOL_NAME,
            (cfg.EventType.TOOL_CALL_START,),
        )
        transitions[(cfg.ParserState.TOOL_ARGS, "TOOL_END")] = cfg.Transition(
            cfg.ParserState.TOOL_BETWEEN,
            (cfg.EventType.TOOL_CALL_END,),
        )
        transitions[(cfg.ParserState.TOOL_BETWEEN, "TOOL_END")] = cfg.Transition(
            cfg.ParserState.TOOL_BETWEEN,
            (),
        )
        transitions[(cfg.ParserState.TOOL_BETWEEN, "TOOL_START")] = cfg.Transition(
            cfg.ParserState.TOOL_PREAMBLE,
            (),
        )
        for terminal in ("INVOKE_END", "PARAM_CLOSE"):
            transitions.setdefault(
                (cfg.ParserState.TOOL_BETWEEN, terminal),
                cfg.Transition(cfg.ParserState.TOOL_BETWEEN, ()),
            )
        return replace(config, transitions=transitions)

    def _convert_slot_args(self, slot, raw_args, partial):
        converter = self.parser_engine_config.arg_converter
        if converter is None:
            return raw_args
        result = converter(raw_args, partial)
        if not self._tools:
            return result
        name = (slot.name or "").strip() or None
        return unwrap(result, self._tools, name)

    dv4.deepseek_v4_config = deepseek_v4_config
    dv4.DeepSeekV4Parser.parser_config = staticmethod(deepseek_v4_config)
    dv4.DeepSeekV4Parser._convert_slot_args = _convert_slot_args
    _DONE.add(key)
    return "armed"


def install_v41() -> str:
    """Add wrapper variants and genuine-token orphan guard config."""
    key = "v41"
    if key in _DONE:
        return "already installed"
    install_v4()
    import vllm.parser.deepseek_v4 as dv4
    import vllm.parser.deepseek_v41 as dv41

    token_start = dv41.DSML_TOOL_START
    token_end = dv41.DSML_TOOL_END
    terminal_overrides = {
        "TOOL_START": token_start,
        "TOOL_END": token_end,
        "INVOKE_PREFIX": dv41.DSML_INVOKE_PREFIX,
        "INVOKE_END": dv41.DSML_INVOKE_END,
        "PARAM_START": dv41.DSML_PARAM_START,
        "PARAM_CLOSE": dv41.DSML_PARAM_CLOSE,
    }

    @functools.cache
    def deepseek_v41_config(thinking: bool = False):
        base = dv4.deepseek_v4_config(thinking=thinking)
        terminals = dict(base.terminals)
        terminals.update(
            {
                "TOOL_START": (token_start, *DSML_TOOL_START_VARIANTS),
                "TOOL_END": (token_end, *DSML_TOOL_END_VARIANTS),
                "INVOKE_PREFIX": dv41.DSML_INVOKE_PREFIX,
                "INVOKE_END": dv41.DSML_INVOKE_END,
                "PARAM_START": dv41.DSML_PARAM_START,
                "PARAM_CLOSE": dv41.DSML_PARAM_CLOSE,
            }
        )
        token_id_terminals = {
            name: terminal_overrides.get(name, value)
            for name, value in base.token_id_terminals.items()
        }
        config = replace(
            base,
            name="deepseek_v41",
            terminals=terminals,
            token_id_terminals=token_id_terminals,
            arg_converter=functools.partial(
                dv41._dsml_arg_converter,
                param_re=dv41._PARAM_RE,
                partial_param_re=dv41._PARTIAL_PARAM_RE,
            ),
        )
        object.__setattr__(config, "orphan_guard_token", DSML_ATOM)
        object.__setattr__(
            config,
            "absorb_reasoning_terminals",
            frozenset({"PARAM_CLOSE", "INVOKE_END", "TOOL_END"}),
        )
        object.__setattr__(
            config,
            "orphan_tool_error_terminals",
            frozenset({"PARAM_START", "PARAM_CLOSE", "INVOKE_END", "TOOL_END"}),
        )
        return config

    dv41.deepseek_v41_config = deepseek_v41_config
    dv41.DeepSeekV41Parser.parser_config = staticmethod(deepseek_v41_config)
    _DONE.add(key)
    return "armed"


def install_v32() -> str:
    """Port slot-aware conversion for the V3.2 DSML parser."""
    key = "v32"
    if key in _DONE:
        return "already installed"
    import vllm.parser.deepseek_v32 as dv32

    def _convert_slot_args(self, slot, raw_args, partial):
        result = dv32._dsml_arg_converter(raw_args, partial)
        if not self._tools:
            return result
        name = (slot.name or "").strip() or None
        return dv32._unwrap_wrapper_args(result, self._tools, name)

    dv32.DeepSeekV32Parser._convert_slot_args = _convert_slot_args
    _DONE.add(key)
    return "armed"


def _install_legacy_parser(module_name: str, class_name: str) -> str:
    key = module_name.rsplit(".", 1)[-1]
    if key in _DONE:
        return "already installed"
    import importlib

    mod = importlib.import_module(module_name)
    cls = getattr(mod, class_name)
    original = cls.extract_tool_calls

    def extract_tool_calls(self, model_output, request, model_output_token_ids=()):
        return original(self, model_output, request)

    cls.extract_tool_calls = extract_tool_calls
    _DONE.add(key)
    return "armed"


def install_k2() -> str:
    return _install_legacy_parser(
        "vllm.tool_parsers.k2_horizon_tool_parser", "K2HorizonToolParser"
    )


def install_minicpm5() -> str:
    return _install_legacy_parser(
        "vllm.tool_parsers.minicpm5xml_tool_parser", "MiniCPM5XMLToolParser"
    )


_PARTS = {
    "exceptions": install_exceptions,
    "lexer": install_lexer,
    "config": install_config,
    "streaming": install_streaming,
    "engine": install_engine,
    "adapters": install_adapters,
    "abstract": install_abstract,
    "v4": install_v4,
    "v41": install_v41,
    "v32": install_v32,
    "k2": install_k2,
    "minicpm5": install_minicpm5,
}

# Config hooks run before engine/v4/v41; mirror that order for direct installs.
_ORDER = (
    "exceptions",
    "lexer",
    "config",
    "streaming",
    "engine",
    "adapters",
    "abstract",
    "v4",
    "v41",
    "v32",
    "k2",
    "minicpm5",
)


def install_part(part: str) -> str:
    """Apply one module patch (called from sitecustomize _on_import hooks)."""
    fn = _PARTS.get(part)
    if fn is None:
        raise ValueError(f"unknown parser_toolcalls part: {part}")
    return fn()


def install() -> str:
    """Apply all parts whose modules are already imported."""
    applied = []
    for part in _ORDER:
        try:
            installed = install_part(part)
        except ImportError:
            continue
        applied.append(f"{part}={installed}")
    return ", ".join(applied) or "nothing imported"
