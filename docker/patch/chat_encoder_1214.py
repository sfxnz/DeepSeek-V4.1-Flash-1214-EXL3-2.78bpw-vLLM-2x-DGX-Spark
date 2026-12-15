"""DeepSeek-V4.1-Flash-1214 chat-encoder parity for the image's vLLM V4.1 tokenizer.

Extends the 1017 parity patch on vllm/tokenizers/deepseek_v41_encoding.py and
vllm/tokenizers/deepseek_v41.py with 1214's span-aware prompt tokenization
(encoding/encoding.py @ 8108c1f477ea07125394e8be834696f6f9b13cfe):

1. Template control tokens (BOS, EOS, <think>, </think>, <｜User｜>,
   <｜Assistant｜>, <｜System｜>, <｜latest_reminder｜>, task tokens, DSML
   markers, and validated IMAGE_PLACEHOLDERs) record their exact character
   spans in a `_Prompt(str)` subclass, and the eight grounding markers
   (<｜ref｜>, <｜/ref｜>, <｜box｜>, <｜/box｜>, <｜point｜>, <｜/point｜>,
   <｜polygon｜>, <｜/polygon｜>) are marked only inside assistant content.
2. `tokenize_prompt(prompt, tokenizer)` tokenizes each non-special span with
   a cached copy of the fast tokenizer backend whose `added_tokens` are
   cleared, so literal special-token spellings in user text and tool results
   encode as ordinary text while template control tokens keep their IDs.
3. Retains all 1017 prompt-rendering parity fixes (tool-result-only user turns
   do not open a new turn, structured content_blocks passthrough, pre-flatten
   placeholder validation, and 1017/1214 reasoning-effort budgets 50/75/100).

Source rewrites of the two vLLM files, applied at boot from sitecustomize
(required: an anchor miss is image drift and fails the boot under
DSV41_PATCH_STRICT=1). Idempotent.
"""

from __future__ import annotations

import sys
from pathlib import Path

MARK = "dsv41-chat-encoder-1214"
LOG_ENGAGED = "dsv41: chat encoder 1214 parity engaged"
LOG_DISARMED = "dsv41: chat encoder 1214 parity FAILED"
ENCODING_REL = "tokenizers/deepseek_v41_encoding.py"
TOKENIZER_REL = "tokenizers/deepseek_v41.py"

ENC_IMPORTS_OLD = """from typing import Any, Dict, List, Optional, Union
"""
ENC_IMPORTS_NEW = """import re  # dsv41-chat-encoder-1214
from functools import lru_cache
from string import Formatter
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union
"""

ENC_TOKENS_OLD = """bos_token: str = "<｜begin▁of▁sentence｜>"
eos_token: str = "<｜end▁of▁sentence｜>"
thinking_start_token: str = "<think>"
thinking_end_token: str = "</think>"
dsml_token: str = "｜DSML｜"

USER_SP_TOKEN = "<｜User｜>"
ASSISTANT_SP_TOKEN = "<｜Assistant｜>"
LATEST_REMINDER_SP_TOKEN = "<｜latest_reminder｜>"
IMAGE_PLACEHOLDER = "<｜deepseek_image｜>"

DS_TASK_SP_TOKENS = {
    "action": "<｜action｜>",
    "query": "<｜query｜>",
    "authority": "<｜authority｜>",
    "domain": "<｜domain｜>",
    "title": "<｜title｜>",
    "read_url": "<｜read_url｜>",
}
"""

ENC_TOKENS_NEW = '''class _Prompt(str):
    """Keep template control-token boundaries without changing the prompt text."""

    special_spans: Tuple[Tuple[int, int], ...]

    def __new__(
        cls,
        text: str,
        special_spans: Tuple[Tuple[int, int], ...] = (),
    ) -> "_Prompt":
        result = super().__new__(cls, text)
        result.special_spans = special_spans
        return result

    def __add__(self, other: str) -> "_Prompt":
        if not isinstance(other, str):
            return NotImplemented
        return _join_prompts([self, other])

    def __radd__(self, other: str) -> "_Prompt":
        if not isinstance(other, str):
            return NotImplemented
        return _join_prompts([other, self])


def _join_prompts(parts: Iterable[str], separator: str = "") -> _Prompt:
    texts: List[str] = []
    spans: List[Tuple[int, int]] = []
    offset = 0
    for part in parts:
        if texts:
            offset += len(separator)
        if isinstance(part, _Prompt):
            spans.extend((start + offset, end + offset) for start, end in part.special_spans)
        texts.append(part)
        offset += len(part)
    return _Prompt(separator.join(texts), tuple(spans))


def _special(text: str) -> _Prompt:
    return _Prompt(text, ((0, len(text)),) if text else ())


def _format_prompt(template: str, **values: object) -> _Prompt:
    parts: List[str] = []
    for literal, field, format_spec, conversion in Formatter().parse(template):
        parts.append(literal)
        if field is not None:
            assert not format_spec and conversion is None
            value = values[field]
            parts.append(value if isinstance(value, _Prompt) else format(value, ""))
    return _join_prompts(parts)


_GROUNDING_TOKENS = (
    "<｜/polygon｜>",
    "<｜polygon｜>",
    "<｜/point｜>",
    "<｜point｜>",
    "<｜/box｜>",
    "<｜box｜>",
    "<｜/ref｜>",
    "<｜ref｜>",
)
_GROUNDING_PATTERN = re.compile("|".join(re.escape(token) for token in _GROUNDING_TOKENS))


def _assistant_content(text: str) -> _Prompt:
    spans = list(text.special_spans) if isinstance(text, _Prompt) else []
    spans.extend(match.span() for match in _GROUNDING_PATTERN.finditer(text))
    return _Prompt(text, tuple(sorted(spans)))


def _mark_image_placeholders(text: str) -> Union[str, _Prompt]:
    if not text or IMAGE_PLACEHOLDER not in text:
        return text
    if isinstance(text, _Prompt):
        return text
    parts = text.split(IMAGE_PLACEHOLDER)
    joined: List[Union[str, _Prompt]] = []
    ph = _special(IMAGE_PLACEHOLDER)
    for idx, part in enumerate(parts):
        if idx > 0:
            joined.append(ph)
        if part:
            joined.append(part)
    return _join_prompts(joined)


@lru_cache(maxsize=2)
def _literal_tokenizer(backend: Any, _model_vocab_size: int, _added_token_count: int) -> Tuple[Any, Dict[str, int]]:
    data = json.loads(backend.to_str())
    special_ids = {token["content"]: token["id"] for token in data["added_tokens"]}
    data["added_tokens"] = []
    data["padding"] = None
    data["truncation"] = None
    return type(backend).from_str(json.dumps(data, ensure_ascii=False)), special_ids


def tokenize_prompt(prompt: str, tokenizer: Any) -> List[int]:
    """Tokenize an intact encode_messages() result with a fast tokenizer."""
    if not isinstance(prompt, _Prompt):
        raise TypeError("Use the intact prompt returned by encode_messages()")
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        raise TypeError("tokenize_prompt requires a Hugging Face fast tokenizer")
    plain, special_ids = _literal_tokenizer(
        backend,
        backend.get_vocab_size(with_added_tokens=False),
        len(backend.get_added_tokens_decoder()),
    )
    token_ids: List[int] = []
    cursor = 0
    for start, end in prompt.special_spans:
        if start > cursor:
            token_ids.extend(plain.encode(prompt[cursor:start], add_special_tokens=False).ids)
        token = prompt[start:end]
        if token not in special_ids:
            raise ValueError(f"Tokenizer does not define control token {token!r}")
        token_ids.append(special_ids[token])
        cursor = end
    if cursor < len(prompt):
        token_ids.extend(plain.encode(prompt[cursor:], add_special_tokens=False).ids)
    return token_ids


bos_token: _Prompt = _special("<｜begin▁of▁sentence｜>")
eos_token: _Prompt = _special("<｜end▁of▁sentence｜>")
thinking_start_token: _Prompt = _special("<think>")
thinking_end_token: _Prompt = _special("</think>")
dsml_token: str = "｜DSML｜"

USER_SP_TOKEN = _special("<｜User｜>")
ASSISTANT_SP_TOKEN = _special("<｜Assistant｜>")
LATEST_REMINDER_SP_TOKEN = _special("<｜latest_reminder｜>")
IMAGE_PLACEHOLDER = "<｜deepseek_image｜>"

DS_TASK_SP_TOKENS = {
    "action": _special("<｜action｜>"),
    "query": _special("<｜query｜>"),
    "authority": _special("<｜authority｜>"),
    "domain": _special("<｜domain｜>"),
    "title": _special("<｜title｜>"),
    "read_url": _special("<｜read_url｜>"),
}
'''

ENC_TOOL_OLD = """            tool_block = {
                "type": "tool_result",
                "tool_use_id": msg.get("tool_call_id", ""),
                "content": msg.get("content", ""),
            }
"""
ENC_TOOL_NEW = """            content = msg.get("content", "")  # dsv41-chat-encoder-1214
            if msg.get("content_blocks") and not isinstance(msg.get("content"), str):
                content = msg["content_blocks"]
            tool_block = {
                "type": "tool_result",
                "tool_use_id": msg.get("tool_call_id", ""),
                "content": content,
            }
"""

ENC_USER_OLD = """            if content_blocks is None:
                content_blocks = [{"type": "text", "text": msg.get("content", "")}]
"""
ENC_USER_NEW = """            if content_blocks is None:
                content = msg.get("content", "")  # dsv41-chat-encoder-1214
                content_blocks = (
                    content
                    if isinstance(content, list)
                    else [{"type": "text", "text": content}]
                )
"""

ENC_SYS_SP_OLD = 'SYSTEM_SP_TOKEN = "<｜System｜>"'
ENC_SYS_SP_NEW = 'SYSTEM_SP_TOKEN = _special("<｜System｜>")'

ENC_RENDER_TOOLS_OLD = """    return TOOLS_TEMPLATE.format(
        tool_schemas="\\n".join(tools_json),
        dsml_token=dsml_token,
        tc_block_name=tool_calls_block_name,
        tool_call_tag_name=tool_call_tag_name,
        tool_parameter_tag_name=tool_parameter_tag_name,
        thinking_start_token=thinking_start_token,
        thinking_end_token=thinking_end_token,
    )"""
ENC_RENDER_TOOLS_NEW = """    return _format_prompt(
        TOOLS_TEMPLATE,
        tool_schemas=_join_prompts(tools_json, "\\n"),
        dsml_token=_special(dsml_token),
        tc_block_name=tool_calls_block_name,
        tool_call_tag_name=tool_call_tag_name,
        tool_parameter_tag_name=tool_parameter_tag_name,
        thinking_start_token=thinking_start_token,
        thinking_end_token=thinking_end_token,
    )"""

ENC_DSML_ARGS_OLD = """        P_dsml_strs.append(
            p_dsml_template.format(
                dsml_token=dsml_token,
                tool_parameter_tag_name=tool_parameter_tag_name,
                key=k,
                is_str="true" if isinstance(v, str) else "false",
                value=v if isinstance(v, str) else to_json(v),
            )
        )

    return "\\n".join(P_dsml_strs)"""
ENC_DSML_ARGS_NEW = """        P_dsml_strs.append(
            _format_prompt(
                p_dsml_template,
                dsml_token=_special(dsml_token),
                tool_parameter_tag_name=tool_parameter_tag_name,
                key=_assistant_content(str(k)),
                is_str="true" if isinstance(v, str) else "false",
                value=_assistant_content(v if isinstance(v, str) else to_json(v)),
            )
        )
    return _join_prompts(P_dsml_strs, "\\n")"""

ENC_LAST_USER_OLD = """        if role in ["user", "developer"] or (role == "system" and idx > 0):
            last_user_index = idx
            break
    return last_user_index
"""
ENC_LAST_USER_NEW = """        if role in ["user", "developer"] or (role == "system" and idx > 0):
            # dsv41-chat-encoder-1214: a user message of tool results only is not a new turn
            content_blocks = messages[idx].get("content_blocks")
            if content_blocks and not any(
                block.get("type") in ("text", "image", "image_url")
                for block in content_blocks
            ):
                continue
            last_user_index = idx
            break
    return last_user_index
"""

ENC_RENDER_BODY_OLD = """    prompt = (
        SYSTEM_SP_TOKEN
        if index == 0 and (reasoning_effort_prompt or role == "system")
        else ""
    )
    prompt += reasoning_effort_prompt

    if role == "system":
        if index > 0:
            # Mid-conversation system message
            prompt += SYSTEM_SP_TOKEN
        prompt += system_msg_template.format(content=content or "")
        if tools:
            prompt += "\\n\\n" + render_tools(tools)
        if response_format:
            prompt += "\\n\\n" + response_format_template.format(
                schema=to_json(response_format)
            )

    elif role == "developer":
        assert content, f"Invalid message for role `{role}`: {msg}"

        content_developer = USER_SP_TOKEN
        content_developer += content

        if tools:
            content_developer += "\\n\\n" + render_tools(tools)
        if response_format:
            content_developer += "\\n\\n" + response_format_template.format(
                schema=to_json(response_format)
            )

        prompt += user_msg_template.format(content=content_developer)

    elif role == "user":
        prompt += USER_SP_TOKEN

        # Handle content blocks (tool results mixed with text)
        content_blocks = msg.get("content_blocks")
        if content_blocks:
            parts = []
            for block in content_blocks:
                block_type = block.get("type")
                if block_type == "text":
                    parts.append(block.get("text", ""))
                elif block_type == "tool_result":
                    tool_content = block.get("content", "")
                    if isinstance(tool_content, list):
                        text_parts = []
                        for b in tool_content:
                            if b.get("type") == "text":
                                text_parts.append(b.get("text", ""))
                            else:
                                text_parts.append(f"[Unsupported {b.get('type')}]")
                        tool_content = "\\n\\n".join(text_parts)
                    parts.append(tool_output_template.format(content=tool_content))
                else:
                    parts.append(f"[Unsupported {block_type}]")
            prompt += "\\n\\n".join(parts)
        else:
            prompt += content or ""

    elif role == "latest_reminder":
        prompt += LATEST_REMINDER_SP_TOKEN + latest_reminder_msg_template.format(
            content=content
        )

    elif role == "tool":
        raise NotImplementedError(
            "deepseek_v41 merges tool messages into user; please preprocess with merge_tool_messages()"
        )

    elif role == "assistant":
        thinking_part = ""
        tc_content = ""

        if tool_calls:
            tc_list = [
                tool_call_template.format(
                    dsml_token=dsml_token,
                    tool_call_tag_name=tool_call_tag_name,
                    name=tc.get("name"),
                    arguments=encode_arguments_to_dsml(tc),
                )
                for tc in tool_calls
            ]
            tc_content += "\\n\\n" + tool_calls_template.format(
                dsml_token=dsml_token,
                tool_calls="\\n".join(tc_list),
                tc_block_name=tool_calls_block_name,
            )

        summary_content = content or ""
        rc = reasoning_content or ""

        # Check if previous message has a task - if so, this is a task output (no thinking)
        prev_has_task = index - 1 >= 0 and messages[index - 1].get("task") is not None

        if thinking_mode == "thinking" and not prev_has_task:
            if not drop_thinking or index > last_user_idx:
                thinking_part = (
                    thinking_template.format(reasoning_content=rc) + thinking_end_token
                )
            else:
                thinking_part = ""

        if wo_eos:
            prompt += assistant_msg_wo_eos_template.format(
                reasoning=thinking_part,
                content=summary_content,
                tool_calls=tc_content,
            )
        else:
            prompt += assistant_msg_template.format(
                reasoning=thinking_part,
                content=summary_content,
                tool_calls=tc_content,
            )"""

ENC_RENDER_BODY_NEW = """    prompt = (
        SYSTEM_SP_TOKEN
        if index == 0 and (reasoning_effort_prompt or role == "system")
        else _Prompt("")
    )
    prompt += reasoning_effort_prompt

    if role == "system":
        if index > 0:
            # Mid-conversation system message
            prompt += SYSTEM_SP_TOKEN
        prompt += _format_prompt(system_msg_template, content=_mark_image_placeholders(content or ""))
        if tools:
            prompt += "\\n\\n" + render_tools(tools)
        if response_format:
            prompt += "\\n\\n" + _format_prompt(
                response_format_template,
                schema=to_json(response_format),
            )

    elif role == "developer":
        assert content, f"Invalid message for role `{role}`: {msg}"

        content_developer = USER_SP_TOKEN
        content_developer += _mark_image_placeholders(content)

        if tools:
            content_developer += "\\n\\n" + render_tools(tools)
        if response_format:
            content_developer += "\\n\\n" + _format_prompt(
                response_format_template,
                schema=to_json(response_format),
            )

        prompt += _format_prompt(user_msg_template, content=content_developer)

    elif role == "user":
        prompt += USER_SP_TOKEN

        # Handle content blocks (tool results mixed with text)
        content_blocks = msg.get("content_blocks")
        if content_blocks:
            parts = []
            for block in content_blocks:
                block_type = block.get("type")
                if block_type == "text":
                    parts.append(_mark_image_placeholders(block.get("text", "")))
                elif block_type == "tool_result":
                    tool_content = block.get("content", "")
                    if isinstance(tool_content, list):
                        text_parts = []
                        for b in tool_content:
                            if b.get("type") == "text":
                                text_parts.append(_mark_image_placeholders(b.get("text", "")))
                            else:
                                text_parts.append(f"[Unsupported {b.get('type')}]")
                        tool_content = _join_prompts(text_parts, "\\n\\n")
                    else:
                        tool_content = _mark_image_placeholders(tool_content)
                    parts.append(_format_prompt(tool_output_template, content=tool_content))
                else:
                    parts.append(f"[Unsupported {block_type}]")
            prompt += _join_prompts(parts, "\\n\\n")
        else:
            prompt += _mark_image_placeholders(content or "")

    elif role == "latest_reminder":
        prompt += LATEST_REMINDER_SP_TOKEN + _format_prompt(
            latest_reminder_msg_template, content=_mark_image_placeholders(content)
        )

    elif role == "tool":
        raise NotImplementedError(
            "deepseek_v41 merges tool messages into user; please preprocess with merge_tool_messages()"
        )

    elif role == "assistant":
        thinking_part = ""
        tc_content = ""

        if tool_calls:
            tc_list = [
                _format_prompt(
                    tool_call_template,
                    dsml_token=_special(dsml_token),
                    tool_call_tag_name=tool_call_tag_name,
                    name=_assistant_content(str(tc.get("name"))),
                    arguments=encode_arguments_to_dsml(tc),
                )
                for tc in tool_calls
            ]
            tc_content += "\\n\\n" + _format_prompt(
                tool_calls_template,
                dsml_token=_special(dsml_token),
                tool_calls=_join_prompts(tc_list, "\\n"),
                tc_block_name=tool_calls_block_name,
            )

        summary_content = _assistant_content(content or "")
        rc = _assistant_content(reasoning_content or "")

        # Check if previous message has a task - if so, this is a task output (no thinking)
        prev_has_task = index - 1 >= 0 and messages[index - 1].get("task") is not None

        if thinking_mode == "thinking" and not prev_has_task:
            if not drop_thinking or index > last_user_idx:
                thinking_part = (
                    _format_prompt(thinking_template, reasoning_content=rc) + thinking_end_token
                )
            else:
                thinking_part = ""

        if wo_eos:
            prompt += _format_prompt(
                assistant_msg_wo_eos_template,
                reasoning=thinking_part,
                content=summary_content,
                tool_calls=tc_content,
            )
        else:
            prompt += _format_prompt(
                assistant_msg_wo_eos_template,
                reasoning=thinking_part,
                content=summary_content,
                tool_calls=tc_content,
            ) + eos_token"""

ENC_ENCODE_OLD = """    context = context if context else []

    # Preprocess: merge tool messages and sort tool results
    messages = merge_tool_messages(messages)
    messages = sort_tool_results_by_call_order(context + messages)[len(context) :]
    if context:
        context = merge_tool_messages(context)
        context = sort_tool_results_by_call_order(context)

    full_messages = context + messages

    prompt = bos_token if add_default_bos_token and len(context) == 0 else ""
"""
ENC_ENCODE_NEW = """    # dsv41-chat-encoder-1214: merge context and messages, then sort tool results over both.
    context = merge_tool_messages(context or [])
    messages = merge_tool_messages(messages)
    messages = sort_tool_results_by_call_order(context + messages)[len(context) :]

    full_messages = context + messages

    prompt = bos_token if add_default_bos_token and len(context) == 0 else _Prompt("")
"""

ENC_EFFORT_OLD = """REASONING_EFFORT_MAPPINGS: Dict[str, int] = {
    "low": 25,
    "high": 50,
    "xhigh": 75,
    "max": 100,
}
"""
ENC_EFFORT_NEW = """REASONING_EFFORT_MAPPINGS: Dict[str, int] = {  # dsv41-chat-encoder-1214: 1214 reference budgets
    "low": 50,
    "high": 75,
    "max": 100,
}
"""

ENC_VALIDATE_ANCHOR = "def merge_tool_messages("
ENC_VALIDATE_NEW = '''def _validate_no_image_sp_tokens(msg: Dict[str, Any]) -> None:
    """dsv41-chat-encoder-1214: reject literal image placeholder tokens in request text."""
    content = msg.get("content")
    texts = [content] if isinstance(content, str) else []
    if isinstance(content, list):
        texts += [
            block.get("text") or ""
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
    if any(IMAGE_PLACEHOLDER in text for text in texts):
        raise ValueError(
            f"Message content contains image special token '{IMAGE_PLACEHOLDER}'. "
            "Images should be provided as image content blocks."
        )
    reasoning_content = msg.get("reasoning_content")
    if isinstance(reasoning_content, str) and IMAGE_PLACEHOLDER in reasoning_content:
        raise ValueError(
            f"reasoning_content contains image special token '{IMAGE_PLACEHOLDER}'"
        )


'''

TOK_IMPORT_OLD = """from .deepseek_v41_encoding import (
    IMAGE_PLACEHOLDER,
    REASONING_EFFORT_MAPPINGS,
    encode_messages,
)
"""
TOK_IMPORT_NEW = """from .deepseek_v41_encoding import (
    IMAGE_PLACEHOLDER,
    REASONING_EFFORT_MAPPINGS,
    _validate_no_image_sp_tokens,  # dsv41-chat-encoder-1214
    encode_messages,
    tokenize_prompt,  # dsv41-chat-encoder-1214
)
"""

TOK_NORMALIZE_OLD = """        if "reasoning" in message:
            message["reasoning_content"] = message["reasoning"]
        content = message.get("content")
"""
TOK_NORMALIZE_NEW = """        if "reasoning" in message:
            message["reasoning_content"] = message["reasoning"]
        _validate_no_image_sp_tokens(message)  # dsv41-chat-encoder-1214
        content = message.get("content")
"""

TOK_EFFORT_MSG_OLD = '"DeepSeek V4.1 reasoning_effort must be low, high, xhigh, max, "'
TOK_EFFORT_MSG_NEW = '"DeepSeek V4.1 reasoning_effort must be low, high, max, "  # dsv41-chat-encoder-1214'

TOK_TOKENIZE_OLD = """            if kwargs.get("tokenize", True):
                tokenizer_kwargs = {
                    key: kwargs[key]
                    for key in ("truncation", "max_length")
                    if key in kwargs
                }
                return self.encode(prompt, add_special_tokens=False, **tokenizer_kwargs)
            return prompt"""
TOK_TOKENIZE_NEW = """            if kwargs.get("tokenize", True):
                if getattr(self, "backend_tokenizer", None) is not None:
                    ids = tokenize_prompt(prompt, self)
                    if kwargs.get("truncation") and kwargs.get("max_length") is not None:
                        ids = ids[: kwargs["max_length"]]
                    return ids
                tokenizer_kwargs = {
                    key: kwargs[key]
                    for key in ("truncation", "max_length")
                    if key in kwargs
                }
                return self.encode(prompt, add_special_tokens=False, **tokenizer_kwargs)
            return prompt"""


def _sub(src: str, old: str, new: str, label: str) -> str:
    if src.count(old) != 1:
        raise ValueError(f"{MARK}: {label}: expected 1 match, found {src.count(old)}")
    return src.replace(old, new, 1)


def patch_encoding_source(src: str) -> str:
    """vllm/tokenizers/deepseek_v41_encoding.py -> 1214 parity. Idempotent."""
    if MARK in src:
        return src
    if "dsv41-chat-encoder-1017" in src:
        # Reverse 1017-only markers when layered on top of e22-perf7
        from chat_encoder_1017 import (
            ENC_TOOL_OLD as _T1017_OLD, ENC_TOOL_NEW as _T1017_NEW,
            ENC_USER_OLD as _U1017_OLD, ENC_USER_NEW as _U1017_NEW,
            ENC_LAST_USER_OLD as _L1017_OLD, ENC_LAST_USER_NEW as _L1017_NEW,
            ENC_ENCODE_OLD as _E1017_OLD, ENC_ENCODE_NEW as _E1017_NEW,
            ENC_EFFORT_OLD as _F1017_OLD, ENC_EFFORT_NEW as _F1017_NEW,
            ENC_VALIDATE_NEW as _V1017_NEW,
        )
        for o, n in (
            (_V1017_NEW, ""),
            (_F1017_NEW, _F1017_OLD),
            (_E1017_NEW, _E1017_OLD),
            (_L1017_NEW, _L1017_OLD),
            (_U1017_NEW, _U1017_OLD),
            (_T1017_NEW, _T1017_OLD),
        ):
            src = src.replace(o, n, 1)
    src = _sub(src, ENC_IMPORTS_OLD, ENC_IMPORTS_NEW, "encoding imports")
    src = _sub(src, ENC_TOKENS_OLD, ENC_TOKENS_NEW, "special tokens and _Prompt")
    src = _sub(src, ENC_TOOL_OLD, ENC_TOOL_NEW, "merge_tool_messages tool content")
    src = _sub(src, ENC_USER_OLD, ENC_USER_NEW, "merge_tool_messages user content")
    src = _sub(src, ENC_SYS_SP_OLD, ENC_SYS_SP_NEW, "SYSTEM_SP_TOKEN")
    src = _sub(src, ENC_RENDER_TOOLS_OLD, ENC_RENDER_TOOLS_NEW, "render_tools")
    src = _sub(src, ENC_DSML_ARGS_OLD, ENC_DSML_ARGS_NEW, "encode_arguments_to_dsml")
    src = _sub(src, ENC_LAST_USER_OLD, ENC_LAST_USER_NEW, "find_last_user_index")
    src = _sub(src, ENC_RENDER_BODY_OLD, ENC_RENDER_BODY_NEW, "render_message body")
    src = _sub(src, ENC_ENCODE_OLD, ENC_ENCODE_NEW, "encode_messages preprocessing")
    src = _sub(src, ENC_EFFORT_OLD, ENC_EFFORT_NEW, "reasoning effort budgets")
    src = _sub(src, ENC_VALIDATE_ANCHOR, ENC_VALIDATE_NEW + ENC_VALIDATE_ANCHOR, "placeholder validator")
    return src


def patch_tokenizer_source(src: str) -> str:
    """vllm/tokenizers/deepseek_v41.py -> validate request text and span-tokenize. Idempotent."""
    if MARK in src:
        return src
    if "dsv41-chat-encoder-1017" in src:
        from chat_encoder_1017 import (
            TOK_IMPORT_OLD as _TI1017_OLD, TOK_IMPORT_NEW as _TI1017_NEW,
            TOK_NORMALIZE_OLD as _TN1017_OLD, TOK_NORMALIZE_NEW as _TN1017_NEW,
            TOK_EFFORT_MSG_OLD as _TE1017_OLD, TOK_EFFORT_MSG_NEW as _TE1017_NEW,
        )
        for o, n in (
            (_TE1017_NEW, _TE1017_OLD),
            (_TN1017_NEW, _TN1017_OLD),
            (_TI1017_NEW, _TI1017_OLD),
        ):
            src = src.replace(o, n, 1)
    src = _sub(src, TOK_IMPORT_OLD, TOK_IMPORT_NEW, "encoder import")
    src = _sub(src, TOK_NORMALIZE_OLD, TOK_NORMALIZE_NEW, "_normalize_messages validation")
    src = _sub(src, TOK_EFFORT_MSG_OLD, TOK_EFFORT_MSG_NEW, "effort error message")
    src = _sub(src, TOK_TOKENIZE_OLD, TOK_TOKENIZE_NEW, "apply_chat_template span tokenization")
    return src


def install(vllm_root, rewrite) -> str:
    """Apply both rewrites with sitecustomize's `rewrite(path, fn)`; print the engagement line."""
    root = Path(vllm_root)
    try:
        done = [rewrite(root / ENCODING_REL, patch_encoding_source),
                rewrite(root / TOKENIZER_REL, patch_tokenizer_source)]
    except BaseException as exc:
        print(f"dsv41: chat encoder 1214 parity FAILED: {exc!r}", file=sys.stderr, flush=True)
        raise
    print(f"dsv41: chat encoder 1214 parity engaged (encoding {done[0]}, tokenizer {done[1]})",
          file=sys.stderr, flush=True)
    return f"encoding {done[0]}, tokenizer {done[1]}"
