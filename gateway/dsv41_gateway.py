#!/usr/bin/env python3
"""DeepSeek API front end for the dsv41 serve: deepseek-recipe over vLLM's token-in/token-out endpoint.

DeepSeek publishes the library its API front end is built on (deepseek-recipe 0.2.0, MIT). This server
runs it on the head node in front of vLLM:

  POST /v1/chat/completions, /v1/messages, /v1/responses
    1. <Protocol>Request(body).convert(): the API's validation, thinking switch (`thinking:{type}`,
       effort aliases minimal..max), sampling policy, stop sequences and output constraint. The serve's
       default stays thinking off (ConversionOptions(default_thinking_mode=False)).
    2. DeepseekV41Encoding renders the V4.1 prompt and encodes it with the pack's tokenizer.json; only
       the template's special-token ranges encode as special tokens, so a spelling like <｜User｜> in
       request text stays plain text (docs/tokenizer.md). The pack spells id 129264 <｜deepseek_image｜>,
       hence SpecialTokens(image=...).
    3. Images keep vLLM's pixel pipeline. Only explicit low detail sends the resolver's resized bytes,
       since the token endpoint does not carry the detail flag. Restore any lost EXIF orientation
       after the pinned resize. Other detail levels keep their original bytes.
       Data URLs follow the order of the prompt's placeholders. URL images are fetched here
       within the API's count and byte limits (DSV41_GATEWAY_BLOCK_PRIVATE_URLS=1 refuses loopback,
       private, link-local, multicast and reserved addresses, redirects included, and refuses any request
       bound for vLLM that names an http(s) media URL). The 1214 layout computes the token count from
       the forwarded bytes. The legacy layout preserves the API estimate and one extra token per image.
    4. The token IDs stream from vLLM's /inference/v1/generate (VLLM_ENABLE_SCALE_OUT_ENDPOINTS=1) with
       the API's temperature, top_p, max_tokens, seed and logprobs, the structured outputs of
       constraints.py, and the vLLM sampling extras of PASS_THROUGH. Each token-ID delta feeds the API's
       StreamProcessor (one InferenceChunk.tokens per vLLM delta; the EOS id of a stop is not pushed,
       inference.rs) and the protocol's chunk generator: the response body or SSE stream is the API's
       (header x-dsv41-gateway: api). Prefix-cache hits arrive in vLLM's final usage chunk and are
       written into the final usage.
  Stop strings are not sent to vLLM, which would also match them in reasoning and tool markup: the
  processor matches them in answer content only, and the gateway closes the upstream stream when the
  processor finishes, or when the client goes away, so vLLM aborts the request. vLLM answers 200 and
  reports an engine-side rejection (grammar, logprobs or context limit) as its first stream event, so a
  response starts with vLLM's first event: such a rejection is an HTTP error in the API's shape, and a
  stream's headers arrive with the first token (vLLM's own endpoints send headers at once).

Requests the API rejects, requests with vLLM-only fields that change the prompt, the grammar or the
output (FALLBACK_FIELDS), and grammars constraints.py cannot gate, go to vLLM unchanged (header
x-dsv41-gateway: fallback, one log line with the reason). On Chat, vLLM's chat_template_kwargs thinking
switches and max_completion_tokens map onto the DeepSeek fields with today's meaning (shim_chat).
DSV41_GATEWAY_STRICT=1 returns the API's error instead of falling back. GET /health is 200 only while vLLM's /health is; POST
/dsv41/render/{chat,messages,responses} returns what would be sent, without generating. Every other
route is proxied to vLLM as is (raw path, query, headers, body), except vLLM's scale-out routes, which
serve the gateway only (404).

Text conversion needs deepseek_recipe only. The image path uses the serve image's Pillow
for 1214 dimensions and low-detail EXIF orientation. The HTTP layer imports starlette, httpx and
uvicorn at server startup.
Run with the image's sitecustomize masked to avoid importing vLLM and torch at interpreter start.

    python3 dsv41_gateway.py --host 0.0.0.0 --port 8000 --tokenizer <pack>/tokenizer.json \\
        --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1214 --vision-no-pad 1
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import concurrent.futures
import contextlib
import ipaddress
import json
import math
import os
import re
import sys
import threading
import time
import urllib.parse
import uuid

import deepseek_recipe as d

from constraints import FALLBACK, structured_outputs_for
from tool_calls import MalformedToolCall, ToolArguments, ToolGuard, tool_vocabulary

ENV_UPSTREAM = "DSV41_GATEWAY_UPSTREAM"
ENV_STRICT = "DSV41_GATEWAY_STRICT"
ENV_TOKEN_WORKERS = "DSV41_GATEWAY_TOKEN_WORKERS"
ENV_BLOCK_PRIVATE_URLS = "DSV41_GATEWAY_BLOCK_PRIVATE_URLS"
ENV_MAX_MODEL_LEN = "DSV41_GATEWAY_MAX_MODEL_LEN"
DEFAULT_UPSTREAM = "http://127.0.0.1:8001"
DEFAULT_MAX_MODEL_LEN = 500_000  # run.sh MAX_MODEL_LEN

# Startup marker (engagement audit with API_GATEWAY=1): LOG_ENGAGED <version> upstream=<url> model=<name>
LOG_ENGAGED = "dsv41-gateway: engaged deepseek-recipe"

PACK_IMAGE_TOKEN = "<｜deepseek_image｜>"
MODEL_NAMES = ("DeepSeek-V4.1-Flash", "DeepSeek-V4.1-Flash-1017", "DeepSeek-V4.1-Flash-1214")  # plus the served name
GENERATE = "/inference/v1/generate"
ROUTES = {"/v1/chat/completions": "chat", "/v1/messages": "messages", "/v1/responses": "responses"}
PROTOCOLS = {
    "chat": (d.ChatCompletionRequest, d.ChatCompletionResponse),
    "messages": (d.MessagesRequest, d.MessagesResponse),
    "responses": (d.ResponsesRequest, d.ResponsesResponse),
}
ID_PREFIX = {"chat": "chatcmpl-", "messages": "msg_", "responses": "resp_"}
FINISH = {"stop": d.InferenceFinishReason.Stop, "length": d.InferenceFinishReason.Length}

# Request fields vLLM honours and the API path would drop (they change the prompt, the grammar, the
# sampling, the output or the conversation state), each with the value that changes nothing (absent or null
# is the same). Any other value goes to vLLM unchanged.
FALLBACK_FIELDS = {
    "previous_response_id": None,  # Responses state (vLLM answers 404 without its store)
    "conversation": None,
    "logit_bias": None,
    "thinking_token_budget": None,
    "include_reasoning": True,
    "add_special_tokens": False,
    "repetition_detection": None,
    "logprob_token_ids": None,
    "return_token_offsets": False,
    "return_prompt_text": False,
    "return_assistant_tokens_mask": False,
    "use_beam_search": False,
    "length_penalty": 1.0,
    "cache_salt": None,
    "continue_final_message": False,
    "add_generation_prompt": True,
    "chat_template": None,
    "documents": None,
    "structured_outputs": None,
    "guided_json": None,
    "guided_regex": None,
    "guided_choice": None,
    "guided_grammar": None,
    "guided_decoding_backend": None,
    "prompt_logprobs": None,
    "echo": False,
    "vllm_xargs": None,
    "mm_processor_kwargs": None,
    "media_io_kwargs": None,
    "return_token_ids": False,
    "return_tokens_as_token_ids": False,
    "logits_processors": None,
    "bad_words": [],
    "allowed_token_ids": None,
    "truncate_prompt_tokens": None,
    "stop_token_ids": [],
    "skip_special_tokens": True,
    "include_stop_str_in_output": False,
    "spaces_between_special_tokens": True,
}
# vLLM sampling extras the API does not take: passed through as today (they do not touch the prompt).
PASS_THROUGH = ("top_k", "min_p", "repetition_penalty", "presence_penalty", "frequency_penalty", "min_tokens",
                "ignore_eos", "seed")
CTK_SWITCHES = ("thinking", "enable_thinking")
# The API's image limits (deepseek-recipe-image ImageLimits), checked before images are fetched or decoded.
MAX_IMAGES, MAX_IMAGE_BYTES_TOTAL = 600, 64 << 20
# Image work (fetch, decode, preprocess) runs one request at a time on its own thread: the API's resolver
# decodes a request's images 8 at a time at full size (up to ~1.7 GiB), and requests waiting for it wait in
# asyncio, not in the default executor that converts and encodes every request.
IMAGE_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="dsv41-images")
# Content parts that name media vLLM fetches, and the keys of their URLs.
MEDIA_PARTS = ("image_url", "input_image", "image", "video_url", "audio_url", "input_file", "file", "document")
URL_KEYS = ("url", "image_url", "file_url", "video_url", "audio_url")


class Fallback(Exception):
    """Send the original request to vLLM; args[0] is the reason."""


class ApiError(Exception):
    """Answer with the API's error: status and body."""

    def __init__(self, status: int, body: dict):
        super().__init__(status, body)
        self.status, self.body = status, body


def error_body(message: str, kind: str = "invalid_request_error") -> dict:
    """The API's error shape, the same for every protocol (error_response.rs)."""
    return {"error": {"message": message, "type": kind, "param": None, "code": kind}}


def upstream_error(status: int, payload) -> ApiError:
    """vLLM's error (an HTTP error body, or an error event of its token stream with the HTTP status in
    error.code) in the API's shape: a 4xx is a 400 invalid_request_error, anything else keeps vLLM's
    status as an internal_error."""
    err = payload.get("error") if isinstance(payload, dict) else None
    message = err.get("message") if isinstance(err, dict) and err.get("message") else str(payload)[:2000]
    if 400 <= status < 500:
        return ApiError(400, error_body(message))
    return ApiError(max(status, 500), error_body(message, "internal_error"))


def log(msg: str) -> None:
    """One stderr line; URLs lose their userinfo, query and fragment (credentials, presigned signatures)."""
    msg = re.sub(r"(?i)\b(https?://)(?:[^\s/?#@]*@)?([^\s?#]*)(?:[?#]\S*)?", r"\1\2", msg)
    print("dsv41-gateway: " + msg, file=sys.stderr, flush=True)


def error_kind(message: str) -> str:
    """An error message's leading field path and class, without the request values it may quote."""
    m = re.match(r"([.\w\[\]]+:\s*)?([^:,(\"'`]*)", message)
    return ((m.group(1) or "") + m.group(2)).strip()


def fallback_reason(body: dict) -> str | None:
    for key, noop in FALLBACK_FIELDS.items():
        if body.get(key) not in (None, "", [], {}, noop):  # empty values count as absent
            return f"vLLM field {key}"
    return None


def shim_chat(body: dict) -> str | None:
    """Chat fields vLLM honours today, mapped onto the DeepSeek ones so such requests keep working.
    Returns a fallback reason for chat_template_kwargs the map does not cover.

    max_completion_tokens is the max_tokens of a request without one. chat_template_kwargs carrying
    only thinking, enable_thinking and a string reasoning_effort are dropped after mapping. Without a
    top-level thinking or reasoning_effort, thinking is on only for a true switch (vLLM ORs the two;
    the serve's default kwargs keep it off) and off for effort "none", as in vLLM; the kwargs' effort
    fills a missing reasoning_effort. Top-level thinking and reasoning_effort keep the API's semantics."""
    if body.get("max_tokens") is None and body.get("max_completion_tokens") is not None:
        body["max_tokens"] = body["max_completion_tokens"]
    ctk = body.pop("chat_template_kwargs", None)
    if not ctk:
        return None
    effort = ctk.get("reasoning_effort") if isinstance(ctk, dict) else None
    if (not isinstance(ctk, dict) or set(ctk) - {*CTK_SWITCHES, "reasoning_effort"}
            or any(not isinstance(ctk[k], bool) for k in CTK_SWITCHES if k in ctk)
            or not isinstance(effort, (str, type(None)))):
        return f"chat_template_kwargs {sorted(ctk) if isinstance(ctk, dict) else type(ctk).__name__}"
    if body.get("thinking") is None and body.get("reasoning_effort") is None:
        on = any(ctk.get(k) for k in CTK_SWITCHES) and effort != "none"
        body["thinking"] = {"type": "enabled" if on else "disabled"}
    if effort is not None and body.get("reasoning_effort") is None:
        body["reasoning_effort"] = effort
    return None


def remote_media(node, part: bool = False) -> bool:
    """Whether a request names an http(s) URL in a media content part (an image, video, audio or file part
    of its messages or input): vLLM fetches those itself when it serves the request. Metadata, schemas
    and tool declarations hold no media parts."""
    if isinstance(node, dict):
        part = part or node.get("type") in MEDIA_PARTS
        return any(part and k in URL_KEYS and isinstance(v, str) and v[:8].lower().startswith(("http://", "https://"))
                   or remote_media(v, part) for k, v in node.items())
    return isinstance(node, list) and any(remote_media(v, part) for v in node)


def internal_route(path: str) -> bool:
    """vLLM's scale-out routes (token-in generation, render, derender): for the gateway, not the public."""
    return path.startswith("/inference/") or path.rstrip("/").endswith(("/render", "/derender"))


def public_address(host: str, address: str) -> bool:
    """Destination filter for image fetches (DSV41_GATEWAY_BLOCK_PRIVATE_URLS=1)."""
    ip = ipaddress.ip_address(address)
    ip = getattr(ip, "ipv4_mapped", None) or ip
    return ip.is_global and not (ip.is_multicast or ip.is_reserved)


def data_url_bytes(url: str) -> bytes:
    """The bytes of a data URL: base64 (whitespace and missing padding tolerated, as the API does) or
    percent-encoded. vLLM decodes strict base64 only, so the gateway re-encodes."""
    head, _, data = url.partition(",")
    # The resolver strips URL fragments and unescapes before base64 decoding.
    payload = urllib.parse.unquote_to_bytes(data.partition("#")[0])
    if head.rpartition(";")[2].strip().lower() == "base64":
        payload = payload.translate(None, b" \r\n\t\f")
        return base64.b64decode(payload + b"=" * (-len(payload) % 4))
    return payload


def _grid_tokens_1214(width: int, height: int) -> int:
    """DeepSeek 1214's patch grid, including the newline per row and both delimiters.

    See DeepSeek's MIT reference inference/image_processor.py at 8108c1f4.
    The decoder sees groups of 3x3 patches of 14x14 pixels. Exact rounding
    matters both when lifting tiny inputs and when fitting oversized ones.
    """
    minimum, patch, downsample, budget = 295936, 14, 3, 1024
    if width * height < minimum:
        scale = (minimum / (width * height)) ** 0.5
        width, height = int(width * scale), int(height * scale)
    cell = patch * downsample
    rows, cols = (height + cell - 1) // cell, (width + cell - 1) // cell
    count = 2 + rows * (cols + 1)
    if count <= budget:
        return count

    # Solve rows * (cols + 1) = budget - 2 at the source aspect ratio.
    # On this path the checkpoint floors to full patches before grouping.
    aspect = height / width
    limit = math.sqrt((budget - 2) / aspect + 0.25) - 0.5
    rows, cols = int(limit * aspect), int(limit)
    if rows == 0 or cols == 0:
        return budget  # single row (1 x 1021) or column (511 x 1)
    scale = min(cols * cell / width, rows * cell / height)
    rows = (int(height * scale / patch) + downsample - 1) // downsample
    cols = (int(width * scale / patch) + downsample - 1) // downsample
    return 2 + rows * (cols + 1)


def _image_layout(blob: bytes) -> tuple[int, int, int]:
    """Return the stored dimensions and display orientation without changing the image."""
    from io import BytesIO

    from PIL import Image

    try:
        with Image.open(BytesIO(blob)) as image:
            width, height = image.size
            orientation = 1
            # Pillow also recognizes XMP and ImageMagick text profiles.
            # These keys can follow IDAT. Avoid decoding untagged PNGs.
            keys = (b"eXIf", b"XML:com.adobe.xmp", b"Raw profile type exif")
            if image.format != "PNG" or any(key in blob for key in keys):
                with contextlib.suppress(Exception):  # vLLM ignores malformed EXIF
                    value = image.getexif().get(274)
                    if type(value) is int and 2 <= value <= 8:
                        orientation = value
    except (Image.DecompressionBombError, OSError, SyntaxError, ValueError) as exc:
        raise ValueError("cannot read image dimensions") from exc
    return width, height, orientation


def _image_tokens_1214(blob: bytes) -> int:
    width, height, orientation = _image_layout(blob)
    if orientation in (5, 6, 7, 8):
        width, height = height, width
    return _grid_tokens_1214(width, height)


def _orient_low(source: bytes, resized: d.ImageInfo) -> d.ImageInfo:
    """Apply EXIF once to the pinned resolver's untagged low-detail pixels."""
    # 0.2.0 resizes in storage order and drops EXIF, including reflections.
    # Recheck before extending this workaround to another wheel.
    if getattr(d, "__version__", None) != "0.2.0":
        return resized
    _, _, orientation = _image_layout(source)
    if orientation == 1:
        return resized

    from io import BytesIO

    from PIL import Image, ImageOps

    try:
        with Image.open(BytesIO(resized.data)) as thumb:
            thumb.load()
            if thumb.getexif().get(274, 1) != 1:
                return resized  # vLLM will apply a retained tag itself.
            thumb.getexif()[274] = orientation
            display = ImageOps.exif_transpose(thumb)
            display.info.clear()
            out = BytesIO()
            display.save(out, "PNG", compress_level=1)
            return d.ImageInfo(out.getvalue(), *display.size)
    except (Image.DecompressionBombError, OSError, SyntaxError, ValueError) as exc:
        raise ValueError("cannot orient resized image") from exc


def api_logprobs(content: list, top_n: int) -> list:
    """vLLM's token-ID logprobs -> one (logprob, [(id, logprob)] best first) per token.

    vLLM lists the sampled token first among the alternatives and keeps max(k, 1) entries
    (v1/engine/logprobs.py, token_in_token_out/serving.py _create_tokens_logprobs), so the gateway asks
    for top_n + 1 (top_logprobs 20 needs vLLM --max-logprobs 21) and keeps the best top_n: the API's
    top_logprobs. top_n 0 keeps none."""
    out = []
    for entry in content:
        alts = sorted(((int(t["token"].split(":", 1)[1]), t["logprob"]) for t in entry["top_logprobs"]),
                      key=lambda alt: -alt[1])
        out.append((entry["logprob"], alts[:top_n]))
    return out


def bad_upstream(what: str) -> ApiError:
    return ApiError(502, error_body(f"the model server {what}", "internal_error"))


async def sse_events(lines):
    """Parsed `data:` objects of an SSE text stream, until [DONE]."""
    async for line in lines:
        if line.startswith("data:"):  # The space after an SSE field name is optional.
            if line in ("data: [DONE]", "data:[DONE]"):
                return
            try:
                ev = json.loads(line[5:])
            except ValueError:
                ev = None
            if not isinstance(ev, dict):
                raise bad_upstream(f"sent a malformed event: {line[:200]!r}")
            yield ev


async def events_after(first):
    """The events of a Gateway.first_event task still pending when a stream's headers went out: a
    rejection then raises inside the stream, which ends with the API-shaped error frame. The shield keeps
    the stream's (repeated) cancellations out of the task, which reads the upstream response: the
    response's cleanup cancels it once, then closes the response, so vLLM sees the disconnect."""
    async for ev in await asyncio.shield(first):
        yield ev


class Prepared:
    """The converted inputs for rendering or uploading to /inference/v1/generate."""

    def __init__(self, protocol, converted, model, prompt_tokens, greq, prompt, n_images, parallel=True, required=False):
        self.protocol, self.converted, self.model = protocol, converted, model
        self.parallel, self.required = parallel, required
        self.id = ID_PREFIX[protocol] + uuid.uuid4().hex
        self.greq = {"request_id": self.id, **greq}
        self.prompt_tokens, self.prompt, self.n_images = prompt_tokens, prompt, n_images
        io = converted.inference_options
        self.top_logprobs = (io.top_logprobs or 0) if io.logprobs else None
        self.context_error = None  # the API's context-limit 400, raised before any upstream call


class Reply:
    """Keep only the parser, tools and response metadata while vLLM generates."""

    def __init__(self, prep: Prepared):
        self.protocol, self.id, self.model = prep.protocol, prep.id, prep.model
        self.parallel, self.required = prep.parallel, prep.required
        self.top_logprobs, self.prompt_tokens = prep.top_logprobs, prep.prompt_tokens
        self.cached = 0  # vLLM's prefix-cache hits, from its final usage chunk
        self.stream = prep.converted.stream
        self.options = prep.converted.parsing_options
        self.tools = prep.converted.conversation.tools if self.options.parse_tool_calls else ()
        req_cls, _ = PROTOCOLS[self.protocol]
        self.generator = req_cls.chunk_generator(prep.converted, self.id, self.model)


class Gateway:
    def __init__(self, tokenizer: str, served_name: str, *, upstream: str = DEFAULT_UPSTREAM,
                 max_model_len: int = DEFAULT_MAX_MODEL_LEN, strict: bool = False,
                 block_private_urls: bool = False, vision_no_pad: bool = False, token_workers: int = 1):
        self.served_name, self.upstream = served_name, upstream.rstrip("/")
        self.vision_no_pad = vision_no_pad
        self.max_model_len, self.strict, self.block_private_urls = max_model_len, strict, block_private_urls
        special = d.SpecialTokens(image=PACK_IMAGE_TOKEN)
        self.options = d.ConversionOptions(default_thinking_mode=False).with_special_tokens(
            special).with_model_versions_by_name(
            dict.fromkeys((served_name, *MODEL_NAMES), d.ModelVersion.DeepseekV41Flash))
        if type(token_workers) is not int or token_workers < 1:
            raise ValueError("token_workers must be a positive integer")
        self._token_pool = self._split = None
        self._token_lease = threading.Lock()
        self._split_seen = False
        if token_workers > 1:
            from parallel_tokenizer import SplitEncoder, token_fanout
            token_workers = token_fanout(token_workers)
        if token_workers == 1:
            self.tokenizer = d.Tokenizer.from_file(tokenizer)
        else:
            # Bind the split proof to exactly the bytes that build this tokenizer.
            with open(tokenizer, "rb") as source:
                raw = source.read()
            self.tokenizer = d.Tokenizer.from_str(raw.decode("utf-8"))
        self.tool_symbols = tool_vocabulary(tokenizer)
        self.encoding = d.DeepseekV41Encoding().with_special_tokens(special).with_tokenizer(self.tokenizer)
        (self.eos,) = self.tokenizer.encode(d.SpecialToken.Eos.default_str())
        self.fetcher = d.ReqwestImageFetcher()
        if block_private_urls:
            self.fetcher = self.fetcher.with_destination_filter(public_address)
        self.resolver = d.ImageResolver(self.fetcher, d.OpenCvImagePreprocessor())
        if token_workers > 1:
            pool = concurrent.futures.ThreadPoolExecutor(token_workers, thread_name_prefix="dsv41-text")
            splitter = SplitEncoder(self, raw, pool, workers=token_workers)
            if splitter.disabled is None:
                self._token_pool, self._split = pool, splitter
                log(f"parallel tokenizer armed workers={token_workers}")
            else:
                pool.shutdown()
                log(f"parallel tokenizer disabled ({splitter.disabled})")

    def close_token_pool(self):
        """Wait for conversions already running after a disconnect."""
        with self._token_lease:
            self._split = None
            if self._token_pool is not None:
                self._token_pool.shutdown()
                self._token_pool = None

    def _encode(self, protocol, body, conversation, rendered, parallel_text):
        # Only one offloaded request can use the dedicated pool at a time.
        # A disconnected caller may leave its conversion thread running.
        # Other callers continue on the original native encoder.
        if parallel_text and self._split is not None and self._token_lease.acquire(blocking=False):
            try:
                if self._split is not None:
                    ids, stats = self._split.encode(
                        conversation, rendered, protocol=protocol, body=body, include_prompt=False)
                    if stats["mode"] == "split" and not self._split_seen:
                        self._split_seen = True
                        log(f"parallel tokenizer engaged workers={self._split.workers}")
                    return ids
            finally:
                self._token_lease.release()
        return self.encoding.encode(conversation)

    def reject(self, status: int, body: dict, reason: str | None = None):
        """A request the API rejects: vLLM gets it, or the API's error under DSV41_GATEWAY_STRICT=1. The
        logged reason names the error's class and field path, never the request values it quotes."""
        if self.strict:
            raise ApiError(status, body)
        raise Fallback(reason or f"API {status}: {error_kind(body['error']['message'])}")

    INLINE_CHARS = 2048

    @staticmethod
    def _is_short_convert_body(body: dict, max_chars: int = INLINE_CHARS) -> bool:
        """True for small text-only payloads where inline convert avoids asyncio.to_thread jitter (~0.04 ms)."""
        total = 0
        stack = [body]
        while stack:
            v = stack.pop()
            if isinstance(v, str):
                total += len(v)
                if total > max_chars:
                    return False
            elif isinstance(v, dict):
                if len(v) > 32:
                    return False
                stack.extend(v.values())
            elif isinstance(v, list):
                if len(v) > 32:
                    return False
                stack.extend(v)
        return True

    async def prepare(self, protocol: str, body: dict, *, include_prompt: bool = True) -> Prepared:
        """One request, ready for vLLM. Raises Fallback or ApiError. Short text requests convert inline
        (~0.04 ms) to avoid thread-pool wakeup jitter on short TTFT; larger bodies use the default executor."""
        if self._is_short_convert_body(body):
            cr, model, rendered, ids = self.convert(protocol, body)
        else:
            parallel = False
            if self._split is not None and not include_prompt and protocol == "chat":
                messages = body.get("messages")
                if isinstance(messages, list) and len(messages) == 1 and isinstance(messages[0], dict):
                    text = messages[0].get("content")
                    parallel = isinstance(text, str) and len(text) > self.INLINE_CHARS
                    del text
                del messages
            if parallel:
                cr, model, rendered, ids = await asyncio.to_thread(
                    self.convert, protocol, body, parallel_text=True)
            else:
                cr, model, rendered, ids = await asyncio.to_thread(self.convert, protocol, body)
        n_images = len(rendered.image_sources)
        adjust, parts = 0, None
        if n_images:
            adjust, parts = await asyncio.get_running_loop().run_in_executor(
                IMAGE_EXECUTOR, self.images, rendered.image_sources)
        prompt_tokens = len(ids) + adjust
        alignment_budget = 0 if self.vision_no_pad else n_images
        context_error = None
        try:
            max_tokens = cr.resolve_max_tokens(prompt_tokens + alignment_budget, self.max_model_len)
        except d.ConversionError as e:  # the API's context-limit 400 (vLLM would reject it too)
            max_tokens, context_error = None, ApiError(e.status_code, json.loads(e.body))
        # The pinned wheel accepts these fields but does not enforce either of them.
        choice = body.get("tool_choice")
        # Messages "any" converts to auto in 0.2.0. Keep the client's requirement
        # even when a backend returns a normal text stop or an empty response.
        required = (choice == "required" or cr.parsing_options.starts_in_tool_calls
                    or (isinstance(choice, dict) and choice.get("type") in ("function", "tool", "any")))
        if required and not cr.parsing_options.parse_tool_calls:
            raise ApiError(400, error_body("A required tool choice needs a declared tool"))
        if protocol == "messages":
            parallel = not (isinstance(choice, dict) and choice.get("disable_parallel_tool_use") is True)
        else:
            parallel = body.get("parallel_tool_calls") is not False
        constraint = structured_outputs_for(cr, thinking=cr.conversation.thinking_mode, parallel=parallel)
        if constraint is FALLBACK:
            raise Fallback("structured output needs vLLM's grammar gating")
        io = cr.inference_options
        sp = {k: body[k] for k in PASS_THROUGH if body.get(k) is not None}
        sp.update(max_tokens=max_tokens, temperature=io.temperature, top_p=io.top_p, detokenize=False)
        if io.seed is not None:
            sp["seed"] = io.seed
        if io.logprobs:  # one more than the API's top_logprobs (api_logprobs): vLLM --max-logprobs 21
            sp["logprobs"] = io.top_logprobs + 1 if io.top_logprobs else 0
        if constraint:
            sp["structured_outputs"] = constraint
        greq = {"model": self.served_name, "token_ids": ids, "sampling_params": sp, "stream": True,
                "stream_options": {"include_usage": True}}
        if parts:
            greq["content_parts"] = parts
        prompt = rendered.prompt if include_prompt else None
        prep = Prepared(protocol, cr, model, prompt_tokens, greq, prompt, n_images, parallel, required)
        prep.context_error = context_error  # /dsv41/render still answers (max_tokens null)
        return prep

    def convert(self, protocol: str, body: dict, *, parallel_text=False):
        """The fallback rules, the API's conversion, render and encode (a worker thread): (converted
        request, model, rendered prompt, token IDs). Raises Fallback or ApiError."""
        reason = fallback_reason(body)
        if protocol == "chat":
            reason = reason or shim_chat(body)
        elif body.get("chat_template_kwargs"):
            reason = reason or "vLLM field chat_template_kwargs"
        if reason:
            raise Fallback(reason)
        req_cls, _ = PROTOCOLS[protocol]
        try:
            req = req_cls(body)
            model = req.model
            cr = req.convert(self.options)
        except d.ConversionError as e:
            self.reject(e.status_code, json.loads(e.body))
        except ValueError as e:  # the body does not deserialize
            self.reject(400, error_body(str(e)))
        rendered = self.encoding.render_conversation(cr.conversation)
        try:
            ids = self._encode(protocol, body, cr.conversation, rendered, parallel_text)
        except RuntimeError as e:
            self.reject(500, error_body(str(e), "internal_error"))
        return cr, model, rendered, ids

    def images(self, sources) -> tuple[int, list]:
        """The API's image token adjustment, and vLLM content parts carrying each image as a
        data URL in placeholder order (IMAGE_EXECUTOR). URL images are fetched once, here, within the API's
        count and total-size limits; the API's resolver then checks and preprocesses them in one call."""
        if len(sources) > MAX_IMAGES:
            self.reject(400, error_body(f"{sources[MAX_IMAGES].path}: Too many images: max {MAX_IMAGES} images "
                                        f"per request, got {len(sources)}"), "image count")
        blobs, api_sources, fetched = [], [], 0
        try:
            for s in sources:
                if s.kind == "url":
                    blob = self.fetcher.fetch(s.url)
                    fetched += len(blob)
                    if fetched > MAX_IMAGE_BYTES_TOTAL:  # the API rejects the request: stop fetching
                        self.reject(400, error_body(f"{s.path}: Total image size exceeds the limit: max "
                                                    f"{MAX_IMAGE_BYTES_TOTAL >> 20} MB per request"), "image bytes")
                    api_sources.append(d.BytesImageSource(blob, s.detail, path=s.path))
                else:
                    blob = s.data if s.kind == "bytes" else None
                    api_sources.append(s)
                blobs.append(blob)
            resolved = self.resolver.resolve(api_sources, d.ImageQuota())
            # vLLM infers the image token count from the bytes it receives.
            # Use exactly the low-detail pixels that contributed to the budget.
            low = resolved.images if any(s.detail == "low" for s in sources) else None
            for i, s in enumerate(sources):
                if blobs[i] is None:
                    blobs[i] = data_url_bytes(s.data_url)
                if s.detail == "low":
                    image = _orient_low(blobs[i], low[i])
                    blobs[i] = image.data
                    if not self.vision_no_pad:
                        low[i] = image  # Legacy budgeting uses the resolver dimensions.
            # The resolver sizes its own copy. With high or automatic detail
            # the engine sees the original, whose rounded grid can differ.
            if self.vision_no_pad:
                adjust = sum(_image_tokens_1214(blob) - 1 for blob in blobs)
            else:
                adjust = (d.MultiModalData(low) if low is not None else resolved).image_token_adjustment()
        except d.ImageError as e:
            if e.kind == "DestinationRejected":  # never hand the URL to vLLM, which would fetch it
                raise ApiError(400, error_body(str(e))) from None
            if e.kind in ("Client", "TokenBudget"):  # server-py's split of the image errors
                self.reject(500, error_body(str(e), "internal_error"), f"image {e.kind}")
            self.reject(400, error_body(str(e)), f"image {e.kind}")
        except d.CalcResizeError as e:
            self.reject(500, error_body(str(e), "internal_error"), "image token budget")
        except ValueError as e:
            self.reject(400, error_body(f"image data URL: {e}"), "image data URL")
        return adjust, [{"type": "image_url", "url": "data:application/octet-stream;base64,"
                         + base64.b64encode(b).decode()} for b in blobs]

    @staticmethod
    async def first_event(events):
        """Wait for vLLM's first stream event and return the stream from it. vLLM answers 200 before it
        hands the request to the engine, which reports a rejection (a grammar it cannot compile, a
        logprobs or context limit) as the first event: that one raises ApiError, an HTTP error while the
        gateway's response has not started (non-stream, or a stream within FIRST_EVENT_GRACE_S)."""
        first = await anext(events, None)
        if first is None:
            raise bad_upstream("ended the stream without output")
        if "error" in first:
            code = (first["error"] if isinstance(first["error"], dict) else {}).get("code")
            raise upstream_error(code if isinstance(code, int) else 500, first)

        async def stream():
            yield first
            async for ev in events:
                yield ev

        return stream()

    async def run(self, prep: Reply, events):
        """The API's protocol chunks for vLLM's token stream `events` (parsed SSE objects). Returns
        early when the processor finishes before vLLM does (a stop sequence): the caller then closes
        the upstream stream, which aborts the request."""
        options = prep.options
        guard = (ToolGuard(self.tool_symbols, options, prep.parallel, prep.tools, prep.required)
                 if options.parse_tool_calls else None)
        proc = d.StreamProcessor(prep.generator, options, self.tokenizer)
        try:
            for ch in proc.push(d.InferenceChunk.ready(prompt_usage=d.PromptUsage(prompt_tokens=prep.prompt_tokens))):
                yield ch
            finish = None
            async for ev in events:
                if "error" in ev:  # after output started: the stream ends with the API-shaped error
                    code = (ev["error"] if isinstance(ev["error"], dict) else {}).get("code")
                    raise upstream_error(code if isinstance(code, int) else 500, ev)
                for c in ev.get("choices") or ():
                    ids, lps = c.get("token_ids") or [], None
                    if prep.top_logprobs is not None:
                        lps = api_logprobs(c["logprobs"]["content"], prep.top_logprobs)
                    finish = c.get("finish_reason") or finish
                    if c.get("finish_reason") == "stop" and ids and ids[-1] == self.eos:
                        ids, lps = ids[:-1], lps and lps[:-1]  # the API never pushes the stop token
                    batches = guard.chunks(ids, lps, finish) if guard else ((ids, lps),)
                    for batch, probs in batches:
                        if batch:
                            output = proc.push(d.InferenceChunk.tokens(batch, probs))
                            for ch in guard.checked(output) if guard else output:
                                yield ch
                        if proc.finished:
                            return
                if ev.get("usage"):
                    prep.cached = (ev["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            if finish not in FINISH:  # an engine abort or shutdown (vLLM drops a token-less abort output)
                raise bad_upstream(f"ended the stream without a stop or length finish ({finish})")
            output = proc.push(d.InferenceChunk.finish(FINISH[finish])) + proc.finish()
            for ch in guard.checked(output, truncated=finish == "length") if guard else output:
                yield ch
        except MalformedToolCall as exc:
            raise ApiError(503, error_body(f"{exc}. Please retry.", "internal_error")) from exc
        finally:
            proc.close()

    def wire_json(self, prep: Reply, text: str) -> str:
        """Update protocol metadata only. Tool inputs may contain identically named fields."""
        serial = prep.protocol == "responses" and not prep.parallel and '"parallel_tool_calls"' in text
        if not serial and not (prep.cached and '"usage":' in text):
            return text
        obj = json.loads(text)
        response = obj.get("response", obj.get("message", obj))
        if serial and "parallel_tool_calls" in response:
            response["parallel_tool_calls"] = False
        # vLLM reports cache hits after the processor's start event.
        usage = response.get("usage")
        if prep.cached and usage:
            p, c = prep.prompt_tokens, min(prep.cached, prep.prompt_tokens)
            if prep.protocol == "messages":
                usage.update(input_tokens=p - c, cache_read_input_tokens=c)
            elif prep.protocol == "chat":
                usage["prompt_tokens_details"]["cached_tokens"] = c
                usage.update(prompt_cache_hit_tokens=c, prompt_cache_miss_tokens=p - c)
            else:
                usage["input_tokens_details"]["cached_tokens"] = c
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))

    async def sse_frames(self, prep: Reply, events):
        """The API's SSE stream for one request."""
        _, resp_cls = PROTOCOLS[prep.protocol]
        args = ToolArguments(prep.tools) if prep.options.parse_tool_calls else None
        try:
            async with contextlib.aclosing(self.run(prep, events)) as chunks:
                async for ch in chunks:
                    name = resp_cls.sse_event_name(ch)
                    text = self.wire_json(prep, ch.to_json())
                    parts = args.stream(name, text) if args and args.properties else ((name, text),)
                    for event, payload in parts:
                        yield (f"event: {event}\n" if event else "") + f"data: {payload}\n\n"
        except Exception as e:  # vLLM's error event, a broken upstream stream, or a processor failure
            body = e.body if isinstance(e, ApiError) else error_body(str(e) or repr(e), "internal_error")
            log(f"{prep.id} failed: {error_kind(body['error']['message'])}")
            yield ("" if prep.protocol == "chat" else "event: error\n") + f"data: {json.dumps(body)}\n\n"
            return
        done = resp_cls.sse_done_data()
        if done:
            yield f"data: {done}\n\n"

    async def full_body(self, prep: Reply, events) -> str:
        """The API's response body (JSON text) for one request."""
        _, resp_cls = PROTOCOLS[prep.protocol]
        response = resp_cls(prep.id, prep.model, int(time.time()), 0, 0)
        async with contextlib.aclosing(self.run(prep, events)) as chunks:
            async for ch in chunks:
                response.accumulate(ch)
        text = self.wire_json(prep, response.to_json())
        if prep.options.parse_tool_calls and ('"arguments"' in text or '"tool_use"' in text):
            obj = json.loads(text)
            if ToolArguments(prep.tools).fix(obj):
                return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        return text

    def render_info(self, prep: Prepared) -> dict:
        """/dsv41/render: what the API path sends upstream (max_tokens null past the context limit)."""
        conv, sp = prep.converted.conversation, prep.greq["sampling_params"]
        return {"prompt": prep.prompt, "prompt_token_ids": prep.greq["token_ids"], "image_count": prep.n_images,
                "thinking": conv.thinking_mode, "effort": conv.reasoning_effort, "sampling": sp,
                "max_tokens": sp["max_tokens"], "fallback_reason": None}


# Hop-by-hop headers, and the one the proxy hop recomputes (the client's Host goes through: vLLM's
# redirects point at it).
HOP_HEADERS = {b"connection", b"keep-alive", b"proxy-authenticate", b"proxy-authorization", b"proxy-connection",
               b"te", b"trailer", b"transfer-encoding", b"upgrade"}
REQUEST_SKIP = HOP_HEADERS | {b"content-length"}
RESPONSE_SKIP = HOP_HEADERS | {b"date"}  # uvicorn writes its own date header
API_HEADER = {"x-dsv41-gateway": "api"}
RENDER_FIELDS = ("prompt", "prompt_token_ids", "image_count", "thinking", "effort", "sampling", "max_tokens")
# A stream's headers wait this long for vLLM's first event (engine rejections come at once), not the prefill.
FIRST_EVENT_GRACE_S = 2.0


def guarded_task(coro):
    """Start a task whose cancellation respects the HTTP transport's cleanup shields."""
    import anyio

    # HTTPX marks the response closed before httpcore releases its pool slot.
    # Task.cancel() can interrupt that release despite httpcore's AnyIO shield.
    scope = anyio.CancelScope()

    async def guarded():
        with scope:
            return await coro
        # The scope swallowed its cancellation. Keep the task's cancelled
        # state so its caller cannot mistake this for a completed upload.
        raise asyncio.CancelledError

    return asyncio.ensure_future(guarded()), scope.cancel


async def until_disconnect(receive, coro, *, discard=None):
    """Cancel work on disconnect. Close a late result if its caller can no longer take ownership."""
    import anyio

    async def disconnected():
        while (await receive())["type"] != "http.disconnect":
            pass

    work, cancel = guarded_task(coro)
    watch = asyncio.ensure_future(disconnected())
    try:
        try:
            await asyncio.wait((work, watch), return_when=asyncio.FIRST_COMPLETED)
        finally:
            # Join both tasks before the next reader starts on either connection.
            watch.cancel()
            cancel()
            with anyio.CancelScope(shield=True):
                await asyncio.gather(work, watch, return_exceptions=True)
        if not watch.cancelled():
            watch.result()
            return None
        discard = None
        return None if work.cancelled() else work.result()
    finally:
        if discard and work.done() and not work.cancelled() and work.exception() is None:
            await discard(work.result())
        # A failed task owns its exception. Break the traceback's reference back
        # to that task so large rejected inputs are released before the next GC.
        del work, coro


def make_app(gw: Gateway):
    """The HTTP layer: the three API routes, /health, /dsv41/render/{protocol}, a proxy for the rest."""
    import anyio
    import httpx
    from starlette.applications import Starlette
    from starlette.requests import ClientDisconnect
    from starlette.responses import JSONResponse, Response, StreamingResponse
    from starlette.routing import Route

    client = None

    class Stream(StreamingResponse):
        """When the response ends or the client goes away: close the body iterator, then the upstream
        response (and cancel its pending reads), which aborts vLLM's request."""

        def __init__(self, content, resp, first=None, **kwargs):
            super().__init__(content, **kwargs)
            self.upstream = (resp, first)

        async def __call__(self, scope, receive, send):
            async def write(message):
                try:
                    await send(message)
                except OSError as e:  # ASGI 2.4 can signal the disconnect on write.
                    raise ClientDisconnect() from e

            try:
                # ASGI 2.4's send-only disconnect check cannot interrupt a silent prefill.
                await until_disconnect(receive, self.stream_response(write))
            except ClientDisconnect:
                pass
            finally:
                with anyio.CancelScope(shield=True):
                    try:
                        await self.body_iterator.aclose()
                    finally:
                        await close(*self.upstream)

    async def close(resp, first=None):
        with anyio.CancelScope(shield=True):
            try:
                if first is not None:
                    task, cancel = first
                    cancel()
                    await asyncio.gather(task, return_exceptions=True)
            finally:
                await resp.aclose()  # unread: the connection closes and vLLM aborts the request

    async def lines(resp):
        try:
            async for line in resp.aiter_lines():
                yield line
        except httpx.HTTPError as e:  # a dropped or broken upstream connection
            raise bad_upstream(f"connection failed: {e!r}") from None

    async def read_body(request):
        # Starlette keeps request.body() cached until the last response frame.
        return b"".join([chunk async for chunk in request.stream() if chunk])

    class Disconnected(Response):
        """ASGI 2.4 can reject a write after reporting http.disconnect."""

        async def __call__(self, scope, receive, send):
            with contextlib.suppress(OSError):
                await super().__call__(scope, receive, send)

    async def interrupted_upload(request, exc):
        return Disconnected(status_code=499)

    async def send_once(body):
        # HTTPX retains response.request. An exhausted iterator releases its payload.
        yield body

    async def upload(method, url, headers, body):
        if body:
            headers.append((b"content-length", str(len(body)).encode()))
        payload = send_once(body) if body else None
        req = client.build_request(method, url, headers=headers, content=payload or body)
        del body
        try:
            return await client.send(req, stream=True)
        finally:
            # A peer can reject the headers or write before HTTPX exhausts the iterator.
            if payload is not None:
                await payload.aclose()

    async def proxy(request, raw, extra=()):
        """Send a request to vLLM as it came (method, raw path and query, headers, body) and stream the
        answer back. Until vLLM's headers arrive (a non-stream answer), a disconnect cancels the call."""
        if gw.block_private_urls:
            try:
                remote = remote_media(json.loads(raw))
            except (ValueError, RecursionError):
                remote = False
            if remote:  # vLLM would fetch it without the gateway's destination filter
                log(f"refused {request.method} {request.url.path}: an http(s) media URL with "
                    "DSV41_GATEWAY_BLOCK_PRIVATE_URLS=1")
                return JSONResponse(error_body("Image URLs are only accepted where the API serves the request "
                                               "itself (DSV41_GATEWAY_BLOCK_PRIVATE_URLS=1)"), 400)
        query = request.scope.get("query_string") or b""
        url = gw.upstream + request.scope["raw_path"].decode("latin-1") + ("?" + query.decode("latin-1") if query else "")
        headers = [(k, v) for k, v in request.headers.raw if k.lower() not in REQUEST_SKIP]
        upstream = upload(request.method, url, headers, raw)
        del raw
        try:
            resp = await until_disconnect(request.receive, upstream, discard=close)
        except httpx.HTTPError as e:
            return JSONResponse(error_body(f"upstream {gw.upstream}: {e!r}", "internal_error"), 502)
        if resp is None:
            return Disconnected(status_code=499)
        out = Stream(resp.aiter_raw(), resp, status_code=resp.status_code)
        out.raw_headers = [(k, v) for k, v in resp.headers.raw if k.lower() not in RESPONSE_SKIP] + list(extra)
        return out

    async def passthrough(request):
        if internal_route(request.url.path):  # vLLM's scale-out routes serve the gateway, not the public
            return JSONResponse({"detail": "Not Found"}, 404)
        return await proxy(request, await read_body(request))

    async def prepare(protocol, raw, *, render=False):
        try:
            body = json.loads(raw)
        except ValueError:
            body = None
        if not isinstance(body, dict):
            gw.reject(400, error_body("The request body is not a JSON object"))
        try:
            return await gw.prepare(protocol, body, include_prompt=render)
        except (Fallback, ApiError):
            raise
        except Exception as e:  # a gateway bug must not break what vLLM serves today
            gw.reject(500, error_body(f"gateway: {e!r}", "internal_error"), f"gateway {type(e).__name__}")

    async def api(request):
        protocol = ROUTES[request.url.path]
        raw = await read_body(request)
        fallback = None
        try:
            prep = await until_disconnect(request.receive, prepare(protocol, raw))
            if prep is None:
                return Disconnected(status_code=499)
            if prep.context_error:
                raise prep.context_error
        except Fallback as f:
            log(f"fallback {protocol}: {str(f):.300}")
            # Leave the exception handler before awaiting headers. The traceback holds the parsed body.
            fallback = proxy(request, raw, [(b"x-dsv41-gateway", b"fallback")])
        except ApiError as e:
            return JSONResponse(e.body, e.status, headers=API_HEADER)
        del raw
        if fallback is not None:
            return await fallback
        reply = Reply(prep)
        upstream = upload("POST", gw.upstream + GENERATE, [(b"content-type", b"application/json")],
                          json.dumps(prep.greq).encode())
        del prep
        try:
            resp = await until_disconnect(request.receive, upstream, discard=close)
        except httpx.HTTPError as e:
            return JSONResponse(error_body(f"upstream {gw.upstream}: {e!r}", "internal_error"), 502,
                                headers=API_HEADER)
        if resp is None:
            return Disconnected(status_code=499)
        first, streaming = None, False
        try:
            if resp.status_code != 200:
                content = await until_disconnect(request.receive, resp.aread())
                if content is None:
                    return Disconnected(status_code=499)
                try:
                    payload = json.loads(content)
                except ValueError:
                    payload = content.decode(errors="replace")
                raise upstream_error(resp.status_code, payload)
            read_first = gw.first_event(sse_events(lines(resp)))
            if reply.stream:
                first = guarded_task(read_first)
                task, _ = first
                if await until_disconnect(request.receive, asyncio.wait({task}, timeout=FIRST_EVENT_GRACE_S)) is None:
                    return Disconnected(status_code=499)
                events = task.result() if task.done() else events_after(task)
                out = Stream(gw.sse_frames(reply, events), resp, first, media_type="text/event-stream",
                             headers=API_HEADER)
                streaming = True  # the response closes the upstream stream from here on
                return out
            events = await until_disconnect(request.receive, read_first)
            text = None if events is None else await until_disconnect(request.receive, gw.full_body(reply, events))
            if text is None:
                return Disconnected(status_code=499)
            return Response(text, media_type="application/json", headers=API_HEADER)
        except Exception as e:  # vLLM's error, a broken upstream stream, or a processor failure
            err = e if isinstance(e, ApiError) else ApiError(500, error_body(str(e) or repr(e), "internal_error"))
            log(f"{reply.id} failed: {err.status} {error_kind(err.body['error']['message'])}")
            return JSONResponse(err.body, err.status, headers=API_HEADER)
        finally:
            if not streaming:
                await close(resp, first)

    async def health(request):
        try:
            r = await client.get(gw.upstream + "/health", timeout=10)
            upstream = "ok" if r.status_code == 200 else f"status {r.status_code}"
        except httpx.HTTPError as e:
            upstream = f"unreachable: {e!r}"
        return JSONResponse({"gateway": "ok", "upstream": upstream}, 200 if upstream == "ok" else 503)

    async def render(request):
        protocol = request.path_params["protocol"]
        if protocol not in PROTOCOLS:
            return JSONResponse(error_body(f"unknown protocol {protocol!r}"), 404)
        try:
            prep = await until_disconnect(request.receive, prepare(protocol, await read_body(request), render=True))
            if prep is None:
                return Disconnected(status_code=499)
        except Fallback as f:
            return JSONResponse({**dict.fromkeys(RENDER_FIELDS), "fallback_reason": str(f)})
        except ApiError as e:
            return JSONResponse(e.body, e.status)
        return JSONResponse(gw.render_info(prep))

    @contextlib.asynccontextmanager
    async def lifespan(app):
        nonlocal client
        # No pool cap (open streams never starve /health or new requests); idle connections expire before
        # vLLM's uvicorn drops them (keep-alive 5 s), so a reused one is never closed under a request.
        limits = httpx.Limits(max_connections=None, keepalive_expiry=2.0)
        async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10.0), limits=limits) as client:
            client.headers.clear()  # a proxied request carries the client's headers only
            try:
                yield
            finally:
                if gw._token_pool is not None:
                    await asyncio.to_thread(gw.close_token_pool)

    routes = [Route(path, api, methods=["POST"]) for path in ROUTES]
    routes += [Route("/health", health, methods=["GET"]),
               Route("/dsv41/render/{protocol}", render, methods=["POST"]),
               Route("/{path:path}", passthrough, methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])]
    return Starlette(routes=routes, lifespan=lifespan, exception_handlers={ClientDisconnect: interrupted_upload})


def _flag(env, name: str) -> bool:
    value = env.get(name) or "0"
    if value not in ("0", "1"):
        raise SystemExit(f"{name}={value!r}: want 0 or 1")
    return value == "1"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="dsv41 API gateway: deepseek-recipe in front of vLLM")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--tokenizer", required=True, help="the pack's tokenizer.json")
    ap.add_argument("--served-model-name", required=True, help="vLLM's --served-model-name")
    ap.add_argument("--vision-no-pad", type=int, choices=(0, 1), default=0,
                    help="use 1 only with the 1214 no-pad vLLM processor")
    args = ap.parse_args(argv)
    env = os.environ
    gw = Gateway(args.tokenizer, args.served_model_name, upstream=env.get(ENV_UPSTREAM) or DEFAULT_UPSTREAM,
                 max_model_len=int(env.get(ENV_MAX_MODEL_LEN) or DEFAULT_MAX_MODEL_LEN),
                 strict=_flag(env, ENV_STRICT), block_private_urls=_flag(env, ENV_BLOCK_PRIVATE_URLS),
                 vision_no_pad=bool(args.vision_no_pad), token_workers=int(env.get(ENV_TOKEN_WORKERS) or "1"))
    print(f"{LOG_ENGAGED} {d.__version__} upstream={gw.upstream} model={gw.served_name}", file=sys.stderr, flush=True)
    import uvicorn

    uvicorn.run(make_app(gw), host=args.host, port=args.port, server_header=False, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
