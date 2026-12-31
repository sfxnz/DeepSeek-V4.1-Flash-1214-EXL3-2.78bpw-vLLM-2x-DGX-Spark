#!/usr/bin/env python3
"""gateway/dsv41_gateway.py: the DeepSeek API front end (deepseek-recipe 0.2.0 over vLLM's /inference/v1/generate).

Host, stdlib: the golden fixtures (tools/api_gateway_fixtures.py, from deepseek-recipe itself) cover what
the gateway must reproduce, and the module keeps what run.sh and the audit rely on: top-level imports are
stdlib, deepseek_recipe and gateway modules only (no vLLM, torch or web stack), the env names, the startup marker.

CoreTests (skipped unless deepseek_recipe imports and the pack tokenizer is in the HF cache): every fixture
request -> the API's prompt token IDs, max_tokens and sampling; every fallback fixture falls back, or returns
the API's error under DSV41_GATEWAY_STRICT=1; every stream fixture -> the API's SSE frames and response body
from vLLM-format token deltas (emulated as ServingTokens formats them), a stop sequence ending the read
early; vLLM errors in the API's error shape; the helpers.

    PYTHONPATH=<dir holding deepseek_recipe> python3 -m unittest tests.test_api_gateway -q

ImageTests (opt-in DSV41_IMAGE_TESTS=1, docker, no GPU, the wheel unpacked at DSV41_GATEWAY_WHEEL_DIR):
CoreTests inside the serve image with its sitecustomize masked, then tests/api_gateway_image_check.py
(vLLM's own token route over a scripted engine in one container, the gateway process over HTTP in another).
"""
from __future__ import annotations

import ast
import asyncio
import base64
import contextlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
GATEWAY = ROOT / "gateway/dsv41_gateway.py"
FIXTURES = ROOT / "tests/fixtures/api_gateway"
HUB = Path.home() / ".cache/huggingface/hub"
SNAPSHOTS = HUB / "models--sfxnz--DeepSeek-V4.1-Flash-1214-EXL3/snapshots"
PACK = SNAPSHOTS / "72eafca558ce82ae241ee81e9937a64e843ce26c"
if not (PACK / "tokenizer.json").is_file():
    PACK = SNAPSHOTS / "main"  # local assembly
TOKENIZER = Path(os.environ.get("DSV41_TEST_TOKENIZER", PACK / "tokenizer.json"))
WHEEL = Path(os.environ.get("DSV41_GATEWAY_WHEEL_DIR", Path.home() / ".cache/dsv41-gateway/deepseek_recipe-0.2.0"))
IMAGE = os.environ.get("DSV41_IMAGE", "dsv41-flash-exl3-sm121:e23-1214")
SERVED = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
sys.path.insert(0, str(ROOT / "tools"))
import api_gateway_fixtures as fx  # noqa: E402  (stdlib at import)


def load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())


def have_wheel() -> bool:
    return importlib.util.find_spec("deepseek_recipe") is not None


def module_constants() -> dict:
    """The gateway module's literal top-level constants, read with ast (nothing imported)."""
    out = {}
    for node in ast.parse(GATEWAY.read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return out


class FixtureTests(unittest.TestCase):
    def test_requests_cover_the_api_shapes(self) -> None:
        names = {c["name"] for c in load("prompts.json")["cases"]}
        for want in ("chat_thinking_enabled", "chat_thinking_disabled", "chat_effort_minimal", "chat_effort_medium",
                     "chat_effort_xhigh", "chat_ctk_thinking_true", "chat_ctk_effort_only",
                     "chat_ctk_thinking_false_top_level_effort", "chat_max_completion_tokens",
                     "chat_max_tokens_over_max_completion_tokens", "chat_tools_history_thinking",
                     "chat_tool_choice_required", "chat_json_schema", "chat_regex", "chat_prefix",
                     "chat_special_spellings", "chat_tool_result_images", "msg_thinking_adaptive_effort_medium",
                     "msg_tool_result_image", "resp_developer_instructions", "resp_input_text_parts",
                     "resp_special_spellings"):
            self.assertIn(want, names)
        self.assertEqual({c["protocol"] for c in load("fallbacks.json")["cases"]}, {"chat", "messages", "responses"})

    def test_streams_cover_the_output_paths(self) -> None:
        cases = load("streams.json")["cases"]
        sizes = {len(chunk) for c in cases for chunk in c["chunks"]}
        self.assertEqual(max(sizes), 6)
        self.assertTrue({1, 5, 6} <= sizes)
        self.assertTrue(any(c["consumed"] < len(c["chunks"]) for c in cases), "a stop sequence that ends early")
        self.assertTrue(any(c["finish"] == "length" and "tool" in c["name"] for c in cases))
        self.assertTrue(any(c["logprobs"] for c in cases) and any(c["cached"] for c in cases))
        self.assertEqual({(c["protocol"], c["stream"]) for c in cases},
                         {(p, s) for p in ("chat", "messages", "responses") for s in (False, True)})


class SourceTests(unittest.TestCase):
    def test_top_level_imports_leave_out_vllm_torch_and_the_web_stack(self) -> None:
        tree = ast.parse(GATEWAY.read_text())
        mods = {a.name.split(".")[0] for n in tree.body if isinstance(n, ast.Import) for a in n.names}
        mods |= {n.module.split(".")[0] for n in tree.body if isinstance(n, ast.ImportFrom)}
        self.assertEqual(mods - set(sys.stdlib_module_names), {"deepseek_recipe", "constraints", "tool_calls"})

    def test_env_names_and_startup_marker(self) -> None:
        consts = module_constants()
        envs = {v for k, v in consts.items() if k.startswith("ENV_")}
        self.assertEqual(envs, {"DSV41_GATEWAY_UPSTREAM", "DSV41_GATEWAY_STRICT", "DSV41_GATEWAY_BLOCK_PRIVATE_URLS",
                                "DSV41_GATEWAY_MAX_MODEL_LEN", "DSV41_GATEWAY_TOKEN_WORKERS"})
        self.assertEqual(set(re.findall(r"DSV41_[A-Z_]+", GATEWAY.read_text())), envs)
        self.assertEqual(consts["LOG_ENGAGED"], "dsv41-gateway: engaged deepseek-recipe")

    def test_fallback_fields_are_the_spec_list(self) -> None:
        self.assertEqual(set(module_constants()["FALLBACK_FIELDS"]), {
            "continue_final_message", "add_generation_prompt", "chat_template", "documents", "structured_outputs",
            "guided_json", "guided_regex", "guided_choice", "guided_grammar", "guided_decoding_backend",
            "prompt_logprobs", "echo", "vllm_xargs", "mm_processor_kwargs", "media_io_kwargs", "return_token_ids",
            "return_tokens_as_token_ids", "logits_processors", "bad_words", "allowed_token_ids",
            "truncate_prompt_tokens", "stop_token_ids", "skip_special_tokens", "include_stop_str_in_output",
            "spaces_between_special_tokens",
            # review: fields this vLLM honours that the API path would drop
            "previous_response_id", "conversation", "logit_bias", "thinking_token_budget", "include_reasoning",
            "add_special_tokens", "repetition_detection", "logprob_token_ids", "return_token_offsets",
            "return_prompt_text", "return_assistant_tokens_mask", "use_beam_search", "length_penalty", "cache_salt"})


def vllm_logprob(tok: int, entry: list, k: int) -> dict:
    """One token's logprobs as /inference/v1/generate streams them for sampling_params.logprobs = k: the
    sampled token first, then the top k, deduplicated, cut at max(k, 1) (serving.py _create_tokens_logprobs)."""
    lp, ranked = entry
    alts = {tok: lp}
    for t, alt_lp in ranked[:k]:
        alts.setdefault(t, alt_lp)
    return {"token": f"token_id:{tok}", "logprob": lp, "bytes": None,
            "top_logprobs": [{"token": f"token_id:{t}", "logprob": v, "bytes": None}
                             for t, v in list(alts.items())[:max(k, 1)]]}


async def vllm_events(case: dict, greq: dict, read: list):
    """A stream fixture as vLLM's token stream (stream_options.include_usage, prompt-tokens-details)."""
    k, pos = greq["sampling_params"].get("logprobs"), 0
    for i, ids in enumerate(case["chunks"]):
        read.append(i)
        lps = None
        if k is not None:
            lps = {"content": [vllm_logprob(t, case["logprobs"][pos + j], k) for j, t in enumerate(ids)]}
        pos += len(ids)
        last = i == len(case["chunks"]) - 1
        yield {"request_id": greq["request_id"], "choices": [{
            "index": 0, "logprobs": lps, "finish_reason": case["finish"] if last else None, "token_ids": ids,
            "routed_experts": None, "sampling_mask": None}], "usage": None}
    n = sum(map(len, case["chunks"]))
    yield {"request_id": greq["request_id"], "choices": [], "usage": {
        "prompt_tokens": case["prompt_tokens"], "total_tokens": case["prompt_tokens"] + n, "completion_tokens": n,
        "prompt_tokens_details": {"cached_tokens": case["cached"]}}}


async def listed(*events):
    for ev in events:
        yield ev


@unittest.skipUnless(have_wheel() and TOKENIZER.is_file(),
                     f"needs deepseek_recipe on PYTHONPATH and the pack tokenizer ({TOKENIZER})")
class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        sys.path.insert(0, str(GATEWAY.parent))
        import dsv41_gateway as G

        cls.G = G
        cls.gw = G.Gateway(str(TOKENIZER), SERVED)
        cls.strict = G.Gateway(str(TOKENIZER), SERVED, strict=True)

    def prepare(self, case: dict, gw=None):
        return asyncio.run((gw or self.gw).prepare(case["protocol"], json.loads(json.dumps(case["body"]))))

    def test_prompts_match_the_api(self) -> None:
        for c in load("prompts.json")["cases"]:
            with self.subTest(c["name"]):
                p = self.prepare(c)
                sp, conv = p.greq["sampling_params"], p.converted.conversation
                self.assertEqual(p.greq["token_ids"], c["ids"])
                self.assertEqual((sp["max_tokens"], sp["temperature"], sp["top_p"], p.n_images, p.prompt_tokens),
                                 (c["max_tokens"], c["temperature"], c["top_p"], c["n_images"], c["prompt_tokens"]))
                self.assertEqual((conv.thinking_mode, conv.reasoning_effort), (c["thinking"], c["effort"]))
                if not c["n_images"]:  # the pack spells the image placeholder <｜deepseek_image｜>
                    self.assertEqual(p.prompt, c["prompt"])

    def test_generate_request(self) -> None:
        cases = {c["name"]: c for c in load("prompts.json")["cases"]}
        p = self.prepare(cases["chat_stop_max_tokens"])
        self.assertEqual(p.greq["request_id"], p.id)
        self.assertEqual((p.greq["model"], p.greq["stream"], p.greq["stream_options"]),
                         (SERVED, True, {"include_usage": True}))
        self.assertEqual(p.greq["sampling_params"], {"max_tokens": 77, "temperature": 1.0, "top_p": 1.0,
                                                     "detokenize": False})  # stop strings stay in the processor
        self.assertEqual(p.converted.parsing_options.stop_sequences, ["323", "\n\n"])
        self.assertEqual(self.prepare(cases["chat_vllm_noop_fields"]).greq["sampling_params"]["top_k"], 20)
        self.assertEqual(self.prepare(cases["chat_sampling"]).greq["sampling_params"]["seed"], 7)
        self.assertEqual(self.prepare(cases["chat_logprobs"]).greq["sampling_params"]["logprobs"], 4)
        self.assertEqual(self.prepare(cases["msg_sampling_stops"]).greq["sampling_params"]["top_k"], 5)

    def test_images_follow_the_placeholders(self) -> None:
        case = next(c for c in load("prompts.json")["cases"] if c["name"] == "chat_tool_result_images")
        parts = self.prepare(case).greq["content_parts"]
        got = [base64.b64decode(p["url"].split(",", 1)[1]) for p in parts]
        # Tool results arrive b then a; the prompt renders them in call order a (red) then b (blue).
        self.assertEqual(got, [base64.b64decode(u.split(",", 1)[1]) for u in (fx.RED, fx.BLUE)])

    def test_low_detail_image_bytes_match_token_budget_and_context(self):
        d = self.G.d
        for protocol, width, height, count in (("chat", 1024, 1024, 184), ("responses", 1920, 1080, 192)):
            with self.subTest(protocol=protocol):
                url = fx.png(width, height, (20, 120, 250))
                if protocol == "chat":
                    item = {"type": "image_url", "image_url": {"url": url, "detail": "low"}}
                    body = {"messages": [{"role": "user", "content": [item]}], "max_tokens": 1}
                else:
                    item = {"type": "input_image", "image_url": url, "detail": "low"}
                    body = {"input": [{"role": "user", "content": [item]}], "max_output_tokens": 1}
                case = {"protocol": protocol, "body": {"model": SERVED, **body}}
                prep = self.prepare(case, self.strict)
                self.assertEqual(prep.prompt_tokens - len(prep.greq["token_ids"]) + 1, count)
                blob = self.G.data_url_bytes(prep.greq["content_parts"][0]["url"])
                # The token endpoint gets bytes without a detail flag.
                actual = self.gw.resolver.resolve([d.BytesImageSource(blob)], d.ImageQuota())
                self.assertEqual(actual.image_token_adjustment() + 1, count)
                # The processor needs a possible pad in addition to the API count.
                with patch.object(self.strict, "max_model_len", prep.prompt_tokens + 1):
                    self.assertEqual(self.prepare(case, self.strict).context_error.status, 400)
                with patch.object(self.strict, "max_model_len", prep.prompt_tokens + 2):
                    self.assertIsNone(self.prepare(case, self.strict).context_error)

    def test_1214_image_prompt_fits_context_exactly(self):
        gw = self.G.Gateway(str(TOKENIZER), SERVED, strict=True, vision_no_pad=True)
        wide = fx.png(3024, 588, (30, 100, 198))  # 14 rows of 72 patches plus newlines and two delimiters
        for images, lengths in (((wide,), (1024,)), ((fx.RED, wide, fx.RED), (194, 1024, 194))):
            with self.subTest(lengths=lengths):
                parts = [{"type": "image_url", "image_url": {"url": u}} for u in images]
                case = {"protocol": "chat", "body": {"model": SERVED, "max_tokens": 1,
                        "messages": [{"role": "user", "content": parts}]}}
                prep = self.prepare(case, gw)
                ids = prep.greq["token_ids"]
                self.assertEqual(ids.count(129264), len(images))
                expected = len(ids) + sum(lengths) - len(images)
                self.assertEqual(prep.prompt_tokens, expected)
                with patch.object(gw, "max_model_len", expected + 1):
                    exact = self.prepare(case, gw)
                    self.assertIsNone(exact.context_error)
                    self.assertEqual(exact.greq["sampling_params"]["max_tokens"], 1)
                with patch.object(gw, "max_model_len", expected):
                    self.assertEqual(self.prepare(case, gw).context_error.status, 400)

    def test_data_url_variants_preserve_low_orientation_and_original_bytes(self):
        from urllib.parse import quote

        G = self.G
        raw = self.oriented_image(6, mode="RGBA")
        encoded = base64.b64encode(raw).decode()
        escaped = quote(encoded, safe="").replace("i", "%69", 1)
        variants = (";base64," + encoded, "; base64," + encoded, ";base64," + escaped,
                    ";base64," + encoded.rstrip("=") + "#preview")
        gw = G.Gateway(str(TOKENIZER), SERVED, strict=True, vision_no_pad=True)
        for protocol in ("chat", "responses"):
            for suffix in variants:
                with self.subTest(protocol=protocol, index=variants.index(suffix)):
                    url = "data:image/png" + suffix
                    if protocol == "chat":
                        parts = [{"type": "image_url", "image_url": {"url": url, "detail": detail}}
                                 for detail in ("low", "high")]
                        body = {"messages": [{"role": "user", "content": parts}], "max_tokens": 1}
                    else:
                        parts = [{"type": "input_image", "image_url": url, "detail": detail}
                                 for detail in ("low", "high")]
                        body = {"input": [{"role": "user", "content": parts}], "max_output_tokens": 1}
                    prep = self.prepare({"protocol": protocol, "body": {"model": SERVED, **body}}, gw)
                    low, high = [G.data_url_bytes(p["url"]) for p in prep.greq["content_parts"]]
                    self.assertEqual(high, raw)
                    self.assertEqual(G._image_layout(low), (322, 966, 1))
                    self.assertEqual(prep.prompt_tokens, len(prep.greq["token_ids"]) + 2 * (209 - 1))

    def test_1214_context_uses_the_forwarded_image_grid(self):
        gw = self.G.Gateway(str(TOKENIZER), SERVED, strict=True, vision_no_pad=True)
        # High detail keeps the raw 42 x 1722 PNG. The resolver's copy uses
        # 254 positions, but the pinned processor assigns the original 251.
        for width, height, detail, expected in ((42, 1722, "auto", 251), (1722, 42, "high", 170),
                                                 (42, 2478, "high", 302), (42, 1722, "low", 257)):
            with self.subTest(width=width, height=height, detail=detail):
                url = fx.png(width, height, (120, 80, 40))
                item = {"type": "image_url", "image_url": {"url": url, "detail": detail}}
                case = {"protocol": "chat", "body": {"model": SERVED, "max_tokens": 1,
                        "messages": [{"role": "user", "content": [item]}]}}
                prep = self.prepare(case, gw)
                cost = len(prep.greq["token_ids"]) + expected - 1
                self.assertEqual(prep.prompt_tokens, cost)
                forwarded = self.G.data_url_bytes(prep.greq["content_parts"][0]["url"])
                self.assertEqual(forwarded == self.G.data_url_bytes(url), detail != "low")
                with patch.object(gw, "max_model_len", cost + 1):
                    self.assertIsNone(self.prepare(case, gw).context_error)
                with patch.object(gw, "max_model_len", cost):
                    self.assertEqual(self.prepare(case, gw).context_error.status, 400)

    def test_1214_grid_rounding(self):
        for size, count in (((32, 24), 194), ((588, 3024), 940), ((3024, 588), 1024),
                            ((3025, 589), 1010), ((4096, 1400), 974), ((5120, 1920), 990),
                            ((1, 50000), 1024), ((50000, 1), 1024)):
            self.assertEqual(self.G._grid_tokens_1214(*size), count, size)

    def test_1214_orientation_matches_vllm_without_rewriting_pixels(self):
        import struct
        import zlib

        from PIL import Image

        raw = self.G.data_url_bytes(fx.png(42, 1722, (41, 107, 23)))
        self.assertEqual(self.G._image_tokens_1214(raw), 251)
        orientation = Image.Exif()
        orientation[274] = 6
        tag = b"eXIf" + orientation.tobytes().removeprefix(b"Exif\x00\x00")
        chunk = struct.pack(">I", len(tag) - 4) + tag + struct.pack(">I", zlib.crc32(tag))
        for marker in (b"IDAT", b"IEND"):
            offset = raw.index(marker) - 4
            data = raw[:offset] + chunk + raw[offset:]
            self.assertEqual(self.G._image_tokens_1214(data), 170)

    @staticmethod
    def oriented_image(orientation, fmt="PNG", mode="RGB", *, late=False):
        from PIL import Image

        # Asymmetric in both axes, with partially transparent and dark regions.
        image = Image.new("RGBA", (320, 104), "white")
        image.paste((0, 20, 90, 155), (40, 13, 200, 34))
        image.paste((150, 20, 70, 255), (200, 52, 240, 78))
        image.paste((30, 170, 100, 60), (0, 57, 64, 104))
        if mode == "I;16":
            image = image.convert("L").point(lambda x: x * 257, mode="I")
        exif = Image.Exif()
        exif[274] = orientation
        out = io.BytesIO()
        image.convert(mode).save(out, fmt, exif=exif)
        blob = out.getvalue()
        if late:
            start = blob.index(b"eXIf") - 4
            end = start + 12 + int.from_bytes(blob[start:start + 4], "big")
            blob = blob[:start] + blob[end:-12] + blob[start:end] + blob[-12:]
        return blob

    def test_low_detail_exif_pixels_and_cost(self):
        from PIL import Image

        G, d = self.G, self.G.d
        self.assertEqual(d.__version__, "0.2.0", "recheck orientation behavior for a new wheel")
        gw = G.Gateway(str(TOKENIZER), SERVED, strict=True, vision_no_pad=True)
        op = Image.Transpose
        transforms = (None, None, op.FLIP_LEFT_RIGHT, op.ROTATE_180, op.FLIP_TOP_BOTTOM,
                      op.TRANSPOSE, op.ROTATE_270, op.TRANSVERSE, op.ROTATE_90)
        for fmt, mode, orientations, late in (
                ("PNG", "RGB", range(1, 9), False), ("PNG", "RGB", (6, 8), True),
                ("JPEG", "RGB", (2, 6), False), ("WEBP", "RGB", (4, 7), False),
                ("PNG", "RGBA", (5,), False), ("PNG", "L", (3,), False), ("PNG", "I;16", (8,), False)):
            upright = self.oriented_image(1, fmt, mode)
            baseline = gw.resolver.resolve([d.BytesImageSource(upright, "low")], d.ImageQuota()).images[0]
            for orientation in orientations:
                with self.subTest(fmt=fmt, mode=mode, orientation=orientation, late=late):
                    raw = self.oriented_image(orientation, fmt, mode, late=late)
                    source = d.BytesImageSource(raw, "low")
                    # A change here could mean the resolver already rotates its output.
                    direct = gw.resolver.resolve([source], d.ImageQuota()).images[0]
                    self.assertEqual(direct.data, baseline.data)
                    adjust, parts = gw.images([source])
                    forwarded = G.data_url_bytes(parts[0]["url"])
                    with Image.open(io.BytesIO(direct.data)) as thumb, Image.open(io.BytesIO(forwarded)) as actual:
                        self.assertIsNone(thumb.getexif().get(274))
                        self.assertIsNone(actual.getexif().get(274))
                        want = thumb if orientation == 1 else thumb.transpose(transforms[orientation])
                        self.assertEqual((actual.size, actual.mode), (want.size, want.mode))
                        self.assertEqual(actual.tobytes(), want.tobytes())
                        self.assertEqual(adjust + 1, G._grid_tokens_1214(*want.size))
                    if orientation == 1:
                        self.assertEqual(forwarded, direct.data)

    def test_low_detail_exif_mixed_sources(self):
        G, d = self.G, self.G.d
        raw = self.oriented_image(6, late=True)
        url = "data:image/png;base64," + base64.b64encode(raw).decode()
        inputs = [d.DataUrlImageSource(url, "low"), d.UrlImageSource("https://example.test/a", "low"),
                  d.BytesImageSource(raw, "original"), d.BytesImageSource(raw, "auto"), d.BytesImageSource(raw, "high")]
        gw = G.Gateway(str(TOKENIZER), SERVED, strict=True, vision_no_pad=True)
        with patch.object(gw, "fetcher") as fetcher:
            fetcher.fetch.return_value = raw
            adjust, parts = gw.images(inputs)
            fetcher.fetch.assert_called_once_with("https://example.test/a")
        blobs = [G.data_url_bytes(p["url"]) for p in parts]
        self.assertEqual(blobs[0], blobs[1])
        self.assertEqual(blobs[2:], [raw] * 3)
        self.assertEqual(adjust, sum(G._image_tokens_1214(b) - 1 for b in blobs))
        legacy, _ = self.strict.images(inputs[:1])
        self.assertEqual(legacy + 1, G._image_tokens_1214(blobs[0]))

    def test_low_detail_exif_context(self):
        gw = self.G.Gateway(str(TOKENIZER), SERVED, strict=True, vision_no_pad=True)
        raw = self.oriented_image(6, late=True)
        url = "data:image/png;base64," + base64.b64encode(raw).decode()
        for protocol in ("chat", "responses"):
            if protocol == "chat":
                item = {"type": "image_url", "image_url": {"url": url, "detail": "low"}}
                body = {"messages": [{"role": "user", "content": [item]}], "max_tokens": 1}
            else:
                item = {"type": "input_image", "image_url": url, "detail": "low"}
                body = {"input": [{"role": "user", "content": [item]}], "max_output_tokens": 1}
            case = {"protocol": protocol, "body": {"model": SERVED, **body}}
            prep = self.prepare(case, gw)
            # Low 966 x 322 storage becomes 322 x 966, increasing image cost from 194 to 209.
            tokens = len(prep.greq["token_ids"]) - 1 + 209
            self.assertEqual(prep.prompt_tokens, tokens)
            with patch.object(gw, "max_model_len", tokens + 1):
                self.assertIsNone(self.prepare(case, gw).context_error)
            with patch.object(gw, "max_model_len", tokens):
                self.assertEqual(self.prepare(case, gw).context_error.status, 400)

    def test_png_text_orientation_for_repeated_low_and_high(self):
        from PIL import Image, PngImagePlugin

        G, d = self.G, self.G.d
        gw = G.Gateway(str(TOKENIZER), SERVED, strict=True, vision_no_pad=True)
        with Image.open(io.BytesIO(self.oriented_image(1, mode="RGBA"))) as source:
            image = source.copy()
            image.info.clear()
        for key, chunk, turn in (("XML:com.adobe.xmp", b"iTXt", 6), ("Raw profile type exif", b"zTXt", 2)):
            info = PngImagePlugin.PngInfo()
            if turn == 6:
                info.add_itxt(key, '<rdf:Description xmlns:tiff="http://ns.adobe.com/tiff/1.0/" tiff:Orientation="6"/>')
                transform, positions = Image.Transpose.ROTATE_270, 209
            else:
                exif = Image.Exif()
                exif[274] = turn
                data = exif.tobytes()
                info.add_text(key, f"\nexif\n{len(data)}\n{data.hex()}", zip=True)
                transform, positions = Image.Transpose.FLIP_LEFT_RIGHT, 194
            out = io.BytesIO()
            image.save(out, "PNG", pnginfo=info)
            blob = out.getvalue()
            self.assertNotIn(b"eXIf", blob)
            start = blob.index(chunk) - 4
            end = start + 12 + int.from_bytes(blob[start:start + 4], "big")
            late = blob[:start] + blob[end:-12] + blob[start:end] + blob[-12:]
            for raw in (blob, late):
                with self.subTest(key=key, late=raw == late):
                    sources = [d.BytesImageSource(raw, detail) for detail in ("low", "high", "low")]
                    adjust, parts = gw.images(sources)
                    low, high, again = [G.data_url_bytes(p["url"]) for p in parts]
                    self.assertEqual((high, again), (raw, low))
                    self.assertEqual(adjust + 3, 3 * positions)
                    direct = gw.resolver.resolve(sources[:1], d.ImageQuota()).images[0]
                    with Image.open(io.BytesIO(direct.data)) as before, Image.open(io.BytesIO(low)) as after:
                        want = before.transpose(transform)
                        self.assertEqual((after.size, after.mode), (want.size, want.mode))
                        self.assertEqual(after.tobytes(), want.tobytes())
                        self.assertIsNone(after.getexif().get(274))

    def test_low_detail_exif_guards(self):
        G, d = self.G, self.G.d
        tagged = self.oriented_image(7)
        untouched = d.ImageInfo(tagged, 320, 104)
        self.assertIs(G._orient_low(tagged, untouched), untouched)
        bad = self.oriented_image(9)
        thumb = self.gw.resolver.resolve([d.BytesImageSource(bad, "low")], d.ImageQuota()).images[0]
        self.assertIs(G._orient_low(bad, thumb), thumb)
        with patch.object(d, "__version__", "unknown"):
            self.assertIs(G._orient_low(tagged, thumb), thumb)
        with patch("PIL.Image.Image.getexif", side_effect=SyntaxError("invalid EXIF")):
            self.assertIs(G._orient_low(tagged, thumb), thumb)
        with self.assertRaises(G.ApiError):
            self.strict.images([d.BytesImageSource(b"not an image", "low")])

    def test_only_explicit_low_detail_changes_original_image_bytes(self):
        d = self.G.d
        original = self.G.data_url_bytes(fx.BLUE)
        sources = [d.BytesImageSource(original, mode) for mode in ("auto", "low", "original", "high")]
        sources.append(d.DataUrlImageSource(fx.RED))
        _, parts = self.gw.images(sources)
        blobs = [self.G.data_url_bytes(part["url"]) for part in parts]
        self.assertEqual(blobs[0], original)
        self.assertNotEqual(blobs[1], original)
        self.assertEqual(blobs[2:], [original, original, self.G.data_url_bytes(fx.RED)])

    def test_fallbacks_and_strict_errors(self) -> None:
        for c in load("fallbacks.json")["cases"]:
            with self.subTest(c["name"]):
                with self.assertRaises(self.G.Fallback):
                    self.prepare(c)
                if c["api_error"] is None:  # vLLM-only fields: vLLM serves them in strict mode too
                    with self.assertRaises(self.G.Fallback):
                        self.prepare(c, self.strict)
                    continue
                with self.assertRaises(self.G.ApiError) as err:
                    self.prepare(c, self.strict)
                self.assertEqual((err.exception.status, err.exception.body),
                                 (c["api_error"]["status"], c["api_error"]["body"]))

    def test_streams_match_the_api(self) -> None:
        for c in load("streams.json")["cases"]:
            with self.subTest(c["name"]):
                p, read = self.prepare(c), []

                async def run():
                    events = vllm_events(c, p.greq, read)
                    if c["stream"]:
                        return [fx.normalize(f, p.id) async for f in self.gw.sse_frames(self.G.Reply(p), events)]
                    return fx.normalize(await self.gw.full_body(self.G.Reply(p), events), p.id)

                got = asyncio.run(run())
                self.assertEqual(got, c["frames"] if c["stream"] else c["response"])
                self.assertEqual(len(read), c["consumed"], "chunks read from vLLM")

    def test_vllm_errors_take_the_api_error_shape(self) -> None:
        G = self.G
        err = G.upstream_error(422, {"detail": [{"msg": "bad top_k"}]})
        self.assertEqual((err.status, err.body["error"]["type"], err.body["error"]["code"]),
                         (400, "invalid_request_error", "invalid_request_error"))
        self.assertIn("bad top_k", err.body["error"]["message"])
        err = G.upstream_error(503, "Service Unavailable")
        self.assertEqual((err.status, err.body), (503, G.error_body("Service Unavailable", "internal_error")))
        vllm_err = {"error": {"message": "grammar rejected", "type": "BadRequestError", "param": None, "code": 400}}
        with self.assertRaises(G.ApiError) as ctx:
            asyncio.run(G.Gateway.first_event(listed(vllm_err)))
        self.assertEqual((ctx.exception.status, ctx.exception.body), (400, G.error_body("grammar rejected")))

        async def drain():
            stream = await G.Gateway.first_event(listed({"choices": [{"token_ids": [16]}]}))
            return [ev async for ev in stream]

        self.assertEqual(asyncio.run(drain()), [{"choices": [{"token_ids": [16]}]}])
        case = next(c for c in load("streams.json")["cases"] if c["name"] == "chat_text_stream")
        p = self.prepare(case)
        tokens = {"choices": [{"index": 0, "logprobs": None, "finish_reason": None, "token_ids": [16]}]}
        failed = {"error": {"message": "engine died", "type": "InternalServerError", "param": None, "code": 500}}

        async def frames():
            return [f async for f in self.gw.sse_frames(G.Reply(p), listed(tokens, failed))]

        got = asyncio.run(frames())
        self.assertEqual(json.loads(got[-1][len("data: "):]), G.error_body("engine died", "internal_error"))
        self.assertTrue(got[0].startswith('data: {"id":"chatcmpl-'))
        with self.assertRaises(G.ApiError):
            prep = self.prepare({**case, "body": {**case["body"], "stream": False}})
            asyncio.run(self.gw.full_body(G.Reply(prep), listed(tokens, failed)))

    def test_context_limit_is_carried_to_the_route(self) -> None:
        gw = self.G.Gateway(str(TOKENIZER), SERVED, max_model_len=64)
        body = {"model": SERVED, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 64}
        p = asyncio.run(gw.prepare("chat", body))
        self.assertEqual(p.context_error.status, 400)
        self.assertIn("maximum context length is 64 tokens", p.context_error.body["error"]["message"])
        self.assertIsNone(gw.render_info(p)["max_tokens"])
        self.assertIsNone(asyncio.run(self.gw.prepare("chat", dict(body))).context_error)

    def test_structured_outputs_come_from_constraints(self) -> None:
        G = self.G
        body = {"model": SERVED, "messages": [{"role": "user", "content": "Reply in JSON"}],
                "response_format": {"type": "json_object"}, "thinking": {"type": "disabled"}}
        self.assertEqual(asyncio.run(self.gw.prepare("chat", dict(body))).greq["sampling_params"]["structured_outputs"],
                         {"json": "{}"})  # the API's json_object: any JSON value
        real = G.structured_outputs_for
        try:
            G.structured_outputs_for = lambda converted, *, thinking, parallel: G.FALLBACK
            with self.assertRaises(G.Fallback):
                asyncio.run(self.gw.prepare("chat", dict(body)))
        finally:
            G.structured_outputs_for = real

    def test_helpers(self) -> None:
        G = self.G
        vllm = [vllm_logprob(5, [-0.5, [[7, -0.1], [5, -0.5], [9, -0.7], [3, -0.9]]], 3),
                vllm_logprob(4, [-2.0, [[7, -0.1], [8, -0.2], [9, -0.3]]], 3)]
        self.assertEqual(G.api_logprobs([dict(e) for e in vllm], 2), [(-0.5, [(7, -0.1), (5, -0.5)]),
                                                                       (-2.0, [(7, -0.1), (8, -0.2)])])
        self.assertEqual(G.api_logprobs(vllm[:1], 0), [(-0.5, [])])
        self.assertEqual(G.data_url_bytes("data:image/png;base64,aGVs\nbG8"), b"hello")
        self.assertEqual(G.data_url_bytes("data:text/plain,a%20b"), b"a b")
        for address, ok in (("8.8.8.8", True), ("2001:4860:4860::8888", True), ("127.0.0.1", False),
                            ("10.0.0.1", False), ("169.254.169.254", False), ("100.64.0.1", False),
                            ("224.0.0.1", False), ("::ffff:127.0.0.1", False), ("::1", False), ("fe80::1", False)):
            self.assertEqual(G.public_address("h", address), ok, address)
        self.assertIsNone(G.fallback_reason({"echo": False, "add_generation_prompt": True, "stop_token_ids": [],
                                             "skip_special_tokens": True, "documents": None}))
        self.assertEqual(G.fallback_reason({"add_generation_prompt": False}), "vLLM field add_generation_prompt")

    def test_chat_shim_keeps_todays_meaning(self) -> None:
        on, off = {"type": "enabled"}, {"type": "disabled"}
        for ctk, top, want in (
                ({"enable_thinking": False, "thinking": True}, {}, {"thinking": on}),  # vLLM ORs the switches
                ({"thinking": True}, {}, {"thinking": on}),  # effort: the API default (75)
                ({"thinking": True, "reasoning_effort": "low"}, {}, {"thinking": on, "reasoning_effort": "low"}),
                ({"reasoning_effort": "high"}, {}, {"thinking": off, "reasoning_effort": "high"}),  # no switch: off
                ({"thinking": True, "reasoning_effort": "none"}, {}, {"thinking": off, "reasoning_effort": "none"}),
                ({"thinking": False}, {"reasoning_effort": "high"}, {"reasoning_effort": "high"}),  # API meaning
                ({"thinking": True, "reasoning_effort": "max"}, {"thinking": off},
                 {"thinking": off, "reasoning_effort": "max"})):
            body = {**top, "chat_template_kwargs": ctk}
            self.assertIsNone(self.G.shim_chat(body), ctk)
            self.assertEqual(body, want, (ctk, top))
        self.assertIn("chat_template_kwargs", self.G.shim_chat({"chat_template_kwargs": {"thinking": "no"}}))
        for body, want in (({"max_completion_tokens": 9}, 9), ({"max_tokens": 5, "max_completion_tokens": 9}, 5),
                           ({"max_tokens": None, "max_completion_tokens": 9}, 9), ({}, None)):
            self.assertIsNone(self.G.shim_chat(body))
            self.assertEqual(body.get("max_tokens"), want)

    def test_events_after_a_pending_first_event(self) -> None:
        G = self.G

        async def drain(outcome):
            first = asyncio.get_running_loop().create_future()
            setter = first.set_exception if isinstance(outcome, BaseException) else first.set_result
            asyncio.get_running_loop().call_later(0.01, setter, outcome)
            return [ev async for ev in G.events_after(first)]

        self.assertEqual(asyncio.run(drain(listed({"a": 1}, {"b": 2}))), [{"a": 1}, {"b": 2}])
        with self.assertRaises(G.ApiError):
            asyncio.run(drain(G.ApiError(400, G.error_body("late rejection"))))

    def test_broken_upstream_streams_end_with_a_502(self) -> None:  # review 4, 5
        G = self.G
        case = next(c for c in load("streams.json")["cases"] if c["name"] == "chat_text_stream")
        tokens = {"choices": [{"index": 0, "logprobs": None, "finish_reason": None, "token_ids": [16]}]}
        usage = {"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 1, "total_tokens": 12}}
        aborted = {"choices": [{"index": 0, "logprobs": None, "finish_reason": "abort", "token_ids": [16]}]}

        async def lines(*items):
            for line in items:
                yield line

        async def parse(*items):
            return [ev async for ev in G.sse_events(lines(*items))]

        compact = "data:" + json.dumps(tokens)
        self.assertEqual(asyncio.run(parse(": keepalive", compact, "data:[DONE]", compact)), [tokens])
        for bad in ("data: {not json", "data: 5", "data:{not json"):
            with self.assertRaises(G.ApiError) as ctx:
                asyncio.run(parse("data: {}", bad))
            self.assertEqual((ctx.exception.status, ctx.exception.body["error"]["type"]), (502, "internal_error"))
        with self.assertRaises(G.ApiError) as ctx:  # no event at all
            asyncio.run(G.Gateway.first_event(listed()))
        self.assertEqual(ctx.exception.status, 502)
        for events in ((tokens, usage), (aborted, usage)):  # no stop or length finish: an engine abort
            p = self.prepare(case)
            got = asyncio.run(self._frames(p, listed(*events)))
            self.assertEqual(json.loads(got[-1][len("data: "):])["error"]["type"], "internal_error")
            self.assertIn("without a stop or length finish", got[-1])
            with self.assertRaises(G.ApiError) as ctx:
                prep = self.prepare({**case, "body": {**case["body"], "stream": False}})
                asyncio.run(self.gw.full_body(G.Reply(prep), listed(*events)))
            self.assertEqual(ctx.exception.status, 502)
        # A malformed event shape becomes the API-shaped error frame, not a cut stream.
        p = self.prepare({**case, "body": {**case["body"], "logprobs": True}})
        got = asyncio.run(self._frames(p, listed(tokens)))
        self.assertEqual(json.loads(got[-1][len("data: "):])["error"]["type"], "internal_error")

    async def _frames(self, prep, events):
        return [f async for f in self.gw.sse_frames(self.G.Reply(prep), events)]

    @staticmethod
    def _tool_body(protocol, parallel=True):
        body = {"model": SERVED, "messages": [{"role": "user", "content": fx.W}], "tools": [fx.CHAT_TOOL]}
        if protocol == "messages":
            body.update(tools=[fx.MSG_TOOL], max_tokens=256,
                        tool_choice={"type": "auto", "disable_parallel_tool_use": not parallel})
        else:
            body["parallel_tool_calls"] = parallel
            if protocol == "responses":
                body.pop("messages")
                body.update(input=fx.W, tools=[fx.RESP_TOOL])
        return body

    @staticmethod
    def _calls(*cities):
        calls = "".join('<｜DSML｜ invoke name="get_weather">\n'
                        f'<｜DSML｜ parameter name="city" string="true">{city}</｜DSML｜ parameter>\n'
                        '</｜DSML｜ invoke>\n' for city in cities)
        return "\n\n<｜DSML｜ calls>\n" + calls + "</｜DSML｜ calls>"

    def _replay(self, output, *, protocol="chat", body=None, stream=False, chunk=1, finish="stop"):
        ids = self.gw.tokenizer.encode(output) if isinstance(output, str) else output
        if finish == "stop":
            ids = ids + [self.gw.eos]
        p = self.prepare({"protocol": protocol, "body": {**(body or self._tool_body(protocol)), "stream": stream}})
        case = {"chunks": [ids[i:i + chunk] for i in range(0, len(ids), chunk)], "finish": finish,
                "prompt_tokens": p.prompt_tokens, "cached": 6}
        events = vllm_events(case, p.greq, [])
        if not stream:
            return json.loads(asyncio.run(self.gw.full_body(self.G.Reply(p), events)))
        with contextlib.redirect_stderr(io.StringIO()):
            frames = asyncio.run(self._frames(p, events))
        return [json.loads(frame.split("data: ", 1)[1]) for frame in frames if frame != "data: [DONE]\n\n"]

    def test_orphan_dsml_fails_before_leaking_tool_markup(self):
        for protocol in ("chat", "messages", "responses"):
            for chunk in (1, 7, 1000):
                for output in ("Broken </｜DSML｜ calls>", "Broken:</｜DSML｜ invoke>",
                               '<｜DSML｜ parameter name="city" string="true">Paris</｜DSML｜ parameter>',
                               self._calls("Paris").replace("</｜DSML｜ calls>", '<｜DSML｜ parameter name="other"')):
                    with self.subTest(protocol=protocol, chunk=chunk, output=output):
                        with self.assertRaises(self.G.ApiError) as err:
                            self._replay(output, protocol=protocol, chunk=chunk)
                        self.assertEqual(err.exception.status, 503)
                        frames = self._replay(output, protocol=protocol, chunk=chunk, stream=True)
                        self.assertIn("retry", frames[-1]["error"]["message"])
                        self.assertNotIn("｜DSML｜", json.dumps(frames, ensure_ascii=False))

    def test_plain_bpe_dsml_survives_before_genuine_tool_call(self):
        encode = self.gw.tokenizer.encode
        ids = encode("Quoted </") + encode("｜DS") + encode("ML｜") + encode(" invoke>")
        self.assertNotIn(encode("｜DSML｜")[0], ids)
        ids += encode(self._calls("Paris"))
        for chunk in (1, 7, len(ids)):
            msg = self._replay(ids, chunk=chunk)["choices"][0]["message"]
            self.assertEqual(msg["content"], "Quoted </｜DSML｜ invoke>")
            self.assertEqual(json.loads(msg["tool_calls"][0]["function"]["arguments"]), {"city": "Paris"})
        body = {**self._tool_body("chat"), "tool_choice": "none"}
        raw = "Quoted </｜DSML｜ calls>"
        self.assertEqual(self._replay(raw, body=body)["choices"][0]["message"]["content"], raw)

    def test_tool_guard_honors_stop_before_orphan_in_same_delta(self):
        body = {**self._tool_body("chat"), "stop": ["STOP"]}
        for chunk in (1, 7, 1000):
            result = self._replay("Hello STOP </｜DSML｜ calls>", body=body, chunk=chunk)
            self.assertEqual(result["choices"][0]["message"]["content"], "Hello ")
            raw = "Label: </｜DSML｜ callsheet>"
            self.assertEqual(self._replay(raw, chunk=chunk)["choices"][0]["message"]["content"], raw)

    def test_single_call_and_parallel_mode_across_protocols(self):
        for protocol in ("chat", "messages", "responses"):
            with self.subTest(protocol=protocol):
                serial = self._tool_body(protocol, parallel=False)
                p = self.prepare({"protocol": protocol, "body": serial})
                tag = json.loads(p.greq["sampling_params"]["structured_outputs"]["structural_tag"])
                self.assertTrue(tag["format"]["tags"][0]["content"]["stop_after_first"])
                one, two = self._calls("Paris"), self._calls("Paris", "Rome")
                full = self._replay(one, body=serial, protocol=protocol)
                frames = self._replay(one, body=serial, protocol=protocol, stream=True)
                self.assertNotIn("error", frames[-1])
                if protocol == "responses":
                    self.assertIs(full["parallel_tool_calls"], False)
                    self.assertEqual(full["usage"]["input_tokens_details"]["cached_tokens"], 6)
                    for frame in frames:
                        if "response" in frame:
                            self.assertIs(frame["response"]["parallel_tool_calls"], False)
                # Even a malformed backend bypassing the grammar cannot emit a second call.
                with self.assertRaises(self.G.ApiError) as err:
                    self._replay(two, body=serial, protocol=protocol)
                self.assertEqual(err.exception.status, 503)
                events = self._replay(two, body=serial, protocol=protocol, stream=True)
                self.assertIn("retry", events[-1]["error"]["message"])
                self.assertNotIn("Rome", json.dumps(events))
                both = self._replay(two, protocol=protocol)
                if protocol == "chat":
                    calls = both["choices"][0]["message"]["tool_calls"]
                else:
                    calls = both["output" if protocol == "responses" else "content"]
                self.assertEqual(len(calls), 2)

    def test_undeclared_names_and_invalid_arguments_never_finish_successfully(self):
        invalid = ("broken", "NaN", "-Infinity", "1e999", "9" * 400, r'"\ud800"', '{"x":1,"x":2}')
        bad_calls = [self._calls("Paris").replace("get_weather", "undeclared")]
        bad_calls.extend(self._calls(value).replace('string="true"', 'string="false"') for value in invalid)
        for protocol in ("chat", "messages", "responses"):
            for chunk in (1, 7, 1000):
                for raw in bad_calls:
                    with self.subTest(protocol=protocol, chunk=chunk, raw=raw):
                        with self.assertRaises(self.G.ApiError) as err:
                            self._replay(raw, protocol=protocol, chunk=chunk)
                        self.assertEqual(err.exception.status, 503)
                        frames = self._replay(raw, protocol=protocol, chunk=chunk, stream=True)
                        self.assertIn("retry", frames[-1]["error"]["message"])
                        self.assertFalse(any(f.get("type") in ("response.completed", "message_stop")
                                             or any(c.get("finish_reason") for c in f.get("choices", ()))
                                             for f in frames))
                        self.assertNotIn("undeclared", json.dumps(frames))

    def test_named_choice_cannot_invoke_another_offered_tool(self):
        body = self._tool_body("chat")
        body["tools"].append({"type": "function", "function": {"name": "other"}})
        body["tool_choice"] = {"type": "function", "function": {"name": "get_weather"}}
        raw = self._calls("Paris").split(" calls>\n", 1)[1]  # the prompt already opens the block
        self.assertEqual(self._replay(raw, body=body)["choices"][0]["finish_reason"], "tool_calls")
        with self.assertRaises(self.G.ApiError):
            self._replay(raw.replace("get_weather", "other"), body=body)

    def test_required_tools_cannot_finish_with_only_prose_or_no_output(self):
        for protocol in ("chat", "messages", "responses"):
            body = self._tool_body(protocol)
            body["tool_choice"] = {"type": "any"} if protocol == "messages" else "required"
            for text in ("", "No call."):
                with self.subTest(protocol=protocol, output=text):
                    with self.assertRaises(self.G.ApiError) as err:
                        self._replay(text, protocol=protocol, body=body)
                    self.assertEqual(err.exception.status, 503)
                    frames = self._replay(text, protocol=protocol, body=body, stream=True)
                    self.assertIn("retry", frames[-1]["error"]["message"])
            with self.assertRaises(self.G.ApiError) as err:
                self.prepare({"protocol": protocol, "body": {**body, "tools": []}})
            self.assertEqual(err.exception.status, 400)

    def test_serial_argument_can_quote_an_invocation_and_length_can_truncate_it(self):
        value = '<｜DSML｜ invoke name="X">'
        for protocol in ("chat", "messages", "responses"):
            for chunk in (1, 7, 1000):
                with self.subTest(protocol=protocol, chunk=chunk):
                    kwargs = {"protocol": protocol, "body": self._tool_body(protocol, False), "chunk": chunk}
                    raw = self._calls(value)
                    full = self._replay(raw, **kwargs)
                    frames = self._replay(raw, stream=True, **kwargs)
                    self.assertNotIn("error", frames[-1])
                    partial = self._replay(raw.split("</｜DSML｜ parameter>")[0], finish="length", **kwargs)
                    if protocol == "chat":
                        args = json.loads(full["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
                        self.assertEqual(partial["choices"][0]["finish_reason"], "length")
                    elif protocol == "messages":
                        args = full["content"][0]["input"]
                        self.assertEqual(partial["stop_reason"], "max_tokens")
                    else:
                        args = json.loads(full["output"][0]["arguments"])
                        self.assertEqual(partial["status"], "incomplete")
                    self.assertEqual(args, {"city": value})

    def test_cache_accounting_never_edits_messages_tool_input(self):
        body = self._tool_body("messages")
        names = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        schema = {"type": "object", "properties": {k: {"type": "integer"} for k in names}}
        body["tools"] = [{**body["tools"][0], "input_schema": schema}]
        count = self.prepare({"protocol": "messages", "body": body}).prompt_tokens
        expected = dict(zip(names, (count, 0, 0)))
        fields = "".join(f'<｜DSML｜ parameter name="{k}" string="false">{v}</｜DSML｜ parameter>\n'
                         for k, v in expected.items())
        raw = '<｜DSML｜ calls>\n<｜DSML｜ invoke name="get_weather">\n' + fields + '</｜DSML｜ invoke>\n</｜DSML｜ calls>'
        out = self._replay(raw, body=body, protocol="messages")
        self.assertEqual(out["content"][0]["input"], expected)
        self.assertEqual(out["usage"]["cache_read_input_tokens"], 6)
        self.assertEqual(out["usage"]["input_tokens"], count - 6)

    def test_tool_can_end_reasoning_implicitly_or_explicitly(self):
        body = {**self._tool_body("chat", parallel=False), "thinking": {"type": "enabled"}}
        for sep in ("", "</think>"):
            text = "Think." + sep
            result = self._replay(text + self._calls("Paris"), body=body)
            self.assertEqual(result["choices"][0]["finish_reason"], "tool_calls")
            with self.assertRaises(self.G.ApiError) as err:
                self._replay(text + self._calls("Paris", "Rome"), body=body)
            self.assertEqual(err.exception.status, 503)
        with self.assertRaises(self.G.ApiError):
            self._replay("Plan.</think></｜DSML｜ invoke>", body=body)
        valid = self._replay("Plan.</｜DSML｜ invoke></think>Fine.", body=body)
        self.assertEqual(valid["choices"][0]["message"]["content"], "Fine.")

    def test_parallel_slots_resolve_identical_argument_wrappers_by_schema(self):
        literal = {"type": "object", "properties": {"arguments": {"type": "object"}}}
        second = {
            "chat": {"type": "function", "function": {"name": "literal", "parameters": literal}},
            "messages": {"name": "literal", "input_schema": literal},
            "responses": {"type": "function", "name": "literal", "parameters": literal},
        }
        city = {"city": "東京"}
        raw = self._calls("東京", "東京").replace('city" string="true">東京',
                                               'arguments" string="false">{"city":"東京"}')
        for protocol, extra in second.items():
            body = self._tool_body(protocol)
            body["tools"].append(extra)
            for flip in (False, True):
                output = raw.replace("get_weather", "literal", 1) if flip else "literal".join(raw.rsplit("get_weather", 1))
                expected = [city, {"arguments": city}]
                if flip:
                    expected.reverse()
                for chunk in (1, 7, 1000):
                    with self.subTest(protocol=protocol, chunk=chunk, flip=flip):
                        kwargs = {"body": body, "protocol": protocol, "chunk": chunk}
                        full = self._replay(output, **kwargs)
                        if protocol == "chat":
                            calls = full["choices"][0]["message"]["tool_calls"]
                            args = [json.loads(t["function"]["arguments"]) for t in calls]
                        elif protocol == "messages":
                            args = [t["input"] for t in full["content"]]
                        else:
                            args = [json.loads(t["arguments"]) for t in full["output"]]
                        self.assertEqual(args, expected)
                        frames = self._replay(output, stream=True, **kwargs)
                        deltas = ["", ""]
                        for i, frame in enumerate(frames):
                            if protocol == "chat":
                                for call in frame["choices"][0]["delta"].get("tool_calls", []):
                                    deltas[call["index"]] += call["function"]["arguments"]
                            elif protocol == "messages":
                                if frame["type"] == "content_block_delta":
                                    deltas[frame["index"]] += frame["delta"]["partial_json"]
                            else:
                                self.assertEqual(frame["sequence_number"], i)
                                if frame["type"] == "response.function_call_arguments.delta":
                                    deltas[frame["output_index"]] += frame["delta"]
                                elif frame["type"] == "response.function_call_arguments.done":
                                    self.assertEqual(json.loads(frame["arguments"]), expected[frame["output_index"]])
                                elif frame["type"] == "response.output_item.done":
                                    self.assertEqual(json.loads(frame["item"]["arguments"]), expected[frame["output_index"]])
                                elif frame["type"] == "response.completed":
                                    self.assertEqual([json.loads(t["arguments"]) for t in frame["response"]["output"]],
                                                     expected)
                        self.assertEqual([json.loads(x) for x in deltas], expected)

    def test_ambiguous_and_partial_wrappers_are_unchanged(self):
        conv = self.prepare({"protocol": "chat", "body": self._tool_body("chat")}).converted
        args = self.G.ToolArguments(conv.conversation.tools)
        for raw in ('{"arguments":{"city":"A"},"arguments":{"city":"B"}}',
                    '{"arguments":{"city":"A"},"units":"C"}', '{"arguments":{"city":"A"}',
                    '{"arguments":{"town":"A"}}', '{"arguments":"plain text"}', '{"arguments":{}}'):
            self.assertIsNone(args.unwrap("get_weather", raw))
        precise = '{"city": 1.234567890123456789}'
        self.assertEqual(args.unwrap("get_weather", '{"arguments": ' + precise + '}'), precise)
        for extra in ({"required": ["arguments"], "additionalProperties": {"type": "object"}},
                      {"required": ["city", "optional"]}, {"required": []},
                      {"patternProperties": {"^arguments$": {"type": "object"}}}):
            schema = {"type": "object", "properties": {"city": {"type": "string"}}, **extra}
            body = self._tool_body("chat")
            body["tools"] = [{"type": "function", "function": {"name": "get_weather", "parameters": schema}}]
            raw = self._calls("X").replace('city" string="true">X', 'arguments" string="false">{"city":"Paris"}')
            calls = self._replay(raw, body=body)["choices"][0]["message"]["tool_calls"]
            self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"arguments": {"city": "Paris"}})

    def test_images_stay_within_the_api_limits(self) -> None:  # review 3
        G, d = self.G, self.G.d
        gw = G.Gateway(str(TOKENIZER), SERVED)

        class Fetcher:
            calls = 0

            def fetch(self, url):
                self.calls += 1
                return b"\x89PNG" + b"\0" * (20 << 20)

        class Resolver:
            groups = []

            def resolve(self, group, quota):
                self.groups.append(len(group))
                return type("MM", (), {"image_token_adjustment": lambda self: 2})()

        gw.fetcher, gw.resolver = Fetcher(), Resolver()
        with self.assertRaises(G.Fallback) as ctx:  # 5 x 20 MiB: fetching stops at the 64 MiB total
            gw.images([d.UrlImageSource(f"https://img.example/{i}.png?sig=secret") for i in range(5)])
        self.assertEqual((str(ctx.exception), gw.fetcher.calls, gw.resolver.groups), ("image bytes", 4, []))
        with self.assertRaises(G.Fallback) as ctx:  # past 600 images nothing is fetched or decoded
            gw.images([d.UrlImageSource("https://img.example/x.png")] * 601)
        self.assertEqual((str(ctx.exception), gw.fetcher.calls), ("image count", 4))
        red = d.DataUrlImageSource(fx.RED)
        self.assertEqual(gw.images([red] * 3)[0], 2)  # one resolve call: the API's own (8-way decode)
        self.assertEqual(gw.resolver.groups, [3])
        with self.assertRaises(G.ApiError) as ctx:
            G.Gateway(str(TOKENIZER), SERVED, strict=True).images([red] * 601)
        self.assertIn("Too many images: max 600 images per request, got 601", ctx.exception.body["error"]["message"])

    def test_logs_and_fallback_reasons_leave_out_secrets(self) -> None:  # review 10, pass 2 C
        G = self.G
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            G.log("fallback chat: https://bucket.s3.example/a/x.png?X-Amz-Signature=abc&X-Amz-Credential=k failed")
            G.log("fetch HTTPS://user:hunter2@img.example/x.png#frag?sig=1 and http://u@h/p?q failed")
        self.assertEqual(err.getvalue(), "dsv41-gateway: fallback chat: https://bucket.s3.example/a/x.png failed\n"
                                         "dsv41-gateway: fetch HTTPS://img.example/x.png and http://h/p failed\n")
        self.assertEqual(G.shim_chat({"chat_template_kwargs": {"drop_thinking": "token-123"}}),
                         "chat_template_kwargs ['drop_thinking']")
        for body, reason in (
                ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {
                    "url": "data:image/png;base64,AAAA"}}]}]}, r"^image \w+$"),
                ({"messages": "my secret prompt text"}, r"^API 400: invalid request body$"),
                ({"messages": [{"role": "user", "content": "hi"}], "response_format": {
                    "type": "json_schema", "json_schema": {"name": "x", "schema": "secret-schema-text"}}},
                 r"^API 400: Invalid json schema$"),
                ({"messages": [{"role": "user", "content": "hi"}], "model": "secret-model-name"},
                 r"^API 400: The supported API model names are DeepSeek-V4.1-Flash$")):
            with self.assertRaises(G.Fallback) as ctx:
                asyncio.run(self.gw.prepare("chat", {"model": SERVED, **body}))
            self.assertRegex(str(ctx.exception), reason)
        self.assertEqual(G.error_kind("tools[0]: server tools are not supported"), "tools[0]: server tools are not supported")
        self.assertEqual(G.error_kind("Unsupported custom tool: 'grep'. Only 'apply_patch' is supported."),
                         "Unsupported custom tool")

    def test_empty_values_do_not_fall_back(self) -> None:  # pass 2 D
        self.assertIsNone(self.G.fallback_reason({"logit_bias": {}, "documents": [], "allowed_token_ids": [],
                                                  "cache_salt": "", "bad_words": [], "chat_template": ""}))
        self.assertEqual(self.G.fallback_reason({"logit_bias": {"16": -100}}), "vLLM field logit_bias")

    def test_image_work_never_holds_the_default_executor(self) -> None:  # pass 2 A
        gw, seen, busy = self.G.Gateway(str(TOKENIZER), SERVED), [], []

        def slow_images(sources):  # 0.1 s of image work per request
            busy.append(1)
            seen.append((threading.current_thread().name, len(busy)))
            time.sleep(0.1)
            busy.pop()
            return 0, [{"type": "image_url", "url": "data:application/octet-stream;base64,"}]

        gw.images = slow_images
        img = {"model": SERVED, "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": fx.RED}}]}]}
        txt = {"model": SERVED, "messages": [{"role": "user", "content": "hi"}]}

        async def timed(body, delay):
            await asyncio.sleep(delay)
            t0 = time.monotonic()
            await gw.prepare("chat", json.loads(json.dumps(body)))
            return time.monotonic() - t0

        async def main():
            return await asyncio.gather(*(timed(img, 0) for _ in range(40)), timed(txt, 0.1))

        times = asyncio.run(main())  # 40 image requests (4 s of image work; more than the default pool's
        # workers) and a text request
        self.assertLess(times[-1], 0.5, "a text request waited behind image work")
        self.assertGreater(max(times[:-1]), 3.5)
        self.assertEqual({name.rsplit("_", 1)[0] for name, _ in seen}, {"dsv41-images"})
        self.assertEqual(max(n for _, n in seen), 1, "one request's image work at a time")

    def test_media_urls_and_internal_routes(self) -> None:  # review 6, pass 2 E
        G = self.G
        for body in ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://a/x"}}]}]},
                     {"input": [{"role": "user", "content": [{"type": "input_image", "image_url": "HTTP://a/x"}]}]},
                     {"input": [{"role": "user", "content": [{"type": "input_file", "file_url": "https://a/f.pdf"}]}]},
                     {"messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": "http://a"}}]}]},
                     {"messages": [{"role": "user", "content": [{"type": "tool_result", "content": [
                         {"type": "image", "source": {"type": "url", "url": "http://a"}}]}]}]}):
            self.assertTrue(G.remote_media(body), body)
        for body in ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": fx.RED}}]}]},
                     {"tools": [{"function": {"parameters": {"properties": {"url": {"default": "https://a"}}}}}]},
                     {"messages": [{"role": "user", "content": "see https://a/x.png"}]},
                     {"messages": [{"role": "user", "content": "hi"}], "metadata": {"url": "https://example.com/doc"}},
                     {"structured_outputs": {"json": {"type": "object", "examples": [{"url": "https://example.com"}]}}},
                     {"response_format": {"type": "json_schema", "json_schema": {"schema": {
                         "type": "object", "properties": {"image_url": {"type": "string", "default": "https://a"}}}}}},
                     {"messages": [{"role": "assistant", "content": [{"type": "tool_use", "name": "fetch",
                                                                      "input": {"url": "https://example.com"}}]}]}):
            self.assertFalse(G.remote_media(body), body)
        for path in ("/inference/v1/generate", "/v1/chat/completions/render", "/v1/completions/derender",
                     "/v1/messages/render/"):
            self.assertTrue(G.internal_route(path), path)
        for path in ("/v1/chat/completions", "/v1/models", "/tokenize", "/dsv41/render/chat"):
            self.assertFalse(G.internal_route(path), path)


@unittest.skipUnless(os.environ.get("DSV41_IMAGE_TESTS") == "1" and shutil.which("docker") and WHEEL.is_dir()
                     and PACK.is_dir(), "set DSV41_IMAGE_TESTS=1 (needs docker, the serve image, "
                                        "DSV41_GATEWAY_WHEEL_DIR and the pack snapshot)")
class ImageTests(unittest.TestCase):
    # The gateway container as run.sh starts it: the image's sitecustomize (it imports vLLM and torch)
    # masked, the unpacked deepseek-recipe wheel on PYTHONPATH, the HF cache read-only.
    GATEWAY_MOUNTS = ["-v", "/dev/null:/usr/lib/python3.12/sitecustomize.py:ro", "-v", f"{WHEEL}:/opt/dsr:ro",
                      "-v", f"{ROOT}/gateway:/opt/dsv41-gateway:ro", "-v", f"{ROOT}:/w:ro", "-v", f"{HUB}:/hub:ro",
                      "-e", "PYTHONPATH=/opt/dsr", "-e", "PYTHONDONTWRITEBYTECODE=1"]
    PACK_IN = f"/hub/{PACK.relative_to(HUB)}"

    def test_core_tests_inside_the_image(self) -> None:
        proc = subprocess.run(
            ["docker", "run", "--rm", "--network", "none", "--memory", "4g", "--cpus", "4", *self.GATEWAY_MOUNTS,
             "-e", f"DSV41_TEST_TOKENIZER={self.PACK_IN}/tokenizer.json", "-w", "/w/tests", "--entrypoint", "python3",
             IMAGE, "-m", "unittest", "test_api_gateway", "-v"], capture_output=True, text=True, timeout=900)
        self.assertEqual(proc.returncode, 0, proc.stdout[-3000:] + proc.stderr[-3000:])
        self.assertRegex(proc.stderr, r"test_streams_match_the_api \(test_api_gateway\.CoreTests.*\) \.\.\. ok")

    def test_gateway_over_http_inside_the_image(self) -> None:
        name = f"dsv41-api-gateway-check-{os.getpid()}"
        mock = subprocess.run(
            ["docker", "run", "--rm", "-d", "--name", name, "--network", "none", "--memory", "8g", "--cpus", "4",
             "-v", f"{ROOT}/docker/patch:/opt/dsv41-patch:ro",
             "-v", f"{ROOT}/docker/patch/sitecustomize.py:/usr/lib/python3.12/sitecustomize.py:ro",
             "-v", f"{ROOT}:/w:ro", "-v", f"{HUB}:/hub:ro", "-e", "HF_HUB_OFFLINE=1", "-e", "VLLM_PLUGINS=vllm_exl3",
             "-e", "DSV41_VISION_NO_PAD=1",
             "-e", "VLLM_TARGET_DEVICE=cpu", "-e", "PYTHONDONTWRITEBYTECODE=1", "--entrypoint", "python3", IMAGE,
             "/w/tests/api_gateway_image_check.py", "upstream", "--port", "18001", "--model", self.PACK_IN],
            check=True, capture_output=True, timeout=120)
        try:
            proc = subprocess.run(
                ["docker", "run", "--rm", "--network", f"container:{name}", "--memory", "2g", "--cpus", "4",
                 *self.GATEWAY_MOUNTS, "--entrypoint", "python3", IMAGE, "/w/tests/api_gateway_image_check.py",
                 "check", "--gateway", "/opt/dsv41-gateway/dsv41_gateway.py",
                 "--tokenizer", f"{self.PACK_IN}/tokenizer.json"], capture_output=True, text=True, timeout=1200)
        finally:
            subprocess.run(["docker", "stop", "--time", "-1", mock.stdout.decode().strip()],
                           check=True, capture_output=True)
        self.assertEqual(proc.returncode, 0, proc.stdout[-4000:] + proc.stderr[-2000:])
        self.assertNotIn("FAIL", proc.stdout)
        self.assertIn("PASS render: prompt token IDs", proc.stdout)


if __name__ == "__main__":
    unittest.main()
