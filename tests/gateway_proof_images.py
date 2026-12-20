# SPDX-License-Identifier: MIT
"""Synthetic 1214 image requests. No user image or image library is needed."""
from __future__ import annotations

import base64
import struct
import zlib

import vision_order as order
from smoke_vision import solid_png

MIXED = (
    (("red", 1024, 1024, "low"),),
    (("blue", 960, 640, "high"), ("red", 1400, 800, "low")),
    (("red", 1400, 800, "low"), ("blue", 960, 640, "high")),
    (("red", 960, 640, "high"), ("blue", 1400, 800, "low"), ("green", 48, 64, "auto")),
)
PAIRS = (("blue", "red"), ("red", "blue"))
CARDS = PAIRS + (("green", "blue", "red"), ("red", "green", "red"))


def _chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))


def _card(color, border, identity):
    pixel = bytes(order.COLORS[color])
    if border:
        edge = b"\0\0\0"
        top = b"\0" + edge * 64
        middle = b"\0" + edge + pixel * 62 + edge
        header = struct.pack(">IIBBBBB", 64, 64, 8, 2, 0, 0, 0)
        png = (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", header)
               + _chunk(b"IDAT", zlib.compress(top + middle * 62 + top)) + _chunk(b"IEND", b""))
    else:
        png = solid_png(rgb=order.COLORS[color])
    if not identity:
        return png
    # vLLM hashes the supplied media bytes. Keep the IDAT raster intact
    # and give each fresh pair a different PNG ancillary chunk after IHDR.
    return png[:33] + _chunk(b"tEXt", b"fixture\0" + identity.encode("ascii")) + png[33:]


def _url(data):
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def cards(model, colors, borders, identity=""):
    body = order.body(model, colors)
    parts = body["messages"][0]["content"]
    parts[0]["text"] = ("What is the color in the center of each image? "
                        "Reply only with the color names in order, separated by commas.")
    for part, color, border in zip(parts[1:], colors, borders, strict=True):
        part["image_url"]["url"] = _url(_card(color, border, identity))
    return body


def image_cases(model):
    smoke = order.body(model, ("red",))
    smoke["max_tokens"] = 64
    yield "vision/smoke_vision", smoke, ("red",)
    for colors in order.CASES:
        yield "order/" + "_".join(colors), order.body(model, colors), colors
    for index, specs in enumerate(MIXED):
        colors = tuple(s[0] for s in specs)
        body = order.body(model, colors)
        for part, (color, w, h, detail) in zip(body["messages"][0]["content"][1:], specs, strict=True):
            part["image_url"] = {"url": _url(solid_png(w, h, order.COLORS[color])), "detail": detail}
        yield f"mixed/{index}", body, colors
    for colors in CARDS:
        for border in (False, True):
            name = "cards/" + "_".join(colors) + f"_border{int(border)}"
            yield name, cards(model, colors, [border] * len(colors)), colors


def cache_cases(model, nonce):
    # Reverse an existing pair to reuse both images without a KV prefix hit.
    # Exchange assignments to check both orders in each cache state.
    for border in (False, True):
        for side, first in enumerate(PAIRS):
            identity = f"{nonce}-{int(border)}{side}"
            for fresh, colors in ((True, first), (False, first[::-1])):
                label = "_".join(colors) + f"_border{int(border)}_" + ("fresh" if fresh else "warm")
                yield "byte_control/" + label, cards(model, colors, [border] * 2, identity), colors, fresh
    for side, colors in enumerate(PAIRS):
        for slot in (0, 1):
            identity = f"{nonce}-slot{side}{slot}"
            label = "_".join(colors) + f"_bordered_{slot + 1}"
            yield "first_slot/" + label, cards(model, colors, [slot == 0, slot == 1], identity), colors, True
