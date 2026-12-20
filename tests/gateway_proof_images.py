# SPDX-License-Identifier: MIT
"""Synthetic 1214 image requests. No user image or image library is needed."""
from __future__ import annotations

import base64
import math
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


# Original 5-by-7 strokes. Render directly in display coordinates, including
# the rotated storage raster for the PNG orientation control.
GLYPHS = {
    "H": (17, 17, 17, 31, 17, 17, 17), "A": (14, 17, 17, 31, 17, 17, 17),
    "T": (31, 4, 4, 4, 4, 4, 4), "C": (15, 16, 16, 16, 16, 16, 15),
    "P": (30, 17, 17, 30, 16, 16, 16), "E": (31, 16, 16, 30, 16, 16, 31),
    "N": (17, 25, 25, 21, 19, 19, 17), "U": (17, 17, 17, 17, 17, 17, 14),
    "S": (15, 16, 16, 14, 1, 1, 30), "O": (14, 17, 17, 17, 17, 17, 14),
    "B": (30, 17, 17, 30, 17, 17, 30), "X": (17, 17, 10, 4, 10, 17, 17),
}


def _word_png(word, width, height, rotated):
    sw, sh = (height, width) if rotated else (width, height)
    pixels = bytearray(b"\xff") * (sw * sh)

    def rect(x0, y0, x1, y1):
        if rotated:
            x0, y0, x1, y1 = y0, width - x1, y1, width - x0
        line = bytes(x1 - x0)
        for y in range(y0, y1):
            pixels[y * sw + x0:y * sw + x1] = line

    cell = height // 9
    start = (width - cell * (6 * len(word) - 1)) // 2
    top = (height - 7 * cell) // 2
    for letter, char in enumerate(word):
        for row, bits in enumerate(GLYPHS[char]):
            for col in range(5):
                if bits & (16 >> col):
                    x, y = start + cell * (6 * letter + col), top + cell * row
                    rect(x, y, x + cell, y + cell)
    # Keep the asymmetric disk and square in the same display positions.
    radius, cx, cy = height // 4, start // 2, height // 2
    for y in range(-radius, radius + 1):
        dx = math.isqrt(radius**2 - y**2)
        rect(cx - dx, cy + y, cx + dx + 1, cy + y + 1)
    rect(width - cx - radius, cy - radius, width - cx + radius, cy + radius)
    header = struct.pack(">IIBBBBB", sw, sh, 8, 0, 0, 0, 0)
    exif = _chunk(b"eXIf", struct.pack("<2sHIHHHIHHI", b"II", 42, 8, 1, 274, 3, 1, 6, 0, 0)) if rotated else b""
    rows = b"".join(b"\0" + pixels[i:i + sw] for i in range(0, len(pixels), sw))
    return (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", header) + exif
            + _chunk(b"IDAT", zlib.compress(rows, level=3)) + _chunk(b"IEND", b""))


def boundary_cases(model):
    prompt = "Transcribe the single uppercase word on this card. Return only that word in uppercase, without punctuation."
    for name, word, width, height, mode, stream, tokens in (
        ("ocr/hat_high", "HAT", 3024, 588, "high", False, 1024),
        ("ocr/hat_exif6", "HAT", 3024, 588, "exif6", True, 1024),
        ("ocr/hat_low", "HAT", 3024, 588, "low", True, 188),
        ("challenge/cat_3023", "CAT", 3023, 588, "high", False, 1024),
        ("challenge/sun_3025", "SUN", 3025, 588, "high", True, 886),
        ("ocr/box_589", "BOX", 3024, 589, "high", False, 1010),
        ("challenge/pen_3025x589", "PEN", 3025, 589, "high", True, 1010),
    ):
        png = _word_png(word, width, height, mode == "exif6")
        image = {"url": _url(png), "detail": "low" if mode == "low" else "high"}
        parts = [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": image}]
        body = {"model": model, "messages": [{"role": "user", "content": parts}],
                "thinking": {"type": "disabled"}, "temperature": 0, "max_tokens": 64}
        if stream:
            body.update(stream=True, stream_options={"include_usage": True})
        yield name, body, word, tokens
