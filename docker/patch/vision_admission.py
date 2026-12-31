"""Check the 1214 API worker's image allocations against current UMA headroom.

The two e23 entry points cover native image bytes and the 1214 patch
processor. They leave pixel transforms, cache keys and tokens unchanged.
Estimates follow vLLM 179dd0fa9, Apache-2.0, multimodal/media/image.py
and models/deepseek_v4_1/common/mm_preprocess.py. See NOTICE.

Check before decoding each compressed image. Check again with the
entire decoded batch resident, before allocating ViT tensors. Parallel
conversions in one process share a budget. The OS sees memory used by
other processes, but it cannot predict their future allocations.
"""
from __future__ import annotations

import contextlib
import functools
import hashlib
import inspect
import math
import os
import threading
from pathlib import Path

_lock = threading.Lock()
_pending = 0


class ImageAdmissionError(ValueError):
    """A fixed, caller-safe message from this process's admission check."""


def _reset():
    global _lock, _pending
    _lock = threading.Lock()
    _pending = 0


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset)


def _room():
    from uma_pool_pacing import SOFT_BYTES, available_bytes

    host = available_bytes() - SOFT_BYTES
    # The service uses a private cgroup namespace. Respect a smaller
    # container limit if one exists. Charge current usage in full.
    cgroup = Path("/sys/fs/cgroup")
    try:
        limit = (cgroup / "memory.max").read_text().strip()
    except FileNotFoundError:
        return host
    if limit == "max":
        return host
    used = int((cgroup / "memory.current").read_text())
    return min(host, int(limit) - used)


@contextlib.contextmanager
def claim(size):
    global _pending
    if type(size) is not int or size < 0:
        raise ValueError("Invalid image memory estimate")
    with _lock:
        try:
            room = _room()
        except (OSError, ValueError, RuntimeError) as exc:
            raise ImageAdmissionError("Image memory accounting unavailable") from exc
        if size + _pending >= room:
            raise ImageAdmissionError(
                "Insufficient available memory to process images safely. "
                "Retry when memory is available or send fewer pixels."
            )
        _pending += size
    try:
        yield
    finally:
        with _lock:
            _pending -= size


# Pinned vLLM multimodal/image.py converts transparency to RGBA before
# compositing. Pillow stores RGB and LA in four-byte cells. The source
# stays live in ImageMediaIO.load_bytes during a separate RGBA conversion.
_PIL_PIXEL = 4
_RGBA_PEAK = _PIL_PIXEL + _PIL_PIXEL + 4  # RGBA, RGB canvas, four L bands
_GRAY16_PEAK = 2 + 4 + 1 + 1 + 8  # source, uint32, gray, mask, int64 selection


def pixel_bytes(width, height, mode, *, keyed=False):
    if width <= 0 or height <= 0:
        raise ValueError("Invalid image dimensions")
    peak = _RGBA_PEAK
    if mode.startswith("I;16"):
        # A keyed grayscale conversion can retain both I;16 and staged LA.
        peak = max(_GRAY16_PEAK, 2 + _PIL_PIXEL + _RGBA_PEAK) if keyed else _GRAY16_PEAK
    elif mode in ("LA", "PA") or (keyed and mode != "RGBA"):
        peak += 1 if mode in ("P", "L") else _PIL_PIXEL
    return width * height * peak


# Assemble CPU vision batches directly in final storage. Keep per-image
# conversion and role construction in the pinned vLLM implementation.
def _plan(module, transform, images):
    p, down = transform.patch_size, transform.downsample_ratio
    ratio = transform.max_wh_ratio
    sizes = []
    retained = work = transient = 0
    for image in images:
        width, height = image.size
        if width <= 0 or height <= 0:
            raise ValueError("Invalid image dimensions")
        original = 4 * width * height
        if image.mode.startswith("I;16"):
            transient = max(transient, 16 * width * height)
            work = max(work, retained + 16 * width * height)
        if ratio is not None:
            width = min(width, height * ratio)
        if width * height < transform.min_pixels:
            scale = (transform.min_pixels / (width * height)) ** 0.5
            width, height = int(width * scale), int(height * scale)
        rows, cols, h, w = module.safe_resize(
            height, width, math.ceil(height / p) * p,
            math.ceil(width / p) * p, p, down, transform.max_n_token,
        )
        n = h * w
        positions = module.num_image_tokens(rows, cols)
        tiles = (h // p) * (w // p)
        if tiles * p * p != n or min(h, w, positions) <= 0:
            raise ValueError("Invalid vision grid")
        # The reference uses an RGB copy during resampling, then can
        # hold RGB and three float32 RGB arrays during normalization.
        scratch = max(original + 2 * 4 * n, (4 + 3 * 3 * 4) * n,
                      6 * n + 8 * positions)
        transient = max(transient, scratch)
        work = max(work, retained + scratch)
        retained += 3 * 2 * n + 8 * positions
        sizes.append((tiles, positions, (h // p, w // p, rows, cols)))
    # Both int64 grids have two entries per image. Linux already
    # accounts for decoded inputs. Reserve room for every output page.
    output = retained + 4 * 8 * len(sizes)
    separate = max(work, output + retained)
    combined = output + transient
    return sizes, combined, separate


def _assemble(module, transform, images, sizes):
    import torch
    p = transform.patch_size
    npatches = sum(v[0] for v in sizes)
    ntokens = sum(v[1] for v in sizes)
    patches = torch.empty((npatches, 3, p, p), dtype=torch.bfloat16, device="cpu")
    types = torch.empty((ntokens,), dtype=torch.int64, device="cpu")
    tile_pos = token_pos = 0
    for image, (count, length, grid) in zip(images, sizes, strict=True):
        tile, *actual = transform(image)
        if (tuple(actual) != grid or tuple(tile.shape) != (count, 3, p, p)
                or tile.dtype != patches.dtype or tile.device != patches.device):
            raise RuntimeError("Unexpected 1214 image patch layout")
        patches[tile_pos:tile_pos + count].copy_(tile)
        del tile
        roles = module.image_token_types(grid[2], grid[3])
        if (tuple(roles.shape) != (length,) or roles.dtype != types.dtype
                or roles.device != types.device):
            raise RuntimeError("Unexpected 1214 image roles")
        types[token_pos:token_pos + length].copy_(roles)
        del roles
        tile_pos += count
        token_pos += length
    vision = [item[2][:2] for item in sizes]
    language = [item[2][2:] for item in sizes]
    return module.BatchFeature({
        "patches": patches,
        "vit_grid": torch.tensor(vision, dtype=torch.int64, device="cpu"),
        "llm_grid": torch.tensor(language, dtype=torch.int64, device="cpu"),
        "types": types,
    })


def patch_bytes(module, transform, images):
    _, combined, separate = _plan(module, transform, images)
    return min(combined, separate)


def install_media(module):
    cls = module.ImageMediaIO
    old = cls.load_bytes
    if getattr(old, "_dsv41_media_budget", False):
        return "image decoder budget already active"
    if tuple(inspect.signature(old).parameters) != ("self", "data"):
        raise RuntimeError("Unexpected image decoder signature")

    @functools.wraps(old)
    def guarded(self, data):
        from io import BytesIO
        from PIL import Image

        # Read the header without loading the pixel array. Reject invalid
        # headers before handing the image to the conversion worker.
        try:
            with Image.open(BytesIO(data)) as header:
                width, height = header.size
                mode = header.mode
                keyed = "transparency" in getattr(header, "info", {})
        except OSError as exc:
            raise ValueError(f"Failed to load image: {exc}") from exc
        with claim(pixel_bytes(width, height, mode, keyed=keyed) + len(data)):
            return old(self, data)

    guarded._dsv41_media_budget = True
    cls.load_bytes = guarded
    return "image decoder UMA admission active"


def install_processor(module):
    cls = module.DeepseekV4VLProcessor
    old = cls.__call__
    if getattr(old, "_dsv41_patch_budget", False):
        return "image processor budget already active"
    if tuple(inspect.signature(old).parameters) != ("self", "text", "images", "return_tensors", "kwargs"):
        raise RuntimeError("Unexpected image processor signature")

    # Only replace the verified e23 concatenation. Preserve the checked
    # native call if this image has another processor implementation.
    try:
        body = hashlib.sha256(inspect.getsource(old).encode()).hexdigest()
    except (OSError, TypeError):
        body = None
    packed = body == "2a9e97ec6a68008180c2cd1b39f17d48fa275af68ab6830420604db8b88717d9"

    # vLLM 179dd0fa9 call_hf_processor wraps processor errors with data
    # and kwargs. Restore only our own refusal on this model's pipeline.
    pipeline = module.DeepseekV4VLMultiModalProcessor
    apply = pipeline._apply_hf_processor_main
    if tuple(inspect.signature(apply).parameters) != ("self", "mm_items", "hf_processor_mm_kwargs"):
        raise RuntimeError("Unexpected 1214 image processing pipeline")

    @functools.wraps(apply)
    def reported(self, mm_items, hf_processor_mm_kwargs):
        try:
            return apply(self, mm_items, hf_processor_mm_kwargs)
        except ValueError as exc:
            if type(exc.__cause__) is not ImageAdmissionError:
                raise
            message = str(exc.__cause__)
        raise ImageAdmissionError(message)

    @functools.wraps(old)
    def guarded(self, text=None, images=None, return_tensors=None, **kwargs):
        if images:
            sizes, merged, stock = _plan(module, self.image_processor, images)
            if packed and merged < stock:
                with claim(merged):
                    return _assemble(module, self.image_processor, images, sizes)
            with claim(stock):
                return old(self, text, images, return_tensors, **kwargs)
        return old(self, text, images, return_tensors, **kwargs)

    guarded._dsv41_patch_budget = True
    guarded._dsv41_packed_images = packed
    cls.__call__ = guarded
    pipeline._apply_hf_processor_main = reported
    return ("one-buffer image patch UMA admission active" if packed
            else "native image patch UMA admission active")
