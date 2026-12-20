"""Use the 1214 image grid and causal token layout in the pinned 0909 image.

Reference: DeepSeek, https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214
8108c1f477ea07125394e8be834696f6f9b13cfe (MIT), inference/image_processor.py
and inference/model.py. The vLLM g179dd0fa9 (Apache-2.0) processor in the
base image adds one position-dependent compression alignment token.
"""
import importlib


def _install(module, causal_width):
    if causal_width(128, 1024) != 0:
        raise RuntimeError("1214 reference image layout requires causal SWA")
    if (module.IMAGE_SENTINEL_BASE_ID, module.IMAGE_PAD_ID) != (129264, 129265):
        raise RuntimeError("unexpected 1214 image token IDs")
    # Check each consumer before mutating anything. A stale reservation in
    # safe_resize shrinks a 3024 x 588 image from 1024 to 886 positions.
    info = module.DeepseekV4VLProcessingInfo
    processor = module.DeepseekV4VLMultiModalProcessor
    for fn in (module.safe_resize, info.get_mm_max_tokens_per_item,
               info.get_image_size_with_most_features,
               processor._apply_token_matches_with_placeholders):
        if "COMPRESS_PAD_TO" not in fn.__code__.co_names or fn.__globals__ is not vars(module):
            raise RuntimeError(f"expected dynamic image alignment in {fn.__name__}")
    if module.COMPRESS_PAD_TO == 1 and getattr(module, "_dsv41_reference_grid", False):
        return "already installed"
    if module.COMPRESS_PAD_TO != 2:
        raise RuntimeError("unexpected vLLM image compression alignment")
    # Each cached prompt update already contains just the image positions.
    # At splice time modulus 1 gives 1 - 1 - start % 1 = 0 for every offset.
    module.COMPRESS_PAD_TO = 1
    module._dsv41_reference_grid = True
    return "1214 causal image layout, no alignment pad, full 1024-token budget"


def install():
    from sm120_page import swa_image_tokens_for_dispatch

    module = importlib.import_module("vllm.models.deepseek_v4_1.common.mm_preprocess")
    return _install(module, swa_image_tokens_for_dispatch)
