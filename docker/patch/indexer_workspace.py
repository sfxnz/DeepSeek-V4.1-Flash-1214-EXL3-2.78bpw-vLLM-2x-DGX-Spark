"""Right-size the sparse-indexer prefill gather workspace (GB10 UMA hygiene).

Stock vLLM sizes the indexer prefill buffer as max_model_len * 40 entries of
132 B, locked for the life of the process: 0.8 GiB at 128k context, 2.6 GiB
at 500k, ~5.3 GiB at 1M (per rank). The chunk planner only needs the summed
(compressed) prefix of the prefill requests it packs into one chunk.

Source (READ ONLY reference): mia-exl3-ref overlay/patch_sm120_block64.py:230-250
(patch tuple on v1/attention/backends/mla/indexer.py), used with
DSV41_INDEXER_PREFILL_FACTOR=1 in her .env.example:242-244.

Stock line verified in OUR base image (dsv41-flash-exl3-sm121:canonical-e12):
vllm/v1/attention/backends/mla/indexer.py:647 `return max_model_len * 40`.

Adaptation vs mia: her patched code falls back to
min(40, max_num_seqs) when the env is empty; ours keeps the stock factor 40
when the env is unset so the default is a true no-op (our chain's opt-in
convention). DSV41_INDEXER_PREFILL_FACTOR=1 gives her measured setting;
40 restores stock behaviour explicitly.

Source-rewrite patch (idempotent via marker, self-check read-back), applied
at boot from sitecustomize the same way prefer_b12x_mxfp8 is.
"""

from __future__ import annotations

from pathlib import Path

MARK = "dsv41-indexer-workspace"

OLD = """    # For DeepSeek-V3.2, the max_model_len is 163840.
    #   40 * 163840 * 132 = 865075200 bytes = 825 MB
    return max_model_len * 40
"""

NEW = """    # For DeepSeek-V3.2, the max_model_len is 163840.
    #   40 * 163840 * 132 = 865075200 bytes = 825 MB
    _factor = __import__("os").environ.get("DSV41_INDEXER_PREFILL_FACTOR", "")  # dsv41-indexer-workspace
    if _factor.strip():
        return max_model_len * max(1, int(_factor))
    return max_model_len * 40
"""


def apply(vllm_root: Path) -> bool:
    """Patch <vllm_root>/v1/attention/backends/mla/indexer.py. Idempotent."""
    path = vllm_root / "v1/attention/backends/mla/indexer.py"
    if not path.is_file():
        print(f"{MARK}: {path} missing; skipped", flush=True)
        return False
    src = path.read_text()
    if MARK in src:
        print(f"{MARK}: already applied", flush=True)
        return True
    if OLD not in src:
        print(f"{MARK}: stock marker not found; skipped", flush=True)
        return False
    path.write_text(src.replace(OLD, NEW, 1))
    # Self-check: marker landed and the file still parses.
    import ast

    out = path.read_text()
    assert MARK in out and "max_model_len * 40" in out
    ast.parse(out)
    print(f"{MARK}: applied ({path})", flush=True)
    return True


# Apache-2.0 interface, vLLM contributors, vLLM 179dd0fa9.
# https://github.com/vllm-project/vllm/tree/179dd0fa9/vllm/models/deepseek_v4_1
LOG_ENGAGED = "dsv41: packed indexer gather armed, prefill logits release armed, loaded capture guard verified"
LOG_DISARMED = "dsv41: packed indexer gather FAILED"
GATHER_PATH = "models/deepseek_v4_1/attention.py"
GATHER_MODULE = "vllm.models.deepseek_v4_1.attention"
GATHER_VERSION = "0.1.dev20904+g179dd0fa9"
GATHER_INIT_SHA = "924951aec6eb3155216e8f4351a9f14a43e899a512236661e0977f3fb44953c3"
GATHER_OLD = "            get_max_prefill_buffer_size(vllm_config) // self.compress_ratio"
GATHER_NEW = "            get_max_prefill_buffer_size(vllm_config)  # dsv41-indexer-packed-gather"


def patch_gather_source(src: str) -> str:
    """Match the chunker's already compressed row budget. Leave query splits intact."""
    import ast
    import hashlib

    if (src.count(GATHER_OLD), src.count(GATHER_NEW)) not in ((1, 0), (0, 1)):
        raise ValueError("missing or ambiguous DeepSeek V4.1 gather size")
    original = src.replace(GATHER_NEW, GATHER_OLD)
    classes = [node for node in ast.parse(original).body
               if isinstance(node, ast.ClassDef) and node.name == "DeepseekV4Indexer"]
    methods = [node for cls in classes for node in cls.body
               if isinstance(node, ast.FunctionDef) and node.name == "__init__"]
    if len(classes) != 1 or len(methods) != 1:
        raise ValueError("expected one DeepseekV4Indexer constructor")
    init = methods[0]
    source = "\n".join(original.splitlines()[init.lineno - 1:init.end_lineno])
    if hashlib.sha256(source.encode()).hexdigest() != GATHER_INIT_SHA:
        raise ValueError("DeepseekV4Indexer differs from vLLM 179dd0fa9")
    return original.replace(GATHER_OLD, GATHER_NEW)


# The CUDA operator consumes the FP32 scores through the final top-k merge.
# Keep the per-chunk view only until then. See NOTICE for the upstream pin.
LOGITS_MODULE = "vllm.model_executor.layers.sparse_attn_indexer"
LOGITS_PATH = "model_executor/layers/sparse_attn_indexer.py"
LOGITS_LOOP_SHA = "1c858f42aa5b2c41723425a6bd8a029f93b6fcf49632b1cd3645b5029f6f0c20"
LOGITS_DEL = "            del logits  # dsv41-release-prefill-logits\n"


def patch_logits_source(src: str) -> str:
    """Drop the previous MQA matrix before the next chunk or decode allocation."""
    import hashlib

    start = "        for chunk in prefill_metadata.chunks:"
    stop = "    if has_decode:"
    if src.count(start) != 1 or src.count(stop) != 1:
        raise ValueError("sparse indexer prefill loop is ambiguous")
    clean = src.replace(LOGITS_DEL, "")
    left, right = clean.index(start), clean.index(stop)
    if hashlib.sha256(clean[left:right].encode()).hexdigest() != LOGITS_LOOP_SHA:
        raise ValueError("sparse indexer prefill differs from vLLM 179dd0fa9")
    # The pinned loop ends in a blank line after _merge_dcp_topk_global.
    patched = clean[:right - 1] + LOGITS_DEL + clean[right - 1:]
    if src not in (clean, patched):
        raise ValueError("misplaced or duplicate prefill logits release")
    return patched


def _install_gather(vllm_root, rewrite, modules) -> str:
    """Run before the indexer imports, including on both TP workers."""
    import sys

    root = Path(vllm_root)
    version = (root / "_version.py").read_text().splitlines()
    if version.count(f"__version__ = version = {GATHER_VERSION!r}") != 1:
        raise ValueError("unsupported vLLM version for packed sparse indexer gather")
    imported = sys.modules if modules is None else modules
    if LOGITS_MODULE in imported:
        raise RuntimeError("sparse attention indexer imported before logits release")
    if GATHER_MODULE in imported:
        raise RuntimeError("DeepSeek V4.1 attention imported before gather fix")
    # The stock fallback multiplies this shared allocation by 40. A
    # marker alone cannot prove that the requested pool factor survived.
    indexer = (root / "v1/attention/backends/mla/indexer.py").read_text()
    if indexer.count(NEW) != 1:
        raise ValueError("missing or ambiguous indexer prefill budget")
    # Validate both sources first, including on a repeated worker boot.
    # The strict hook emits a single marker only after both files match.
    targets = ((root / GATHER_PATH, patch_gather_source), (root / LOGITS_PATH, patch_logits_source))
    expected = [transform(path.read_text()) for path, transform in targets]
    results = [rewrite(path, transform) for path, transform in targets]
    for (path, _), wanted in zip(targets, expected):
        if path.read_text() != wanted:
            raise ValueError(f"indexer rewrite did not persist in {path.name}")
    return f"gather {results[0]}, logits {results[1]}"



# vLLM 179dd0fa9 (Apache-2.0), DeepseekV4Indexer.forward after the
# guarded 1214 transform. Verify the imported function without invoking it.
FORWARD_SHA = "e29727e4866505281ad92d72c4f5cd0047cb18d1277b3b73e1ac575d6921bfbb"


def _guarded_source(path):
    import ast
    import hashlib

    src = path.read_text(encoding="utf-8")
    classes = [node for node in ast.parse(src).body
               if isinstance(node, ast.ClassDef) and node.name == "DeepseekV4Indexer"]
    methods = [node for cls in classes for node in cls.body
               if isinstance(node, ast.FunctionDef) and node.name == "forward"]
    if len(classes) != 1 or len(methods) != 1 or methods[0].decorator_list:
        raise ValueError("expected one plain indexer forward")
    fn = methods[0]
    text = "\n".join(src.splitlines()[fn.lineno - 1:fn.end_lineno])
    if hashlib.sha256(text.encode()).hexdigest() != FORWARD_SHA:
        raise ValueError("guarded indexer source differs from pinned 1214")
    return src


def _verify_loaded_guard(path, module):
    import types

    if not isinstance(module, types.ModuleType) or module.__name__ != GATHER_MODULE:
        raise RuntimeError("missing loaded indexer module")
    cls = vars(module).get("DeepseekV4Indexer")
    fn = vars(cls).get("forward") if isinstance(cls, type) else None
    if (not isinstance(fn, types.FunctionType) or fn.__globals__ is not vars(module)
            or fn.__defaults__ != (None,) or fn.__kwdefaults__ is not None
            or Path(module.__file__).resolve() != path.resolve()
            or Path(fn.__code__.co_filename).resolve() != path.resolve()):
        raise RuntimeError("unexpected loaded indexer binding")
    # Compile the final text under the current interpreter and optimization
    # level. Reading source alone cannot detect stale bytecode or a replacement.
    expected = compile(_guarded_source(path), str(path), "exec", dont_inherit=True)
    for name in ("DeepseekV4Indexer", "forward"):
        matches = [obj for obj in expected.co_consts
                   if isinstance(obj, types.CodeType) and obj.co_name == name]
        if len(matches) != 1:
            raise RuntimeError("ambiguous loaded indexer reference")
        expected = matches[0]
    if fn.__code__ != expected or fn.__code__.co_qualname != expected.co_qualname:
        raise RuntimeError("loaded indexer does not match the guarded method")


def _queue_guard(root, rewrite, result):
    import sys

    boot = sys.modules.get("sitecustomize")
    if getattr(boot, "_rewrite", None) is not rewrite or GATHER_MODULE in sys.modules:
        raise RuntimeError("cannot establish indexer post-import order")
    path = Path(root) / GATHER_PATH
    _guarded_source(path)

    def verify():
        try:
            _verify_loaded_guard(path, sys.modules.get(GATHER_MODULE))
        except Exception as exc:
            print(f"{LOG_DISARMED} (capture guard {type(exc).__name__})", file=sys.stderr, flush=True)
            raise
        print(f"{LOG_ENGAGED} ({result})", file=sys.stderr, flush=True)
        return "loaded 1214 indexer matches guarded source"

    boot._on_import(GATHER_MODULE, "indexer_capture_guard", verify, required=True)


def install_gather(vllm_root, rewrite, modules=None) -> str:
    import sys

    try:
        result = _install_gather(vllm_root, rewrite, modules)
        if modules is None:
            _queue_guard(vllm_root, rewrite, result)
    except Exception as exc:
        print(f"{LOG_DISARMED} ({type(exc).__name__})", file=sys.stderr, flush=True)
        raise
    print(f"dsv41: indexer sources prepared ({result})", file=sys.stderr, flush=True)
    return result
