"""Record whether the same worker configuration previously finished compilation.

DSV41_BOOT_SELFTEST_CACHE=1 keeps the historical hit/miss log for startup
measurements. A successful compile can include a stock fallback or a narrower
kernel range. It cannot certify arithmetic, another rank or later API warmup.
Run the configured checks on every boot regardless of this local receipt.
The legacy selftest_ok files are ignored and never overwritten.
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import stat
import sys
from pathlib import Path

ENV_FLAG = "DSV41_BOOT_SELFTEST_CACHE"
ENV_IMAGE_ID = "DSV41_IMAGE_ID"
LOG_ENGAGED = "dsv41: boot self-test cache:"
LOG_DISARMED = "dsv41: boot self-test cache DISABLED"

DEFAULT_CACHE_DIR = "/cache/jit/dsv41"
DEFAULT_PATCH_DIR = "/opt/dsv41-patch"

# Older callers inspect this mapping. A cache hit sets no verification flags.
CACHE_HIT_VERIFY_OVERRIDES: dict[str, str] = {}

_STATE: dict[str, str | bool | None] = {"sig": None, "hit": False, "sentinel": None}


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV_FLAG, "0") or "0") == "1"


def _detect_model_path(argv: list[str] | None = None, env=None) -> str:
    argv = sys.argv if argv is None else argv
    env = os.environ if env is None else env
    val = (env.get("DSV41_SERVE_MODEL") or "").strip()
    if val:
        return val
    for i, arg in enumerate(argv):
        if arg == "serve" and i + 1 < len(argv) and not argv[i + 1].startswith("-"):
            return argv[i + 1]
        if arg == "--model" and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith("--model="):
            return arg.split("=", 1)[1]
    return ""


def compute_boot_signature(
    *,
    image_id: str | None = None,
    model_path: str | None = None,
    patch_dir: str | Path = DEFAULT_PATCH_DIR,
    env: dict[str, str] | None = None,
) -> str:
    """Key compile history by the executable, pack and requested options."""
    h = hashlib.sha256()
    options = os.environ if env is None else env
    img = image_id if image_id is not None else options.get(ENV_IMAGE_ID, "unknown")
    h.update(f"image:{img}\n".encode("utf-8"))

    # The launcher forwards DSV41_BOOT_RUNTIME_ID even when a spawned worker
    # no longer has the serve CLI. Include explicit verification counts.
    runtime = sorted(
        (key, value) for key, value in options.items()
        if key.startswith(("DSV41_", "VLLM_EXL3_"))
    )
    h.update(json.dumps(runtime, separators=(",", ":")).encode("utf-8"))
    mpath = model_path if model_path is not None else _detect_model_path(env=options)
    h.update(f"model:{mpath}\n".encode("utf-8"))
    if mpath:
        root = Path(mpath)
        for name in ("config.json", "model.safetensors.index.json"):
            path = root / name
            if path.is_file():
                h.update(name.encode("utf-8"))
                with path.open("rb") as f:
                    for chunk in iter(lambda: f.read(1024 * 1024), b""):
                        h.update(chunk)
        # Follow HF snapshot symlinks. In-place replacement can preserve size
        # and mtime, so include the local inode and ctime as well.
        for path in sorted(root.glob("*.safetensors")):
            st = path.stat()
            identity = (path.name, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
            h.update(json.dumps(identity).encode("utf-8"))

    pdir = Path(patch_dir)
    if pdir.is_dir():
        files = sorted(
            p for p in pdir.rglob("*")
            if p.is_file()
            and "__pycache__" not in p.parts
            and not p.name.endswith(".pyc")
            and not any(part.startswith(".") for part in p.relative_to(pdir).parts)
        )
        for p in files:
            rel = p.relative_to(pdir).as_posix()
            h.update(f"patch:{rel}:".encode("utf-8"))
            h.update(p.read_bytes())
            h.update(b"\n")
    return h.hexdigest()


def sentinel_path(sig: str, cache_dir: str | Path = DEFAULT_CACHE_DIR) -> Path:
    return Path(cache_dir) / f"compile_seen_v1_{sig[:16]}.json"


def _receipt(sig: str) -> bytes:
    return (json.dumps({"format": "compile-v1", "sig": sig}) + "\n").encode("ascii")


def _seen(sig: str, path: Path) -> bool:
    # Read only the fixed receipt. Ignore old formats, symlinks and special
    # files without loading an untrusted cache entry into the interpreter.
    expected = _receipt(sig)
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(info.st_mode) or info.st_size != len(expected):
        return False
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    try:
        return os.path.samestat(info, os.fstat(fd)) and os.read(fd, len(expected) + 1) == expected
    finally:
        os.close(fd)


def apply_env_overrides(
    *,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    patch_dir: str | Path = DEFAULT_PATCH_DIR,
    image_id: str | None = None,
    model_path: str | None = None,
    env: dict[str, str] | None = None,
) -> tuple[bool, str, Path]:
    """Record the lookup without changing any environment variable."""
    target_env = os.environ if env is None else env
    _STATE.update(sig=None, sentinel=None, hit=False)
    sig = compute_boot_signature(image_id=image_id, model_path=model_path, patch_dir=patch_dir, env=target_env)
    spath = sentinel_path(sig, cache_dir)
    hit = _seen(sig, spath)
    _STATE.update(sig=sig, sentinel=str(spath), hit=hit)
    status = "hit" if hit else "miss"
    print(f"dsv41: boot self-test cache: {status} (compile history only, checks unchanged) sig={sig[:16]}",
          flush=True)
    return hit, sig, spath


def write_sentinel(sig: str, spath: Path) -> None:
    """Publish a compile receipt atomically. Never write a numerical verdict."""
    from tempfile import NamedTemporaryFile

    spath.parent.mkdir(parents=True, exist_ok=True)
    out = NamedTemporaryFile(dir=spath.parent, prefix=".compile-", delete=False)
    try:
        with out:
            out.write(_receipt(sig))
        os.replace(out.name, spath)
    except BaseException:
        Path(out.name).unlink(missing_ok=True)
        raise


def is_cache_hit() -> bool:
    """Report the lookup at startup, even after this worker compiles."""
    return bool(_STATE.get("hit"))


def apply_module_cache_hit(mod_name: str, mod=None) -> str:
    """Compatibility with previous import hooks. Never change a kernel or verdict."""
    if not enabled() or not is_cache_hit():
        return "miss"
    if mod_name in ("engram_wkv_tp", "prefill_mxfp8_cudnn"):
        return "retained collective checks"
    return "retained numerical checks"


def install_worker_commit_hook() -> str:
    """Record compile completion even when a component selected its stock path."""
    if not enabled():
        return "off"

    from vllm.v1.worker.gpu_worker import Worker

    orig_compile = Worker.compile_or_warm_up_model
    if getattr(orig_compile, "_dsv41_boot_cache_commit", False):
        return "already armed"

    @functools.wraps(orig_compile)
    def wrapped_compile(self, *args, **kwargs):
        res = orig_compile(self, *args, **kwargs)
        sig = _STATE.get("sig")
        spath_str = _STATE.get("sentinel")
        if isinstance(sig, str) and isinstance(spath_str, str) and not _STATE.get("hit"):
            try:
                write_sentinel(sig, Path(spath_str))
                _STATE["sentinel"] = None
                print(f"dsv41: boot compile receipt recorded sig={sig[:16]}", flush=True)
            except Exception as exc:
                print(f"dsv41: boot self-test cache DISABLED -> receipt write failed ({type(exc).__name__})",
                      flush=True)  # LOG_DISARMED
        return res

    wrapped_compile._dsv41_boot_cache_commit = True
    Worker.compile_or_warm_up_model = wrapped_compile
    return "armed"
