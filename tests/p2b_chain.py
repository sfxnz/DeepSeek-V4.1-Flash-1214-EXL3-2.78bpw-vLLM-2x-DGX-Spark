"""Generate the public Dockerfile's P2B sources from the pinned CPU fixtures."""
from functools import lru_cache
import importlib
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docker/patch"))


@lru_cache(maxsize=1)
def stages():
    """Map each stage to its CUDA output. Also patch the e14 Python fixture."""
    build = (ROOT / "docker/Dockerfile").read_text()
    patches = re.findall(r"python3 /opt/dsv41-patch/widen_p2b_(\w+)\.py /opt/vllm-exl3", build)
    cu = (ROOT / "tests/fixtures/p2b_moe.pin.cu").read_text()
    py = (ROOT / "tests/fixtures/exl3_e14.pin.py").read_text()
    outputs = {}
    for stage in patches:
        module = importlib.import_module("widen_p2b_" + stage)
        cu = module.patch_cu(cu)
        outputs[stage] = cu
        if stage in {"kbits", "rows", "rmix"}:
            py = module.patch_py(py)
    compile(py, "exl3.py", "exec")
    return outputs, py
