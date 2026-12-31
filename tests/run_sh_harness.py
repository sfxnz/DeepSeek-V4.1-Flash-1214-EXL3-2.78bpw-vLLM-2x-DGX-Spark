#!/usr/bin/env python3
"""Dry-run run.sh on the head with docker/ssh/scp stubbed, CPU only.

The ssh stub runs the worker command locally in an empty env (like a real
ssh login), so the worker `docker run` shows exactly what the ssh line
forwards. No real docker, ssh or GPU call is made: the stubs come first on
PATH, and CONTAINER_NAME / GATEWAY_CONTAINER_NAME / WORKER_HOST / PORT /
VLLM_PORT are test-only values.

run.sh runs from a copy in a temp dir (docker/, tools/ and gateway/ symlinked),
so its .run-state never lands in the repo. HOME is the temp dir, where the
gateway's deepseek-recipe wheel counts as unpacked already (gateway_site=False
leaves it out). The docker stub keeps per-rank container state; STUB_* env
knobs make a rank or the gateway die or an API never come up.

    python3 tests/run_sh_harness.py        # print worker + head (+ gateway) docker run argv
    python3 tests/run_sh_harness.py NUM_SPECULATIVE_TOKENS_PER_BATCH=1-2:5,3-4:3   # with run.sh env set
    python3 tests/run_sh_harness.py API_GATEWAY=0
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = "sfxnz/DeepSeek-V4.1-Flash-1214-EXL3"
CONTAINER = "dsv41-dryrun-harness"
GATEWAY = "dsv41-dryrun-gateway"

_LOG = r'''#!/usr/bin/env python3
import json, os, sys
ROLE = os.environ.get("STUB_ROLE") or os.environ.get("ROLE", "head")
with open(os.environ["STUB_LOG"], "a") as fh:
    fh.write(json.dumps({"tool": os.path.basename(sys.argv[0]),
                         "role": ROLE,
                         "argv": sys.argv[1:]}) + "\n")
'''

STUBS = {
    # Per-rank state: <STUB_STATE>/<role> lists running containers.
    # STUB_HEAD_EXITS=1: the head container is never listed as running (`ps -a` still lists it).
    # STUB_GATEWAY_EXITS=1: the same for the gateway container (on the head).
    # STUB_WORKER_PS_OK=N: only the first N head-side `ssh worker docker ps` list it.
    # STUB_WORKER_PS_ERRORS=N: fail the first N live status probes after launch.
    # STUB_WORKER_NO_IMAGE=1: `docker image inspect` fails on the worker.
    # `docker logs`: STUB_LOGS_HEAD / STUB_LOGS_WORKER, STUB_LOGS_GATEWAY for the gateway container.
    # `docker inspect`: prints STUB_INSPECT.
    "docker": _LOG + r'''
from pathlib import Path
state = Path(os.environ["STUB_STATE"]) / ROLE
names = state.read_text().split() if state.exists() else []
cmd = sys.argv[1:2]

gateway = os.environ["STUB_GATEWAY_NAME"]
def container_id(name):
    return f"{ROLE}-{name}-id"
def metadata(name):
    return state.parent / f"{ROLE}.{name}.json"
def arguments(name):
    if metadata(name).exists():
        return json.loads(metadata(name).read_text())
    return ["/opt/dsv41-gateway/dsv41_gateway.py", "--served-model-name",
            "deepseek-ai/DeepSeek-V4.1-Flash-1214"]
def owner(name):
    args = arguments(name)
    if "--label" in args:
        return args[args.index("--label") + 1].split("=", 1)[1]
    return os.environ.get("STUB_ORPHAN_OWNER", "unrelated")
def by_id():
    return next((n for n in names if sys.argv[-1] == container_id(n)), None)

if sys.argv[1:3] == ["image", "inspect"]:
    if ROLE == "worker" and os.environ.get("STUB_WORKER_NO_IMAGE") == "1":
        sys.exit(1)
    if "-f" in sys.argv:
        print(os.environ.get("STUB_IMAGE_LABELS", "null"))
elif cmd == ["run"]:
    name = sys.argv[sys.argv.index("--name") + 1]
    if name in names:
        sys.exit(125)
    state.write_text(" ".join(names + [name]))
    if os.environ.get("STUB_COLLISION") == ("gateway" if name == gateway else ROLE):
        sys.exit(125)
    metadata(name).write_text(json.dumps(sys.argv[1:]))
    print(container_id(name))
elif cmd == ["ps"]:
    # An exited container is not running, but `ps -a` (and `docker logs`) still find it.
    if ROLE == "head" and os.environ.get("STUB_HEAD_EXITS") == "1" and "-a" not in sys.argv:
        names = [n for n in names if n != os.environ.get("CONTAINER_NAME")]
    if ROLE == "head" and os.environ.get("STUB_GATEWAY_EXITS") == "1" and "-a" not in sys.argv:
        names = [n for n in names if n != gateway]
    if os.environ.get("STUB_ROLE") == "worker" and "-a" not in sys.argv and "--filter" in sys.argv:
        counter = state.with_suffix(".ps")
        n = int(counter.read_text()) if counter.exists() else 0
        counter.write_text(str(n + 1))
        if n < int(os.environ.get("STUB_WORKER_PS_ERRORS", "0")):
            sys.exit(1)
        if "STUB_WORKER_PS_OK" in os.environ and n >= int(os.environ["STUB_WORKER_PS_OK"]):
            names = []
    if "--filter" in sys.argv:
        launch_id = sys.argv[sys.argv.index("--filter") + 1].split("=", 2)[2]
        names = [n for n in names if owner(n) == launch_id]
    if any("{{.ID}}" in a for a in sys.argv):
        names = [f"{container_id(n)} {n}" for n in names]
    print("\n".join(names))
elif cmd == ["rm"]:
    assert by_id() and "-f" not in sys.argv
    state.write_text(" ".join(n for n in names if n != by_id()))
elif cmd == ["stop"]:
    assert by_id() and sys.argv[2:-1] == ["--signal", "SIGTERM", "--time", "-1"]
elif cmd == ["logs"]:
    assert by_id()
    print(os.environ.get("STUB_LOGS_GATEWAY" if by_id() == gateway else "STUB_LOGS_" + ROLE.upper(), ""))
elif cmd == ["inspect"]:
    if "--type" in sys.argv:
        assert by_id()
        if "{{.State.Running}}" in sys.argv:
            print("false" if os.environ.get("STUB_HEAD_EXITS") == "1" else "true")
            sys.exit(0)
        print(owner(by_id()))
        args = arguments(by_id())
        print(next((x.split("=", 1)[1] for x in args if x.startswith("dsv41.recipe.admission=")), ""))
        if "--entrypoint" in args:
            args = args[args.index("--entrypoint") + 3:]
        print("\n".join(args))
    else:
        print(os.environ.get("STUB_INSPECT", ""))
''',
    "ssh": _LOG + r'''
import subprocess
args = [a for a in sys.argv[1:] if a != "-q"]
while args and args[0] == "-o":
    args = args[2:]
if args[:1] == ["--"]:
    args = args[1:]
cmd = args[1] if len(args) > 1 else ""
env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME") or k.startswith("STUB_")}
if cmd.startswith("ROLE=worker ") and cmd.endswith("bash -s"):
    sys.exit(subprocess.run(["bash", "-c", cmd], env=env).returncode)
if cmd.startswith("if docker image inspect "):
    print("1")
    sys.exit(0)
if cmd.startswith("test -d ") and ".cache/dsv41-1214/patches/" in cmd:
    sys.exit(subprocess.run(["bash", "-c", cmd], env=env).returncode)
if cmd.startswith("bash -euo pipefail -c ") and "publish_worker_patch" in cmd:
    from pathlib import Path
    rc = subprocess.run(["bash", "-c", cmd], env=env).returncode
    if rc == 0 and os.environ.get("STUB_PATCH_CORRUPT") == "1":
        root = Path(os.environ["HOME"]) / ".cache/dsv41-1214/patches"
        for patch in root.glob("*/sitecustomize.py"):
            patch.write_text("# changed after staging")
    sys.exit(rc)
if args[1:] == ["bash", "-seuo", "pipefail"]:
    env["STUB_ROLE"] = "worker"
    sys.exit(subprocess.run(args[1:], env=env).returncode)
if cmd.startswith("docker "):
    env["STUB_ROLE"] = "worker"
    sys.exit(subprocess.run(["bash", "-c", cmd], env=env).returncode)
''',
    "scp": _LOG,
    "hostname": "#!/bin/sh\necho head.invalid\n",
    "sudo": _LOG + "sys.exit(1)\n",
    "sleep": "#!/bin/sh\nexit 0\n",
    "ip": r"""#!/bin/sh
if [ "$4" = get ]; then
  [ "${STUB_NO_ROUTE:-}" != 1 ] || exit 1
  echo "$5 dev $7 src ${STUB_WORKER_IP:-192.0.2.2}"
elif [ "${ROLE:-}" = worker ]; then
  [ "${STUB_NO_WORKER_IP:-}" != 1 ] || exit 1
  echo '2: fabric inet 192.0.2.3/24'
else
  [ "${STUB_NO_HEAD_IP:-}" != 1 ] || exit 1
  echo '2: fabric inet 192.0.2.1/24'
fi
""",
    # STUB_CURL_FAIL=1: no API ever comes up. STUB_CURL_FAIL_PORT=N: only 127.0.0.1:N never does.
    # A download (-o FILE) copies STUB_CURL_FILE there, or fails like an HTTP error without it.
    "curl": _LOG + r'''
args = sys.argv[1:]
if "-o" in args:
    if not os.environ.get("STUB_CURL_FILE"):
        sys.exit(22)
    import shutil
    shutil.copyfile(os.environ["STUB_CURL_FILE"], args[args.index("-o") + 1])
    sys.exit(0)
url = next((a for a in args if a.startswith("http")), "")
port = os.environ.get("STUB_CURL_FAIL_PORT")
if os.environ.get("STUB_CURL_FAIL") == "1" or (port and f"127.0.0.1:{port}/" in url):
    sys.exit(7)
if url.endswith("/load"):
    if "--header" in args:
        assert args[args.index("--header") + 1] == "@-"
        header = sys.stdin.read()
        assert header.startswith("X-DSV41-Drain: ")
        if os.environ.get("STUB_REJECT_WORKER_BARRIER") == "1":
            sys.exit(22)
        nonce = header.split()[1]
        print(f"dsv41-drained:{nonce}:200", end="")
        sys.exit(0)
    print('{"server_load":0}')
    sys.exit(0)
if url.endswith("/metrics"):
    print("vllm:num_requests_running 0")
    print("vllm:num_requests_waiting 0")
    sys.exit(0)
print(json.dumps({"data":[{"id":os.environ.get("SERVED_NAME","deepseek-ai/DeepSeek-V4.1-Flash-1214")}]}))
''',
}
# vLLM prints this when the headless worker starts connecting to the head.
WORKER_LAUNCH_LINE = "INFO [serve.py:217] Launching vLLM headless multiproc executor, with head node address"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _serve_env() -> dict:
    import yaml

    recipe = yaml.load((ROOT / "recipe.yaml").read_text(), Loader=yaml.BaseLoader)
    return recipe["serve"]["env"]


def _revision() -> str:
    return _serve_env()["SNAPSHOT_SHA"]


def gateway_wheel(**extra: str) -> tuple[str, str, str]:
    """(wheel file name, unpack dir name, pinned sha256) as run.sh derives them from its env."""
    env = {**_serve_env(), **extra}
    whl = env["GATEWAY_WHEEL_URL"].rsplit("/", 1)[1]
    return whl, "-".join(whl.split("-")[:2]), env["GATEWAY_WHEEL_SHA256"]


def dry_run(make_snapshot: bool = True, gateway_site: bool = True, home_files: dict[str, bytes] | None = None,
            running: dict[str, list[str]] | None = None, **extra: str) -> dict:
    """Run ./run.sh as the head with stubs.

    Returns head/worker/gateway docker run argv, all stub calls, the files run.sh
    left in .run-state and in the gateway cache (gateway_cache), and the env run.sh
    ran with. AUDIT and WARMUP default to off here; pass them to test. gateway_site:
    the pinned wheel is unpacked already (as after a first boot); home_files: files
    to write under the temp HOME first; running: {role: container names} up before
    run.sh starts.
    """
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        repo = tmp / "repo"
        repo.mkdir()
        shutil.copy2(ROOT / "run.sh", repo / "run.sh")
        shutil.copy2(ROOT / "stop.sh", repo / "stop.sh")
        for sub in ("docker", "tools", "gateway"):
            (repo / sub).symlink_to(ROOT / sub)
        gateway_cache = tmp / ".cache" / "dsv41-gateway"
        if gateway_site:
            _, site, sha = gateway_wheel(**extra)
            (gateway_cache / site / "deepseek_recipe").mkdir(parents=True)
            (gateway_cache / site / "deepseek_recipe" / "__init__.py").write_text("")
            (gateway_cache / site / ".sha256").write_text(sha + "\n")
        for rel, data in (home_files or {}).items():
            (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp / rel).write_bytes(data)
        state = tmp / "state"
        state.mkdir()
        for role, names in (running or {}).items():
            (state / role).write_text(" ".join(names))
        bindir = tmp / "bin"
        bindir.mkdir()
        for name, body in STUBS.items():
            path = bindir / name
            path.write_text(body)
            path.chmod(0o755)
        path_env = f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}"
        for tool in ("docker", "ssh", "scp"):
            if shutil.which(tool, path=path_env) != str(bindir / tool):
                raise RuntimeError(f"{tool} stub is not first on PATH")
        cache = tmp / "hf"
        snap = cache / "hub" / f"models--{MODEL.replace('/', '--')}" / "snapshots" / extra.get("SNAPSHOT_SHA", _revision())
        if make_snapshot:
            snap.mkdir(parents=True)
            (snap / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": "exl3"}}))
        log = tmp / "calls.jsonl"
        log.touch()
        env = {
            "PATH": path_env,
            "HOME": str(tmp),
            "HF_TOKEN": "",
            "STUB_LOG": str(log),
            "STUB_RUN_SH": str(repo / "run.sh"),
            "STUB_STATE": str(state),
            "STUB_LOGS_WORKER": WORKER_LAUNCH_LINE,
            "HF_CACHE": str(cache),
            "CONTAINER_NAME": CONTAINER,
            "GATEWAY_CONTAINER_NAME": GATEWAY,
            "WORKER_HOST": "dryrun-no-such-host",
            "PORT": str(_free_port()),
            "VLLM_PORT": str(_free_port()),
            "AUDIT": "off",
            "WARMUP": "0",
        }
        env.update(extra)
        env["STUB_GATEWAY_NAME"] = env["GATEWAY_CONTAINER_NAME"]
        proc = subprocess.run(
            [str(repo / "run.sh")], cwd=str(tmp), env=env, capture_output=True, text=True, timeout=120
        )
        calls = [json.loads(line) for line in log.read_text().splitlines()]
        run_state = repo / ".run-state"
        files = {p.name: p.read_text() for p in run_state.iterdir()} if run_state.is_dir() else {}
        cached = {p.relative_to(gateway_cache).as_posix(): p.read_bytes()
                  for p in gateway_cache.rglob("*") if p.is_file()} if gateway_cache.is_dir() else {}
    runs = {}
    for c in calls:
        if c["tool"] == "docker" and c["argv"][:1] == ["run"]:
            name = c["argv"][c["argv"].index("--name") + 1]
            runs["gateway" if name == env["GATEWAY_CONTAINER_NAME"] else c["role"]] = c["argv"]
    return {
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "head": runs.get("head"),
        "worker": runs.get("worker"),
        "gateway": runs.get("gateway"),
        "scp": [c["argv"] for c in calls if c["tool"] == "scp"],
        "calls": calls,
        "run_state": files,
        "gateway_cache": cached,
        "env": env,
    }


def container_env(argv: list[str]) -> dict[str, str]:
    """-e NAME=VALUE pairs of a docker run argv."""
    out = {}
    for flag, val in zip(argv, argv[1:]):
        if flag == "-e":
            name, _, value = val.partition("=")
            out[name] = value
    return out


def image_and_args(argv: list[str]) -> tuple[str, list[str]]:
    """(image, vllm serve argv) of a docker run argv."""
    i = argv.index("--entrypoint")
    return argv[i + 2], argv[i + 3 :]


def flag_value(args: list[str], flag: str) -> str:
    return args[args.index(flag) + 1]


if __name__ == "__main__":
    res = dry_run(**dict(arg.split("=", 1) for arg in sys.argv[1:]))
    if res["returncode"] != 0 or not res["head"] or not res["worker"]:
        sys.stderr.write(res["stdout"] + res["stderr"])
        sys.exit(1)
    for role in ("worker", "head", "gateway"):
        if res[role]:
            print(f"# {role}")
            print("docker " + shlex.join(res[role]))
            print()
    sys.stderr.write(res["stderr"])
