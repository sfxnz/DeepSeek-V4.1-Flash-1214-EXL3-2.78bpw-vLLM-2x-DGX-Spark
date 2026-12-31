# SPDX-License-Identifier: MIT
"""CPU-only checks for the opt-in path. No service, device or compiler imports."""
import ast
from contextlib import redirect_stdout
import functools
import hashlib
import importlib.util
import io
import operator
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as State
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docker/patch"
ORDER = SRC / "ordered_index49.py"
PIN = "320fa058949613e02d194f559e6f6eefa040d8f969088961ed94fcdd14d31d67"
FLAG = "DSV41_ORDERED_INDEX"
ARM = "dsv41: ordered index49 armed sources=8 k=512 ratios=1,2 scratch=pass"
CAPTURE = "dsv41: ordered index49 capture sources=8"
PASS = f"[rank] {ARM}\n[rank] {CAPTURE}\x1b[0m\n"
spec = importlib.util.spec_from_file_location("ordered_audit", ROOT / "tools/engagement_audit.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def require(value):
    if not value:
        raise ValueError("invalid CPU fixture or out-of-bounds access")


def runtime_tree():
    data = ORDER.read_bytes()
    require(hashlib.sha256(data).hexdigest() == PIN)
    return ast.parse(data)


# Execute the Python kernel AST with bounded integer vectors. This models integer
# data flow and guards. Only a real GPU can verify compilation and graph capture.
def broadcast(x, n):
    if isinstance(x, Vec):
        require(len(x) == n)
        return x
    return [x] * n


def binary(op):
    def apply(self, other):
        return Vec(map(op, self, broadcast(other, len(self))))
    return apply


class Vec(list):
    __lt__ = binary(operator.lt)
    __ge__ = binary(operator.ge)
    __eq__ = binary(operator.eq)
    __ne__ = binary(operator.ne)
    __and__ = binary(operator.and_)
    __or__ = binary(operator.or_)
    __add__ = binary(operator.add)
    __sub__ = binary(operator.sub)

    def __bool__(self):
        raise ValueError("vector condition")


class Pointer:
    def __init__(self, data, offset=0, writable=False):
        self.data = data
        self.offset = offset
        self.writable = writable

    def __add__(self, value):
        off = value + self.offset if isinstance(value, Vec) else self.offset + value
        return Pointer(self.data, off, self.writable)


class TL:
    constexpr = int

    @staticmethod
    def arange(begin, end):
        return Vec(range(begin, end))

    @staticmethod
    def load(ptr):
        d, i = ptr.data, ptr.offset
        if isinstance(i, Vec):
            require(min(i) >= 0 and max(i) < len(d))
            return Vec(d[j] for j in i)
        require(0 <= i < len(d))
        return d[i]

    @staticmethod
    def store(ptr, src, mask=None):
        require(ptr.writable)
        if mask is None and isinstance(ptr.offset, Vec):
            mask = [True] * len(ptr.offset)
        if mask is None:
            require(0 <= ptr.offset < len(ptr.data))
            ptr.data[ptr.offset] = src
            return
        for i, x, use in zip(ptr.offset, src, mask, strict=True):
            require(0 <= i < len(ptr.data))
            if use:
                ptr.data[i] = x

    @staticmethod
    def sort(values):
        require(len(values) == 512)
        return Vec(sorted(values))

    @staticmethod
    def gather(values, indices, axis):
        require(axis == 0 and len(values) == len(indices) == 512)
        require(min(indices) >= 0 and max(indices) < len(values))
        return Vec(values[k] for k in indices)

    @staticmethod
    def histogram(values, size):
        require(min(values) >= 0 and max(values) < size)
        counts = Vec([0] * size)
        for x in values:
            counts[x] += 1
        return counts

    @staticmethod
    def where(cond, a, b):
        return Vec(x if ok else y for ok, x, y in
                   zip(cond, broadcast(a, len(cond)), broadcast(b, len(cond)), strict=True))

    @staticmethod
    def sum(values, axis):
        require(axis == 0)
        return sum(values)

    def program_id(self, axis):
        require(axis == 0)
        return self.row

    def num_programs(self, axis):
        require(axis == 0)
        return self.rows


class Host(ast.NodeTransformer):
    def visit_Call(self, node):
        if isinstance(node.func, ast.Attribute) and node.func.attr == "to":
            require(len(node.args) == 1)
            return self.visit(node.func.value)
        return self.generic_visit(node)


class RowSelection(unittest.TestCase):
    def setUp(self):
        tree = runtime_tree()
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                     and n.name in ("_order", "_sample")]
        self.assertEqual([n.name for n in tree.body], ["_order", "_sample"])
        tree.body[0].decorator_list.clear()
        scope = dict(tl=TL())
        exec(compile(Host().visit(tree), str(ORDER), "exec"), scope)
        self.op = State(**scope)

    def check(self, data, ratio, expected, codes):
        count = len(data[0])
        self.op.tl.rows = count
        for trace in (False, True):
            ids = [v for row in data[0] for v in row]
            self.assertEqual(len(ids), count * 512)
            report = [-1] * count
            args = (Pointer(ids, writable=True), *(Pointer(x) for x in data[1:]), len(data[5]),
                    Pointer(report, writable=True) if trace else None, ratio, trace)
            for i in range(count):
                self.op.tl.row = i
                self.op._order(*args)
                out = ids[512*i:512*(i+1)]
                self.assertEqual(out, expected[i], (trace, ratio, i))
                self.assertEqual(sorted(out), sorted(data[0][i]), (trace, ratio, i))
            self.assertEqual(ids, [v for row in expected for v in row])
            self.assertEqual(report, codes if trace else [-1] * count)

    def test_startup_rows(self):
        for ratio in (1, 2):
            data, expected, codes = self.op._sample(ratio)
            self.check(data, ratio, expected, codes)
            rejected = [(pos + 1) // ratio for pos, code in zip(data[1], codes) if code == 4]
            self.assertTrue(any(0 < n <= 512 for n in rejected))
            self.assertTrue(any(n > 512 for n in rejected))

    def test_malformed_inputs_at_selection_boundary(self):
        for ratio in (1, 2):
            for visible in (17, 512, 513, 4097, 2147483647 // ratio):
                active = min(visible, 512)
                ids = list(range(active))[::-1] + [-1] * (512 - active)
                bad = []
                for wrong in (-2147483648, -1, ids[0], visible, 2147483647):
                    row = ids.copy()
                    row[active - 1] = wrong
                    bad.append(row)
                if active < 512:
                    bad.append(ids[:-1] + [0])
                data = self.metadata(bad, visible, ratio)
                self.check(data, ratio, bad, [4] * len(bad))

    def test_distinct_cutoff_choices_stay_distinct(self):
        # Two valid selections differ only at the cutoff. Ordering cannot resolve a tie.
        a, b = list(range(512)), list(range(511)) + [512]
        rows = [a[::-1], a[217:] + a[:217], b[::-1], b[3:] + b[:3]]
        for ratio in (1, 2):
            self.check(self.metadata(rows, 513, ratio), ratio, [a, a, b, b], [6] * 4)

    @staticmethod
    def metadata(rows, visible, ratio):
        n = len(rows)
        length = visible * ratio
        return (rows, [length - 1] * n, [True] * n, [False] * n,
                list(range(n)), [length] * n, list(range(n + 1)), list(range(n)))


class Receipts(unittest.TestCase):
    def test_rank_pair_and_strict_audit(self):
        logs = dict(head=PASS, worker=PASS, gateway="")
        self.assertEqual(audit.check_ordered_index(logs, "1"), [])
        self.assertTrue(audit.check_ordered_index(logs, "maybe"))
        for off in ("0", ""):
            self.assertTrue(audit.check_ordered_index(logs, off))
            self.assertEqual(audit.check_ordered_index({"head": "normal"}, off), [])
        self.assertTrue(audit.check_ordered_index(dict(head=PASS), "1"))
        self.assertTrue(audit.check_ordered_index(dict(logs, gateway=PASS), "1"))
        for bad in (ARM, CAPTURE, CAPTURE + "\n" + ARM, PASS * 2, PASS.replace("=8", "=7"),
                    PASS + "dsv41: ordered index49 DISABLED bind", PASS + "dsv41: ordered index49 BYPASS"):
            for rank in ("head", "worker"):
                broken = {**logs, rank: bad}
                self.assertTrue(audit.check_ordered_index(broken, "1"))
        self.assertTrue(any("ordered index" in m for m in audit.audit(broken, {FLAG: "1"})))

    def test_wrong_module(self):
        self.assertEqual(hashlib.sha256(ORDER.read_bytes()).hexdigest(), PIN)
        with TemporaryDirectory() as d:
            path = Path(d) / ORDER.name
            path.write_bytes(ORDER.read_bytes() + b"# drift\n")
            self.assertTrue(audit.check_ordered_index(dict(head=PASS, worker=PASS), "1", path.parent))


class Binding(unittest.TestCase):
    def test_actual_guard_and_argument_identity(self):
        src = (SRC / "dspark_adaptive.py").read_text()
        arm, = [n for n in ast.parse(src).body if getattr(n, "name", "") == "arm"]
        guard, = [n for n in arm.body if isinstance(n, ast.If) and FLAG in ast.unparse(n.test)]
        branch = compile(ast.Module([guard], []), "arm", "exec")
        self.assertLess(src.index("_STATE = state"), src.index(FLAG))
        self.assertLess(src.index(FLAG), src.index('if env.get("DSV41_ROUTE_TRAFFIC"'))
        runner, state = object(), object()
        bind = Mock()
        with patch.dict(sys.modules, ordered_index49=State(arm=bind)):
            for env in ({}, {FLAG: "0"}, {FLAG: "1"}):
                exec(branch, dict(env=env, runner=runner, state=state))
                if env.get(FLAG) != "1":
                    bind.assert_not_called()
            bind.assert_called_once_with(runner, state)
        with patch.dict(sys.modules, ordered_index49=None), redirect_stdout(io.StringIO()) as out:
            exec(branch, dict(env={}))
            self.assertEqual(out.getvalue(), "")
            exec(branch, dict(env={FLAG: "1"}))
            self.assertIn("DISABLED import", out.getvalue())

    def test_capture_order_eager_and_invalid_layout(self):
        # Exercise the actual host wrapper with shape-only inputs and a launch spy.
        context = State(attn_metadata=None)
        events = []
        capture = Mock(return_value=True)
        fake = State(bool="bool", int32="i32", int64="i64", cuda=State(is_current_stream_capturing=capture))
        scope = dict(torch=fake, functools=functools, _launch=lambda *args: events.append(args))
        tree = runtime_tree()
        tree.body = [n for n in tree.body if isinstance(n, ast.Assign)
                     or getattr(n, "name", "") in ("_Order", "_require", "_layout")]
        exec(compile(tree, str(ORDER), "exec"), scope)

        def tensor(dtype, *shape):
            return State(shape=shape, ndim=len(shape), is_contiguous=lambda: True, dtype=dtype, device=0)

        def prior(q, kv, positions, output):
            events.append(output)
            return output

        ids, mask = tensor("i32", 2048, 512), tensor("bool", 2048)
        order = scope["_Order"](lambda: context, ids, mask)
        sm = State(num_decode_tokens=24, num_prefill_tokens=1, num_decodes=4, num_prefills=1,
                   block_size=64, is_valid_token=tensor("bool", 2048), token_to_req_indices=tensor("i32", 2048),
                   seq_lens=tensor("i32", 5), query_start_loc=tensor("i32", 6), slot_mapping=tensor("i64", 2048))
        args = tensor("q", 2048), object(), tensor("i64", 2048), object()
        with redirect_stdout(io.StringIO()) as out:
            for i in (2, 8, 14, 20, 24, 28, 32, 36):
                ratio = 2 if i < 20 else 1
                layer = State(layer_id=i, forward_mqa=prior, swa_cache_layer=State(prefix="swa"),
                              compress_ratio=ratio, topk_indices_buffer=ids)
                hook = order.wrap(layer)
                context.attn_metadata = None
                self.assertIs(hook(*args), args[-1])
                self.assertEqual(events, [args[-1]])
                events.clear()
                self.assertEqual(out.getvalue(), "")
                context.attn_metadata = dict(swa=sm)
                self.assertIs(hook(*args), args[-1])
                launch, returned = events
                rows, tensors, requests, r = launch
                self.assertEqual((rows, requests, r), (25, 5, ratio))
                self.assertIs(tensors[0], ids)
                self.assertIs(tensors[2], sm.is_valid_token)
                self.assertIs(tensors[3], mask)
                self.assertIs(returned, args[-1])
                events.clear()
            self.assertEqual(out.getvalue().splitlines(), [CAPTURE])
            capture.return_value = False
            sm.num_prefill_tokens = 2024
            hook(*args)
            self.assertEqual(events[0][0], 2048)
            self.assertEqual(capture.call_count, 8)
            events.clear()
            scope["_launch"] = Mock(side_effect=RuntimeError("launch failed"))
            with self.assertRaisesRegex(RuntimeError, "launch failed"):
                hook(*args)
            self.assertEqual(events, [])
            sm.slot_mapping = tensor("i64", 2047)
            hook(*args)
            hook(*args)
            self.assertEqual(events, [args[-1], args[-1]])
            self.assertEqual(out.getvalue().splitlines(), [CAPTURE, "dsv41: ordered index49 BYPASS"])


class OfflineLauncher(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.root = self.home / "checkout with spaces"
        self.module = self.root / ORDER.relative_to(ROOT)
        for name in ("serve-compact.sh", "serve.sh", "run.sh", "tools/kv_preflight.py",
                     "tools/kv_capacity_model.py", ORDER.relative_to(ROOT)):
            dest = self.root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / name, dest)
        self.bin = self.home / "bin"
        self.bin.mkdir()
        for name in ("bash", "dirname", "awk", "sort", "paste", "tr"):
            (self.bin / name).symlink_to(shutil.which(name))
        (self.bin / "python3").symlink_to(sys.executable)

    def invoke(self, script="run.sh", **settings):
        env = dict(PATH=str(self.bin), HOME=str(self.home), VALIDATE_ONLY="1", AUDIT="strict",
                   PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", DSV41_ORDERED_INDEX="1")
        env.update(settings)
        if env[FLAG] is None:
            del env[FLAG]
        result = subprocess.run([str(self.root / script)], env=env, cwd=self.home,
                                capture_output=True, text=True, timeout=30)
        self.assertFalse((self.root / ".run-state").exists())
        return result

    def test_pair_and_absent_default(self):
        body = (self.root / "run.sh").read_text()
        forward = body.split("\nFORWARD_ENVS=(\n", 1)[1].split("\n)", 1)[0]
        self.assertEqual(forward.split().count(FLAG + "=0"), 1)
        self.assertIn('verify_args+=("DSV41_ORDERED_INDEX=1")', body)
        for script in ("run.sh", "serve-compact.sh"):
            enabled = self.invoke(script)
            self.assertEqual(enabled.returncode, 0, enabled.stderr)
            self.assertIn("validate-only spec=dspark", enabled.stdout)
        self.module.unlink()
        for script in ("run.sh", "serve-compact.sh"):
            self.assertNotEqual(self.invoke(script).returncode, 0)
            absent = self.invoke(script, **{FLAG: None})
            off = self.invoke(script, **{FLAG: "0"})
            self.assertEqual(off.returncode, 0, off.stderr)
            self.assertEqual((absent.returncode, absent.stdout, absent.stderr), (0, off.stdout, off.stderr))

    def test_staged_worker_only_skips_pretransfer_digest(self):
        worker = dict(ROLE="worker", ORCHESTRATE="0", DSV41_LAUNCH_ID="fixture", DSV41_PATCH_SHA="f" * 64)
        self.module.unlink()
        before = self.invoke(**worker, PREFLIGHT_ONLY="1")
        self.assertEqual(before.returncode, 0, before.stderr)
        after = self.invoke(**worker, SKIP_LOCAL_PREFLIGHT="1")
        self.assertNotEqual(after.returncode, 0)
        self.assertIn("matching ordered_index49.py", after.stderr)

    def test_reject_incompatible_overrides_and_drift(self):
        for settings in ({FLAG: "yes"}, {"TP": "1"}, {"NNODES": "1"}, {"SPEC": "none"},
                         {"BLOCK_SIZE": "32"}, {"DSV41_DSPARK_ADAPTIVE": "0"},
                         {"DSV41_DSPARK_CONF_GATE": "1"}, {"DSV41_DSPARK_TAIL_NGRAM": "1"},
                         {"DSV41_PATCH_STRICT": "0"}, {"AUDIT": "warn"}, {"WARMUP": "0"},
                         {"ORCHESTRATE": "0"}, {"ENFORCE_EAGER": "1"},
                         {"SPEC_CONFIG": '{"method":"dspark","num_speculative_tokens":1}'},
                         {"COMPILATION_CONFIG": '{"cudagraph_mode":"PIECEWISE"}'},
                         {"COMPILATION_CONFIG": '{"cudagraph_mode":"FULL","cudagraph_capture_sizes":[]}'}):
            with self.subTest(settings=settings):
                self.assertNotEqual(self.invoke(**settings).returncode, 0)
        self.module.write_bytes(ORDER.read_bytes() + b"# drift\n")
        drift = self.invoke()
        self.assertNotEqual(drift.returncode, 0)
        self.assertIn("matching ordered_index49.py", drift.stderr)


if __name__ == "__main__":
    unittest.main()
