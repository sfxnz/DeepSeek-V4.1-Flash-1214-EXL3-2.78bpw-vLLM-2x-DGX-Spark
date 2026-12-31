# SPDX-License-Identifier: MIT
"""CPU contracts for eager mixed-K selection and guarded torch bindings."""

from __future__ import annotations

import importlib.util
import itertools
from pathlib import Path
import sys
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docker/patch"))
sys.path.insert(0, str(ROOT / "tools"))
import moe_rmix_reduce as reduce  # noqa: E402


class Policy(unittest.TestCase):
    def test_defaults_and_prerequisites(self):
        self.assertIsNone(reduce.options({}))
        env = dict(DSV41_MOE_PREFILL_TC="1", DSV41_MOE_PREFILL_FP8="1",
                   DSV41_MOE_PREFILL_BF16_OUT="0")
        for fixed, half in ((0, 1), (1, 0), (1, 1)):
            req = dict(DSV41_MOE_RMIX_FIXED=str(fixed), DSV41_MOE_RMIX_FP16_DN=str(half))
            self.assertEqual(reduce.options({**env, **req}), (bool(fixed), bool(half)))
            for key in env:
                with self.assertRaises(ValueError):
                    reduce.options({**env, **req, key: str(1 - int(env[key]))})
        with self.assertRaises(ValueError):
            reduce.options(dict(env, DSV41_MOE_RMIX_FIXED="2"))

    def test_tile_budget(self):
        budget = 2 * 6 * 2048 * (2 * 5120 + 2 * 1152)
        self.assertEqual(reduce.tile_rows(budget, 6, 5120, 1152, False, 2), 1672)
        self.assertEqual(reduce.tile_rows(budget, 6, 5120, 1152, True, 2), 2176)
        self.assertEqual(reduce.tile_rows(1, 6, 5120, 1152, True, 2), 1)
        with self.assertRaises(ValueError):
            reduce.tile_rows(1, 0, 5120, 1152, False, 2)

    def test_boot_receipt_is_specific(self):
        import engagement_audit as audit
        for fixed, half in ((0, 1), (1, 0), (1, 1)):
            env = {"DSV41_MOE_RMIX_FIXED": str(fixed), "DSV41_MOE_RMIX_FP16_DN": str(half)}
            markers = [m for _, m in audit.expectations(env)[0] if "(rmix fixed=" in m]
            self.assertEqual(len(markers), 1)
            self.assertIn(f"fixed={fixed} fp16_dn={half} backend=split ", markers[0])

    def test_split_requires_matching_rank_receipts_even_after_boot_cache_hit(self):
        import engagement_audit as audit
        import startup_boot_cache as boot
        import moe_prefill_tc as tc
        module = tc.MODULE_PREFIX + tc.source_tag()
        base = {"DSV41_MOE_PREFILL_TC": "1", "DSV41_BOOT_SELFTEST_CACHE": "1"}
        keys = set()
        for fixed, half in ((0, 0), (1, 0), (0, 1), (1, 1)):
            env = dict(base, DSV41_MOE_RMIX_FIXED=str(fixed), DSV41_MOE_RMIX_FP16_DN=str(half))
            keys.add(boot.compute_boot_signature(env=env, model_path="", patch_dir=ROOT / "not-a-patch"))
            if not (fixed or half):
                continue
            other = "dsv41: packed indexer gather armed, prefill logits release armed, loaded capture guard verified (gather rewritten, logits rewritten)\n"
            other += "[woa-requant] fp8 einsum engaged\ndsv41: chat encoder 1214 parity engaged\n"
            other += "dsv41: boot self-test cache: hit (9 verify overrides) sig=0123456789abcdef\n"
            tile = "4096" if fixed else "all"
            receipt = (f"dsv41: moe prefill tc self-check ok (rmix fixed={fixed} fp16_dn={half} "
                       f"backend=split tile={tile} module={module} gu128=0)\n")
            head = other + "(APIServer pid=1) " + receipt
            worker = other + "(Worker_TP1 pid=1) " + receipt
            self.assertEqual(audit.audit({"head": head, "worker": worker}, env), [])
            self.assertEqual(audit.audit({"head": head}, dict(env, NNODES="1")), [])
            self.assertTrue(audit.audit({"head": head}, env))
            self.assertTrue(audit.audit({"head": head, "worker": worker}, base))
            self.assertTrue(audit.audit({"head": head, "worker": worker.replace(module, "stale")}, env))
            for stale in (worker.replace(module, "stale"), worker.replace(f" module={module}", "")):
                self.assertTrue(audit.audit({"head": stale, "worker": stale}, env))
            for bad in (other, worker + receipt, worker.replace("split", "compat"),
                        worker.replace("gu128=0", "gu128=1"),
                        worker.replace(f"tile={tile}", "tile=1" if fixed else "tile=0"),
                        worker.replace(f"fixed={fixed}", f"fixed={1-fixed}"),
                        worker.replace("backend=split", "backend=split cached")):
                self.assertTrue(audit.audit({"head": head, "worker": bad}, env))
        self.assertEqual(len(keys), 4)


def _local(ids, experts, mapping):
    import torch
    flat = ids.flatten()
    if mapping is None:
        return torch.where((flat >= 0) & (flat < experts), flat, experts)
    value = mapping[flat.clamp(0, len(mapping) - 1)]
    return torch.where((flat >= 0) & (flat < len(mapping)) & (value >= 0) & (value < experts),
                       value, experts)


class Binding:
    """Check row indexing and slot ownership using a tiny known projection."""
    MT1 = MT2 = 64

    def __init__(self, case, pairs):
        self.case, self.pairs, self.calls = case, pairs, 0

    def _launch(self, args, pair=None, slot=None, fixed=False, half=False):
        import torch
        self.calls += 1
        x, out, token, w, counts = args[:5]
        self.case.assertEqual(w.dtype, torch.float16)
        self.case.assertEqual(token.dtype, torch.int32)
        self.case.assertEqual(out.dtype, torch.float32)
        self.case.assertEqual(token.numel(), int(counts.sum()))
        self.case.assertTrue(all(t.is_contiguous() for t in (x, out, token, w, counts)))
        if slot is None:
            self.case.assertEqual(out.shape, x.shape)
            slot = token
        elif fixed:
            self.case.assertEqual(out.shape[0], token.numel())
            self.case.assertEqual(slot.sort().values.tolist(), list(range(token.numel())))
            self.case.assertTrue(torch.equal(token, slot // (len(slot) // len(x))))
            # Force all absent slots to zero, even after allocator poisoning.
            out.fill_(float("nan"))
            out[slot[int(counts[:-1].sum()):].long()] = 0
        else:
            self.case.assertTrue(torch.equal(token, slot))
        a2, scales, work1, work2, ctrl = args[16:21] if pair is None else args[14:19]
        self.case.assertEqual(a2.dtype, torch.float16 if half else torch.uint8)
        self.case.assertEqual(a2.size(0), len(token))
        self.case.assertEqual(scales.numel(), 0 if half else len(token) * (a2.size(1) // 128))
        multiplier = 12 if pair is None else 4
        self.case.assertGreaterEqual(ctrl.numel(), multiplier)
        for rows, work in ((64, work1), (64 if half else 128, work2)):
            self.case.assertGreaterEqual(work.numel(), multiplier * (-(-len(token) // rows) + len(self.pairs)))
        cursor = 0
        for expert, count in enumerate(counts[:-1].tolist()):
            if count and pair is not None:
                self.case.assertEqual(pair, self.pairs[expert])
            if count:
                selected = slice(cursor, cursor + count)
                destinations = slot[selected].long()
                values = x[token[selected].long()].float() * w[selected, None].float() * (expert + 1)
                if fixed:
                    out[destinations] = values
                else:
                    out.index_add_(0, destinations, values)
            cursor += count

    def moe_prefill_tc_fp8(self, *args):
        self.case.assertEqual(len(args), 23)
        self.case.assertEqual(args[-1], 2)
        self._launch(args, pair=args[19:21], half=True)

    def moe_prefill_tc_fp8_rmix(self, *args):
        self.case.assertEqual(len(args), 23)
        self.case.assertEqual(args[-1], 1)
        self._launch(args)

    def moe_prefill_tc_rmix_split(self, *args):
        self.case.assertEqual(len(args), 25)
        self._launch(args[:3] + args[4:-1], slot=args[3], fixed=args[-1], half=args[-2] == 2)


class StripeBinding(Binding):
    def __init__(self, case, pairs):
        super().__init__(case, pairs)
        self.stripes = 0

    def moe_prefill_tc_rmix_stripes(self, *args):
        import torch
        self.case.assertEqual(len(args), 26)
        x, half = args[:2]
        target = args[-1]
        self.case.assertTrue(args[-2])
        self.case.assertEqual(target.shape, x.shape)
        self.case.assertEqual(half.size(1) * 2, x.size(1))
        self.case.assertEqual(half.size(1) % 128, 0)
        self.stripes += 1
        full = torch.empty((half.size(0), x.size(1)), dtype=torch.float32)
        super().moe_prefill_tc_rmix_split(x, full, *args[2:-1])
        for first in (0, half.size(1)):
            window = slice(first, first + half.size(1))
            half.copy_(full[:, window])
            torch.sum(half.view(len(x), -1, half.size(1)), dim=1,
                      dtype=torch.float32, out=target[:, window])


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch CPU tensors")
class Routes(unittest.TestCase):
    def test_half_width_down_reuses_one_route_projection(self):
        import torch
        h, k, inter = 256, 6, 128
        pairs = [(2, 3), (3, 2), (4, 4)]
        gu, dn = map(list, zip(*pairs))
        layer = types.SimpleNamespace(
            _exl3_ptrs=dict.fromkeys(range(9)), _exl3_k_gu_list=gu, _exl3_k_d_list=dn,
            _exl3_k_gu_arr=torch.tensor(gu, dtype=torch.uint8), _exl3_k_d_arr=torch.tensor(dn, dtype=torch.uint8),
            _exl3_intermediate_local=inter,
        )
        real_budget = 2 * 6 * 2048 * (2 * 5120 + 2 * 1152)
        self.assertEqual(reduce.stripe_rows(real_budget, k, 5120, 1152), 4096)
        self.assertEqual(reduce.stripe_rows(real_budget, k, 128, 1152), 0)
        budget = 16 * k * (2 * h + 2 * inter)
        capacity = reduce.stripe_rows(budget, k, h, inter)
        full = reduce.tile_rows(budget, k, h, inter, True, 2)
        self.assertEqual(capacity, 16)
        self.assertLess(full, capacity)
        gen = torch.Generator().manual_seed(121404)
        for rows in (full, full + 1, capacity, capacity + 1, 2 * capacity - 1):
            x = torch.randn((rows, h), generator=gen).bfloat16()
            ids = torch.randint(-1, len(pairs) + 1, (rows, k), generator=gen)
            ids[0] = -1
            ids[1, :2] = 2
            weights = torch.rand((rows, k), generator=gen)
            weights.masked_fill_((ids < 0) | (ids >= len(pairs)), float("nan"))
            for half in (False, True):
                args = (x, ids, weights, layer, len(pairs), None, 10., _local, range(9),
                        (True, half), budget)
                ref = reduce.apply(Binding(self, pairs), *args)
                mod = StripeBinding(self, pairs)
                result = reduce.apply(mod, *args)
                self.assertTrue(torch.equal(ref.view(torch.int32), result.view(torch.int32)))
                self.assertEqual(mod.calls, -(-rows // capacity))
                self.assertEqual(mod.stripes, rows // capacity + int((rows % capacity) > full))
                compat = reduce.apply(mod, *args, compat=True)
                self.assertTrue(torch.equal(ref.view(torch.int32), compat.view(torch.int32)))

    def test_empty_and_malformed_layouts_never_launch(self):
        import torch
        layer = types.SimpleNamespace(
            _exl3_ptrs=dict.fromkeys(range(9)), _exl3_k_gu_list=(2,), _exl3_k_d_list=(4,),
            _exl3_k_gu_arr=torch.tensor([2], dtype=torch.uint8),
            _exl3_k_d_arr=torch.tensor([4], dtype=torch.uint8), _exl3_intermediate_local=128,
        )
        mod = Binding(self, [(2, 4)])

        def run(rows, fixed):
            x = torch.ones((rows, 128), dtype=torch.bfloat16)
            ids = torch.zeros((rows, 6), dtype=torch.long)
            return reduce.apply(mod, x, ids, ids.float(), layer, 1, None, 10., _local, range(9),
                                (fixed, True), 10000)

        for fixed in (True, False):
            out = run(0, fixed)
            self.assertEqual(out.shape, (0, 128))
            self.assertEqual(out.dtype, torch.float32)
        reduce._check_layout(layer, 1)
        layer._exl3_k_d_list = (7,)
        with self.assertRaises(ValueError):
            run(1, True)
        layer._exl3_k_d_list = (4,)
        layer._exl3_k_d_arr = torch.tensor([4], dtype=torch.long)
        with self.assertRaises(ValueError):
            run(1, False)
        self.assertEqual(mod.calls, 0)

    def test_mixed_ks_masks_tails_and_tiling(self):
        import torch
        pairs = list(itertools.product((2, 3, 4), repeat=2)) + [(2, 3), (3, 4)]
        gu, dn = map(list, zip(*pairs))
        experts = len(pairs)
        layer = types.SimpleNamespace(
            _exl3_ptrs=dict.fromkeys(range(9)), _exl3_k_gu_list=gu, _exl3_k_d_list=dn,
            _exl3_k_gu_arr=torch.tensor(gu, dtype=torch.uint8), _exl3_k_d_arr=torch.tensor(dn, dtype=torch.uint8),
            _exl3_intermediate_local=128,
        )
        gen = torch.Generator().manual_seed(1214)
        mapping = torch.tensor(list(range(experts - 1, -1, -1)) + [-1, experts])
        for rows, k in ((1, 1), (8, 6), (19, 3), (131, 6)):
            h = 128
            x = torch.randint(-3, 4, (rows, 2 * h), generator=gen).bfloat16()[:, ::2]
            ids = torch.randint(-1, experts + 3, (rows, k), generator=gen)
            w = torch.randint(0, 4, (rows, k), generator=gen).float()
            ids[0].fill_(-1)
            if rows > 1:
                ids[1] = 2
                ids[2, 0] = 2 ** 40
            for table in (None, mapping):
                local = _local(ids, experts, table).view(rows, k)
                w_bad = w.masked_fill(local == experts, float("nan"))
                scale = torch.where(local == experts, 0, w * (local + 1)).sum(1)
                expected = x.float() * scale[:, None]
                for fixed, half in ((True, False), (True, True), (False, True)):
                    for compat in (False, True):
                        mod = Binding(self, pairs)
                        actual = reduce.apply(mod, x, ids, w_bad, layer, experts, table, 10.,
                                              _local, range(9), (fixed, half), 7 * k * h * 6, compat=compat)
                        self.assertTrue(torch.equal(actual, expected))
                        self.assertEqual(actual.dtype, torch.float32)
                        tiles = -(-rows // reduce.tile_rows(7 * k * h * 6, k, h, 128, not compat, 2))
                        self.assertEqual(mod.calls, (tiles if fixed else 1) * (9 if half and compat else 1))
