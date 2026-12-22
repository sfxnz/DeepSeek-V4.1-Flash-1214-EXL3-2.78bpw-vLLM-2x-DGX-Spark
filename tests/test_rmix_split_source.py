# SPDX-License-Identifier: MIT
"""Static ABI, row partition and epilogue checks for the optional split path."""

from pathlib import Path
import re
import unittest


PATCH = Path(__file__).resolve().parents[1] / "docker/patch"
CU = (PATCH / "moe_prefill_tc.cu").read_text()
CUH = (PATCH / "moe_prefill_tc.cuh").read_text()
BUCKET = (PATCH / "moe_prefill_tc_rmix_buckets.cuh").read_text()


class SplitSource(unittest.TestCase):
    def test_stripe_columns_keep_full_weight_stride(self):
        self.assertIn('m.def("moe_prefill_tc_rmix_stripes"', CU)
        self.assertEqual(CUH.count("const int nt = (SLOT ? columns : hidden) >> 7;"), 2)
        self.assertEqual(CUH.count("const int col0 = local_col + (SLOT ? first : 0);"), 2)
        self.assertEqual(CUH.count("s_tok[r] * columns + local_col + 4 * lane"), 2)
        self.assertEqual(CUH.count("s_tok[r] * hidden + col0 + 4 * lane"), 4)
        self.assertIn("const int n16 = hidden >> 4;", CUH)
        self.assertIn("columns / 4, slots, dest, cnt + n_exp", CU)
        self.assertIn("ctrl[4 * threadIdx.x + kCtrlTicket2] = 0;", CU)
        self.assertIn("for (int first : {0, columns})", CU)
        self.assertIn("at::sum_out(target, view, at::IntArrayRef{1}, false, at::kFloat);", CU)
        self.assertLess(CU.index("restart_dn<<<1, 3"), CU.index("down(std::true_type{}, first)"))
        self.assertLess(CU.index("down(std::true_type{}, first)"), CU.index("at::sum_out("))

    def test_launch_and_slot_abi(self):
        args = CU.split("void moe_prefill_tc_rmix_split(", 1)[1].split(")\n{", 1)[0]
        self.assertEqual([token.split()[-1] for token in args.split(",")], [
            "x", "out", "token_sorted", "slot_sorted", "weight_sorted", "counts",
            "gate_t", "gate_suh", "gate_svh", "up_t", "up_suh", "up_svh", "down_t",
            "down_suh", "down_svh", "k_gu_arr", "k_d_arr", "a2", "a2_scale",
            "items1", "items2", "ctrl", "limit", "fp8_mode", "fixed",
        ])
        self.assertIn('m.def("moe_prefill_tc_rmix_split"', CU)
        self.assertEqual(CU.count('launch_gu_fp8<K, true, false>(device, stream, xp, hidden, inter, slots,'), 1)
        self.assertIn('launch_dn<K, false, SLOT>(device, stream, hidden, inter, tb, dest', CU)
        self.assertIn('launch_dn_fp8<K, false, SLOT>(device, stream, hidden, inter, slots, tb, dest', CU)
        self.assertEqual(CUH.count("else if constexpr (SLOT)"), 2)
        self.assertEqual(CUH.count("store_slot4(reinterpret_cast<float*>(out)"), 2)
        self.assertIn("clear_skipped_slots<<<", CU)
        self.assertIn("dest = slot_sorted[slots - n + i]", CU)
        self.assertIn("dest, cnt + n_exp", CU)
        self.assertIn("add.rn.ftz.f32", CUH)

    def test_dn_worklists_fit_scratch(self):
        self.assertIn("template <int DN_ROWS, int GU_ROWS = kMt1Fp8>", BUCKET)
        self.assertIn("const int c2 = (n + DN_ROWS - 1) / DN_ROWS;", BUCKET)
        self.assertIn("r += DN_ROWS", BUCKET)
        self.assertIn("min(DN_ROWS, n - r)", BUCKET)
        self.assertIn("dsv41_tc_rmix::worklist_kernel_rmix<kMt2Fp8, kMt1Fp8>", CU)
        for name, size in (("kMt2", 64), ("kMt2Fp8", 128)):
            self.assertIn(f"schedule(std::integral_constant<int, {name}>", CU)
            self.assertEqual(int(re.search(rf"constexpr int {name} = (\d+)", CUH)[1]), size)
            counts = [0, 1, 63, 64, 65, 127, 128, 129, 150, 257, 0, 0]
            for shift in range(3):
                work = [[] for _ in range(3)]
                start = 0
                for expert, n in enumerate(counts):
                    for r in range(0, n, size):
                        work[(expert + shift) % 3].append((start + r, min(n - r, size)))
                    start += n
                capacity = -(-start // size) + len(counts)
                self.assertTrue(all(len(group) <= capacity for group in work))
                visited = sorted(r for group in work for first, width in group
                                 for r in range(first, first + width))
                self.assertEqual(visited, list(range(start)))
