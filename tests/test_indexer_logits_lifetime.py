# SPDX-License-Identifier: MIT
"""Replay the pinned vLLM 179dd0fa9 sparse prefill loop with weak references.

The optional VLLM_ROOT check also verifies the complete e23 source hash.
No Torch or GPU import.
"""

import ast
from hashlib import sha256
import os
from pathlib import Path
import sys
import textwrap
from types import SimpleNamespace as NS
import unittest
import weakref

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docker/patch"))
import indexer_ragged_decode  # noqa: E402
import indexer_workspace as ws  # noqa: E402
import sm120_page  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixtures/sparse_attn_indexer_prefill_e23.pin.txt"


class Array:
    shape = (101, 2048)

    def __getitem__(self, key):
        return self

    def view(self, *args):
        return self

    def squeeze(self, *args):
        return self

    def stride(self, dim):
        return self.shape[-1] if dim == 0 else 1

    def fill_(self, fill):
        assert fill == -1

    def new_empty(self, shape, dtype):
        return Array()


def replay(source, write, use_candidates=True):
    start = source.index("        for chunk in prefill_metadata.chunks:")
    loop = textwrap.dedent(source[start:source.index("    if has_decode:", start)])
    state = NS(previous=None, alive=[], operations=[])
    arr = Array()

    def allocate(*args, **kwargs):
        state.alive.append(state.previous is not None and state.previous() is not None)
        out = Array()
        state.previous = weakref.ref(out)
        return out

    def record(name):
        def call(logits, *args, **kwargs):
            if name != "merge" or state.previous is not None:
                assert state.previous() is logits
            state.operations.append(name)
        return call

    chunks = [NS(cu_seqlen_ks=arr, cu_seqlen_ke=arr, local_cu_seq_lens=arr,
                 max_local_total_seq_lens=width, skip_kv_gather=skip, local_total_seq_lens=width,
                 block_table=arr, token_start=0, token_end=101)
              for width, skip in ((0, False), (62_000, False), (62_000, True), (499_488, False))]
    scope = dict(
        prefill_metadata=NS(chunks=chunks), q_quant=arr, q_scale=None, weights=arr,
        k_quant_full=arr, k_scale_full=arr, kv_cache=arr, topk_indices_buffer=arr, topk_tokens=512,
        candidate_blocks=arr if use_candidates else None, candidate_write=write, candidate_block_size=8,
        use_fp4_cache=False, current_platform=NS(is_xpu=lambda: False), torch=NS(float32=float),
        dcp_rank=0, dcp_world_size=1, cp_kv_cache_interleave_size=1,
        ops=NS(cp_gather_indexer_k_quant_cache=lambda *args: None,
               top_k_per_row_prefill=record("topk")),
        fp8_fp4_mqa_logits=allocate, _select_candidate_blocks=record("select"),
        _apply_candidate_mask=record("mask"), _merge_dcp_topk_global=record("merge"),
    )
    exec(compile(loop, "<pinned sparse indexer prefill>", "exec"), scope)
    return state.alive, state.operations, "logits" in scope


class LogitsLifetime(unittest.TestCase):
    def test_reject_unknown_source(self):
        with self.assertRaises(ValueError):
            ws.patch_logits_source("        for chunk in prefill_metadata.chunks:\n            pass\n    if has_decode:\n")

    @unittest.skipUnless(os.environ.get("VLLM_ROOT"), "requires extracted vLLM")
    def test_replay_actual_loop(self):
        src = (Path(os.environ["VLLM_ROOT"]) / ws.LOGITS_PATH).read_text()
        src = indexer_ragged_decode.patch_source(sm120_page.patch_persistent_topk_source(src))
        self.assertEqual(sha256(src.encode()).hexdigest(),
                         "6230cdec43f5bca1c44619fba0045e41e0cc5f723331c38434718445c38dc05c")
        out = ws.patch_logits_source(src)
        self.assertEqual(sha256(out.encode()).hexdigest(),
                         "7b27e67ff98c6efc892b45c2ac4105f73cf8f0629bc655240c139010d23005ed")
        self.check_loop(src)

    def test_pinned_prefill_loop(self):
        self.check_loop(FIXTURE.read_text())

    def check_loop(self, src):
        out = ws.patch_logits_source(src)
        self.assertEqual(ws.patch_logits_source(out), out)
        for broken in (out + ws.LOGITS_DEL, src + ws.LOGITS_DEL, src + "    if has_decode:\n"):
            with self.assertRaises(ValueError):
                ws.patch_logits_source(broken)
        self.assertEqual(out.replace(ws.LOGITS_DEL, ""), src)
        ast.parse(out)
        with self.assertRaises(ValueError):
            ws.patch_logits_source(src.replace("clean_logits=False", "clean_logits=True"))
        for write, candidates in ((True, True), (False, True), (False, False)):
            old, calls, old_local = replay(src, write, candidates)
            new, revised, new_local = replay(out, write, candidates)
            self.assertEqual(calls, revised)
            self.assertEqual(old, [False, True, True])
            self.assertEqual(new, [False, False, False])
            self.assertTrue(old_local)
            self.assertFalse(new_local)


if __name__ == "__main__":
    unittest.main()
