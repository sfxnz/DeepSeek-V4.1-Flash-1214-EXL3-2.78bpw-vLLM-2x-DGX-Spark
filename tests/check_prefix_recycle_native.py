# SPDX-License-Identifier: MIT
"""CPU-only controls against a local vLLM 179dd0fa9 package source directory.

Pinned allocator interfaces by contributors to the vLLM project, Apache-2.0.
https://github.com/vllm-project/vllm/tree/179dd0fa9/vllm/v1/core
"""
from __future__ import annotations

import ast
from contextlib import redirect_stdout
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
import logging
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace as NS
from typing import overload
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docker" / "patch"))
import prefix_recycle as policy  # noqa: E402


def native(root):
    env = dict(__name__=__name__, dataclass=dataclass, overload=overload, logger=logging.getLogger(),
               BlockHashWithGroupId=bytes, BlockHash=bytes, NONE_HASH=bytes(32))

    def extract(name, digest, symbols):
        source = (root / "v1/core" / name).read_bytes()
        if sha256(source).hexdigest() != digest:
            raise ValueError("expected pinned vLLM 179dd0fa9 source for " + name)
        tree = ast.parse(source)
        tree.body = [n for n in tree.body if getattr(n, "name", None) in symbols.split()]
        exec(compile(tree, name, "exec"), env)

    extract("kv_cache_utils.py", "0c4b312712598930d2dbdcf917c511de73fe531dd009f5b200e3c945b009bafe",
            "KVCacheBlock FreeKVCacheBlockQueue make_block_hash_with_group_id get_group_id "
            "BlockHashListWithBlockSize resolve_block_hashes _gen_mm_extra_hash_keys "
            "_gen_lora_extra_hash_keys _gen_prompt_embeds_extra_hash_keys generate_block_hash_extra_keys "
            "get_request_block_hasher hash_block_tokens")
    extract("block_pool.py", "ffce99ecd59c88d3d1f65793e77f8d2136ad037cf663d18c4bda418d7d4247e6",
            "BlockPool BlockHashToBlockMap")
    return NS(**env)


def request(salt, image="first", offset=65, token=7):
    req = NS(num_tokens=128, all_token_ids=[7] * 127 + [token], cache_salt=salt,
             mm_features=[NS(identifier=image, mm_position=NS(offset=offset, length=32))],
             block_hashes=[], prompt_embeds=None, lora_request=None)
    hasher = v.get_request_block_hasher(64, lambda x: sha256(pickle.dumps(x)).digest())
    req.block_hashes = hasher(req)
    return req


def scheduler(pool):
    class Scheduler:
        def __init__(self):
            self.connector = self.ec_connector = None
            self.defer_block_free = False
            managers = []
            for group, width in enumerate([64] * 43 + [128] * 3 + [8] * 3 + [64]):
                name = ("SlidingWindowManager" if group < 43 else
                        "CircularBufferManager" if width == 8 else "FullAttentionManager")
                managers.append(type(name, (NS,), {})(kv_cache_group_id=group, block_size=width,
                                sliding_window=128, extra_retained_tokens=0, dcp_world_size=1, pcp_world_size=1))
            c = NS(block_pool=pool, enable_partial_hash_hits=False, single_type_managers=managers)
            self.kv_cache_manager = NS(block_pool=pool, coordinator=c)
    return Scheduler


def ids(pool):
    return [b.block_id for b in pool.free_block_queue.get_all_free_blocks()]


class RecycleTests(unittest.TestCase):
    def setUp(self):
        self.output = StringIO()
        self.enterContext(redirect_stdout(self.output))

    def test_retention_under_pressure(self):
        # Two pages per idle client. The last request must prefill compressed
        # data again after its SWA miss. Keep the first client's window hot.
        def run(active):
            p = v.BlockPool(10, True, 64)
            cls = scheduler(p)
            modules = {"vllm.v1.core.kv_cache_utils": v,
                       "vllm.v1.core.sched.scheduler": NS(Scheduler=cls)}
            with patch.dict(sys.modules, modules):
                if active:
                    policy.install({policy.ENV: "1"})
                    self.assertEqual(policy.install({policy.ENV: "1"}), "already installed")
                else:
                    self.assertEqual(policy.install({}), "off")
                cls()
            blocks = p.get_new_blocks(9)
            requests = [request(f"session{i}") for i in range(4)]
            for i, q in enumerate(requests):
                p.cache_full_blocks(q, [blocks[2*i]], 0, 1, 64, 0)
                p.cache_full_blocks(q, [blocks[2*i+1]], 0, 1, 128, 43)
            p.free_blocks(blocks[:8])
            before = ids(p)
            p.cache_full_blocks(requests[-1], [blocks[-1]], 0, 1, 128, 43)
            self.assertEqual(ids(p), [before[-1]] + before[:-1] if active else before)
            self.assertEqual(p.get_num_free_blocks(), 8)
            extra = p.get_new_blocks(1)
            self.assertIs(extra[0], blocks[7] if active else blocks[0])
            self.assertIsNone(extra[0].block_hash)
            hits = [bool(p.get_cached_block(q.block_hashes[0], [0])) for q in requests]
            if active:
                self.assertIs(p.get_cached_block(requests[-1].block_hashes[1], [43])[0], blocks[-1])
            p.free_blocks([*extra, blocks[-1]])
            self.assertEqual(sorted(ids(p)), list(range(1, 10)))
            self.assertTrue(all(b.ref_cnt == 0 for b in p.blocks[1:]))
            self.assertTrue(p.reset_prefix_cache())
            self.assertTrue(all(b.block_hash is None for b in p.blocks))
            return hits

        self.assertEqual(run(False), [False, True, True, True])
        self.assertEqual(run(True), [True] * 4)
        self.assertIn(policy.LOG_ENGAGED, self.output.getvalue())

    def test_independent_keys_and_retained_blocks(self):
        a = request("one")
        for kind, q in [("salt", request("two")), ("image", request("one", image="other")),
                        ("offset", request("one", offset=66)), ("tool token", request("one", token=8)),
                        *((name, a) for name in ("active", "alias", "partial", "group", "window", "length"))]:
            with self.subTest(kind=kind):
                p = v.BlockPool(6, True, 64)
                policy.arm(scheduler(p)(), v.get_group_id)
                old, new = p.get_new_blocks(2)
                gid = 0 if kind == "window" else 43
                width = 64 if kind == "window" else 128
                if kind == "partial":
                    p.cache_partial_block(a, old, 64, gid, 128)
                else:
                    p.cache_full_blocks(a, [old], 0, 1, width, gid)
                    if kind == "alias":
                        p.cache_partial_block(a, old, 64, gid, 128)
                if kind == "active":
                    p.touch([old])
                p.free_blocks([old])
                before = ids(p)
                refs = old.ref_cnt
                if kind == "partial":
                    p.cache_partial_block(q, new, 64, gid, 128)
                elif kind == "length":
                    p._insert_block_hash(old.block_hash, new, 256)
                else:
                    p.cache_full_blocks(q, [new], 0, 1, width, 44 if kind == "group" else gid)
                self.assertEqual(ids(p), before)
                self.assertEqual(old.ref_cnt, refs)
                self.assertEqual(p._dsv41_recycled_duplicates, 0)

    def test_hit_after_reordering_and_after_reset(self):
        p = v.BlockPool(6, True, 64)
        policy.arm(scheduler(p)(), v.get_group_id)
        q = request("identical")
        for expected in (1, 2):
            old, new = p.get_new_blocks(2)
            p.cache_full_blocks(q, [old], 0, 1, 64, 49)
            p.free_blocks([old])
            before = ids(p)
            p.cache_full_blocks(q, [new], 0, 1, 64, 49)
            self.assertEqual(ids(p), [old.block_id] + before[:-1])
            hit = p.get_cached_block(q.block_hashes[0], [49])
            self.assertIs(hit[0], old)
            p.touch(hit)
            self.assertEqual(ids(p), before[:-1])
            self.assertEqual(old.ref_cnt, 1)
            self.assertEqual(p._dsv41_recycled_duplicates, expected)
            p.free_blocks([old, new])
            self.assertEqual(sorted(ids(p)), list(range(1, 6)))
            self.assertTrue(p.reset_prefix_cache())
            self.assertIsNone(p.get_cached_block(q.block_hashes[0], [49]))

    def test_unsupported_layout_or_transport(self):
        for target, attr, value in [("pool", "enable_kv_cache_events", True),
                                    ("pool", "enable_caching", False),
                                    ("coordinator", "enable_partial_hash_hits", True),
                                    ("scheduler", "connector", object()), ("scheduler", "defer_block_free", True)]:
            p = v.BlockPool(6, True, 64)
            s = scheduler(p)()
            setattr(dict(scheduler=s, pool=p, coordinator=s.kv_cache_manager.coordinator)[target], attr, value)
            original = p._insert_block_hash
            self.assertFalse(policy.arm(s, v.get_group_id))
            self.assertEqual(p._insert_block_hash, original)
        self.assertIn(policy.LOG_DISARMED, self.output.getvalue())


if __name__ == "__main__":
    v = native(Path(sys.argv.pop(1)))
    unittest.main()
