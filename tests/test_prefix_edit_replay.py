"""CPU-only edit checkpoint tests using the repository's pinned e15 scheduler fixture."""

from __future__ import annotations

import contextlib
import io
import os
import pickle
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docker" / "patch"))
import decoder_replay as dr  # noqa: E402
import prefill_dspark_slice as draft  # noqa: E402
import prefix_end_fallback as pef  # noqa: E402


def env(rows):
    return {pef.EDIT_ENV: "1", dr.ENV: str(rows), pef.ENV: "1", draft.ENV: "1", "DSV41_PATCH_STRICT": "1"}


def pinned():
    """Run the real cache_blocks, mask and lookup methods without importing GPU libraries."""
    path = ROOT / "tests" / "fixtures" / "decoder_replay_e15.pin.py"
    pieces = (s.partition("\n") for s in path.read_text().split("\n# ---- ")[1:])
    methods = {h.split()[-1]: body for h, _, body in pieces}
    mod = ModuleType("vllm.v1.core.single_type_kv_cache_manager")
    mod.SlidingWindowSpec = NS
    mod.cdiv = lambda a, b: -(-a // b)
    mod.resolve_block_hashes = lambda hashes, *args, **kwargs: hashes
    body = methods["SingleTypeKVCacheManager.cache_blocks"] + "".join(
        methods["SlidingWindowManager." + k] for k in (
            "_contiguous_blocks_for_hit", "reachable_block_mask", "find_longest_cache_hit",
        )
    )
    exec("class SlidingWindowManager:\n    supports_fine_grained_hash_lookup = False\n" + body, vars(mod))
    data = ModuleType("vllm.v1.core.sched.output")
    data.strip_covered_mm_data = lambda x, *args, **kwargs: x
    with mock.patch.dict(sys.modules, {data.__name__: data}):
        exec("from dataclasses import dataclass\n" + methods["NewRequestData"], vars(data))
    return mod, data


class Pool:
    hash_block_size = 64
    null_block = None

    def __init__(self, rows):
        self._dsv41_replay = dr.CacheGuard(rows, dr.valid_tail(rows, 128, 19), {42}, 256)
        setattr(self, pef.EDIT_ATTR, (rows, 0, 256))
        self.cached = set()

    def cache_full_blocks(self, request, blocks, num_cached_blocks, num_full_blocks, block_size,
                          kv_cache_group_id, block_mask):
        mask = self._dsv41_replay.mask(
            request, num_cached_blocks, num_full_blocks, block_size, kv_cache_group_id, block_mask
        )
        self.cached.update(b for b in range(num_cached_blocks, num_full_blocks)
                           if mask is None or mask[b - num_cached_blocks])

    def get_cached_block(self, block_hash, group_ids):
        if block_hash in self.cached and (block_hash + 1) * 64 <= self.shared:
            return [block_hash] * len(group_ids)
        return None


def config(interval=0):
    return NS(cache_config=NS(block_size=64, prefix_cache_retention_interval=interval,
                              enable_prefix_caching=True),
              speculative_config=NS(method="dspark", draft_model_config=NS(hf_config=NS(sliding_window=128))),
              parallel_config=NS(tensor_parallel_size=2, pipeline_parallel_size=1, data_parallel_size=1,
                                 decode_context_parallel_size=1, prefill_context_parallel_size=1),
              kv_transfer_config=None, ec_transfer_config=None, use_v2_model_runner=True)


def scheduler(rows, data):
    class Scheduler:
        def schedule(self, throttle_prefills=False):
            # V2 advances the live requests after producing NewRequestData.
            scheduled = {item.req_id: 1 for item in data}
            for req_id, q in scheduled.items():
                self.requests[req_id].num_computed_tokens += q
            return NS(scheduled_new_reqs=data, num_scheduled_tokens=scheduled)

    pool = NS(enable_caching=True, hash_block_size=64,
              _dsv41_replay=dr.CacheGuard(rows, pef.edit_tail(rows), range(43), 256))
    managers = []
    for name, width, count in (("SlidingWindowManager", 64, 43), ("FullAttentionManager", 128, 3),
                               ("CircularBufferManager", 8, 3), ("FullAttentionManager", 64, 1)):
        cls = type(name, (NS,), {})
        managers.extend(cls(sliding_window=128, block_size=width, use_eagle=True, cache_hit_alignment_tokens=128,
                            extra_retained_tokens=0, dcp_world_size=1, pcp_world_size=1) for _ in range(count))
    for gid, manager in enumerate(managers):
        manager.kv_cache_group_id = gid
    coordinator = NS(single_type_managers=managers, block_pool=pool, enable_partial_hash_hits=False,
                     num_reprefillable_tokens=0, scheduler_block_size=128, retention_interval=0, eagle_group_ids={42})
    sched = Scheduler()
    sched.requests = {}
    sched.kv_cache_manager = NS(block_pool=pool, coordinator=coordinator)
    sched.connector = sched.ec_connector = None
    sched.use_eagle_block_drop = sched.use_v2_model_runner = True
    sched.vllm_config = config()
    return sched


def worker(rows=4334, interval=0):
    """Use ReplayRunner.add_request with host slot dictionaries instead of device state."""
    return NS(rows=rows, cut=20, end=40, after=19, window=128, mode="exact", anchor_len=2542,
              vllm_config=config(interval), disarmed=None, stages=(), chunk_stages=(),
              prompt_len={}, hit={}, keeps={}, junction={}, multimodal={}, chunk_admitted={}, anchor={})


def request(cls, n, rows, hit=0, junction=0):
    m = cls()
    m.block_pool = Pool(rows)
    m.block_size = 64
    m.kv_cache_group_id = 42
    m.kv_cache_spec = NS(block_size=64, sliding_window=128)
    m.use_eagle = True
    m.dcp_world_size = 1
    m.cache_hit_alignment_tokens = 128
    m.num_cached_block = {"req": hit // 64}
    m.req_to_blocks = {"req": []}
    req = NS(request_id="req", num_prompt_tokens=n, shared_prefix_boundary=junction,
             num_computed_tokens=hit, sampling_params=NS(prompt_logprobs=None))
    setattr(req, dr.ATTR, m.block_pool._dsv41_replay.admit(req, hit))
    return m, req


def lookup(m, n, shared):
    # The pinned hybrid coordinator admits an extra EAGLE block past the full hit.
    m.block_pool.shared = shared
    cap = min(shared, n - 1) // 128 * 128
    max_len = min(n - 1, cap + 64)
    return m.find_longest_cache_hit(range(max_len // 64 + 1), max_len, [42], m.block_pool,
                                    m.kv_cache_spec, True, 128)[1]


class EditTests(unittest.TestCase):
    def setUp(self):
        self.mod, self.data = pinned()
        self.cls = self.mod.SlidingWindowManager
        self.new = []
        self.scheduler = scheduler(4334, self.new)
        self.log = io.StringIO()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        modules = {k: ModuleType(k) for k in ("vllm", "vllm.v1", "vllm.v1.core", "vllm.v1.core.sched")}
        modules["vllm.v1.core.sched.scheduler"] = NS(Scheduler=type(self.scheduler))
        modules.update({m.__name__: m for m in (self.mod, self.data)})
        stack.enter_context(mock.patch.dict(sys.modules, modules))
        stack.enter_context(mock.patch.dict(pef._STATE, engaged=False))
        stack.enter_context(mock.patch.dict(dr._STATE, anchors=0))
        stack.enter_context(mock.patch.object(dr.ReplayRunner, "share_prefix_boundaries",
            lambda runner, batch: setattr(batch, dr.BATCH_PREFIX_ATTR, batch.raw)))
        stack.enter_context(mock.patch.object(draft, "_LOCAL_WARMUP_REQUEST", None))
        stack.enter_context(contextlib.redirect_stdout(self.log))

    def test_disabled_and_bad_config(self):
        old = self.cls.cache_blocks
        old_schedule = type(self.scheduler).schedule
        self.assertEqual(pef.edit_rows_from_env({}), 0)
        self.assertEqual(pef.edit_rows_from_env({**env(4334), pef.EDIT_ENV: "0"}), 0)
        for k, v in ((pef.EDIT_ENV, "2"), (dr.ENV, "2670"), (dr.ENV, "0"), (dr.ENV, "junk"),
                     (pef.ENV, "0"), (draft.ENV, "0"), ("DSV41_PATCH_STRICT", "0")):
            with self.assertRaises(ValueError):
                pef.install({**env(4334), k: v})
        pef.install({})
        self.assertIs(old, self.cls.cache_blocks)
        self.assertIs(old_schedule, type(self.scheduler).schedule)
        self.assertEqual(pef.install({}), "already installed")
        with self.assertRaises(RuntimeError):
            pef.install(env(4334))
        self.assertNotIn(pef.LOG_EDIT_ARMED, self.log.getvalue())

    def test_disabled_keeps_stock_worker_and_scheduler_state(self):
        pef.install({**env(4334), pef.EDIT_ENV: "0"})
        data = self._new_data(self.data.NewRequestData)
        self.new.append(data)
        self.scheduler.schedule()
        self.assertFalse(hasattr(data, pef.EDIT_ATTR))
        share = dr.ReplayRunner.share_prefix_boundaries
        runner = worker()
        with mock.patch.object(dr.ReplayRunner, "add_request", dr.ReplayRunner.add_request):
            draft._check_edit_admissions(0, 256)
            self.assertIs(share, dr.ReplayRunner.share_prefix_boundaries)
            dr.ReplayRunner.add_request(runner, 5, data)
        self.assertEqual(runner.prompt_len, {5: 8192})
        self.assertFalse(hasattr(runner, pef.EDIT_ATTR))

    def test_exact_geometry_all_residues(self):
        for rows in (2670, 2671, 2798, 4334, 6574, 6638, 16000):
            for n in [1, 128, 384, 385, *range(120000, 120128)]:
                p = (n - 1) // 128 * 128
                expected = [p - 128 * (2 ** i) for i in range(1, 12)
                            if p - 128 * (2 ** i) - 128 >= max(0, n - (rows - 2286))]
                self.assertEqual(list(pef.edit_boundaries(n, pef.edit_tail(rows))), expected, (rows, n))

    def test_actual_scheduler_geometry_and_connectors(self):
        self.assertEqual(pef._scheduler_contract(self.scheduler, 4334, 256), (4334, 0, 256))
        c = self.scheduler.kv_cache_manager.coordinator
        cfg = self.scheduler.vllm_config
        for obj, field, value in (
                (self.scheduler, "connector", object()), (self.scheduler, "ec_connector", object()),
                (self.scheduler, "use_eagle_block_drop", False), (cfg, "kv_transfer_config", object()),
                (cfg, "ec_transfer_config", object()), (cfg.speculative_config, "method", "other"),
                (cfg.cache_config, "prefix_cache_retention_interval", 128), (c, "retention_interval", 512),
                (c, "enable_partial_hash_hits", True), (c, "num_reprefillable_tokens", 1),
                (c, "eagle_group_ids", {43}), (c.block_pool, "hash_block_size", 128),
                (c.single_type_managers[3], "use_eagle", False),
                (c.single_type_managers[42], "sliding_window", 256)):
            with mock.patch.object(obj, field, value), self.assertRaises(RuntimeError):
                pef._scheduler_contract(self.scheduler, 4334, 256)

    def test_first_edit_hit_and_peek(self):
        rows = 6638
        pef.install(env(rows))
        self.assertIn(pef.LOG_EDIT_ARMED, self.log.getvalue())
        for n, b, change in ((120000, 115840, 116534), (499968, 495744, 496512)):
            m, req = request(self.cls, n, rows)
            m.cache_blocks(req, n, 0)
            self.assertEqual(lookup(m, n, change), b)
            self.assertEqual(lookup(m, n, b + 63), 0)
            self.assertEqual(lookup(m, n, b + 64), b)
            self.assertEqual(lookup(m, n, n), (n - 65) // 128 * 128)
        self.assertEqual(self.log.getvalue().count(pef.LOG_EDIT_ENGAGED), 1)

    def test_missing_or_stale_owner_preserves_original_mask(self):
        pef.install(env(4334))
        n = 120000
        expected = set(range(1870, 1875))
        for mode in ("missing", "wrong-front", "wrong-tail", "non-eagle", "wrong-group"):
            m, req = request(self.cls, n, 4334)
            if mode == "missing":
                delattr(req, dr.ATTR)
            if mode == "wrong-front":
                setattr(req, dr.ATTR, (n - 2049, 0))
            if mode == "wrong-tail":
                m.block_pool._dsv41_replay.tail -= 1
            if mode == "non-eagle":
                m.use_eagle = False
            if mode == "wrong-group":
                m.kv_cache_group_id = 7
            m.cache_blocks(req, n, 0)
            self.assertEqual(m.block_pool.cached, expected - ({1874} if mode == "non-eagle" else set()))
        # Out-of-context boundaries, including a lone J, cannot gain extra offsets.
        mask = m.reachable_block_mask(0, 1875, 128, m.kv_cache_spec, True, 0, (n - 1,))
        self.assertEqual({i for i, k in enumerate(mask) if k}, expected)
        self.assertNotIn(pef.LOG_EDIT_ENGAGED, self.log.getvalue())

    def test_junction_unchanged_with_untrimmed_resume(self):
        pef.install(env(4334))
        n, h, j = 120000, 115712, 117760
        m, req = request(self.cls, n, 4334, h, j)
        self.assertEqual(getattr(req, dr.ATTR), (0, 0))
        m.cache_blocks(req, n, 0)
        low = {b for b in m.block_pool.cached if 64 * b < n - 2048}
        self.assertEqual(low, set(range(j // 64 - 4, j // 64 + 1)))

    def test_interrupted_owner_is_cleared_before_retry(self):
        pef.install(env(4334))
        n = 120000
        m, req = request(self.cls, n, 4334)
        with mock.patch.object(m.block_pool, "cache_full_blocks", side_effect=RuntimeError("interrupted")):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                m.cache_blocks(req, n, 0)
        self.assertFalse(m.block_pool.cached)
        mask = m.reachable_block_mask(0, 1875, 128, m.kv_cache_spec, True, 0, (n - 1,))
        self.assertEqual(sum(mask), 5)
        m.cache_blocks(req, n, 0)
        self.assertEqual(lookup(m, n, n - 1024), 118912)

    def test_chunk_splits_and_reuse_cover_every_cached_row(self):
        rows = 4334
        pef.install(env(rows))
        for n in (16384, 16385, 16448, 16449, 16511):
            for hit, j in ((0, 0), (0, 8192), (12288, 14336), (15872, 0)):
                for interval in (0, 512, 4096):
                    m, req = request(self.cls, n, rows, hit, j)
                    setattr(m.block_pool, pef.EDIT_ATTR, (rows, interval, 256))
                    written = set()
                    for start in range(hit, n, 509):
                        size = min(n - start, 509)
                        m.cache_blocks(req, start + size, interval)
                        keep, _ = draft.compute_keep_indices(
                            [0, size], [start], [n], 1, size, retention_interval=interval,
                            prefix_boundaries=([n], [j]), edit_tail=pef.edit_tail(rows),
                        )
                        written.update(start + i for i in keep)
                    need = {p for b in m.block_pool.cached for p in range(64 * b, 64 * (b + 1))}
                    self.assertFalse(need - written, (n, hit, j, interval))
                    self.assertTrue(all(hit <= p < n for p in need))

    def test_mixed_batch_and_unsupported_metadata(self):
        cfg = NS(block_size=64, prefix_cache_retention_interval=0)
        batch = NS(query_start_loc_np=[0, 1400, 1401, 2001, 2301], num_reqs=4, num_tokens=2301,
                   num_computed_tokens_np=[118500, 42, 4096, 7000], prefill_len_np=[120000, 42, 4800, 8200])
        setattr(batch, dr.BATCH_PREFIX_ATTR, ([120000, 42, 4200, 8200], [0, 0, 0, -1]))
        keep, intermediate = draft.plan_prefill(batch, cfg, 128, edit_tail=2048)
        self.assertFalse(intermediate)
        self.assertEqual(keep, sorted(set(keep)))
        self.assertTrue(set(range(1400, 2301)) <= set(keep))
        for b in pef.edit_boundaries(120000, 2048):
            self.assertTrue(set(range(b - 128 - 118500, b + 64 - 118500)) <= set(keep))
        self.assertIsNone(draft.plan_prefill(batch, cfg, 256, edit_tail=2048))
        for interval in (None, 65, -128):
            cfg.prefix_cache_retention_interval = interval
            self.assertIsNone(draft.plan_prefill(batch, cfg, 128, edit_tail=2048))

    def _new_data(self, cls, req_id="req", n=8192, hit=0, junction=0, keeps=False):
        m, req = request(self.cls, n, 4334, hit, junction)
        req.request_id = req_id
        if keeps:
            req.sampling_params.prompt_logprobs = 0
            setattr(req, dr.ATTR, m.block_pool._dsv41_replay.admit(req, hit))
        req.prompt_token_ids = [0] * req.num_prompt_tokens
        req.mm_features = []
        req.prompt_embeds = req.prompt_is_token_ids = req.pooling_params = req.lora_request = None
        self.scheduler.requests[req_id] = req
        data = cls.from_request(req, ([],), [0] * max(n, hit + 1, junction + 1))
        if cls is not draft._LOCAL_WARMUP_REQUEST:
            setattr(data, dr.JUNCTION_ATTR, junction)
            setattr(data, dr.ANCHOR_ATTR, dr.anchor_of(req))
        return data

    def test_pickled_admission_requires_matching_workers(self):
        pef.install(env(4334))
        data = self._new_data(self.data.NewRequestData)
        self.new.append(data)
        self.scheduler.schedule()
        self.assertIn(pef.LOG_EDIT_VALIDATED, self.log.getvalue())
        data = pickle.loads(pickle.dumps(data))
        self.assertEqual(getattr(data, pef.EDIT_ATTR), ("req", 8192, 0, 0, False, (6144, 0), (4334, 0, 256)))
        for worker_rows, interval, minimum in ((0, 0, 256), (6574, 0, 256), (4334, 512, 256),
                                                (4334, 0, 128), (4334, 0, 256)):
            with mock.patch.object(dr.ReplayRunner, "add_request", lambda self, idx, new: idx):
                draft._check_edit_admissions(worker_rows, minimum)
                runner = worker(worker_rows, interval)
                add = dr.ReplayRunner.add_request
                if (worker_rows, interval, minimum) == (4334, 0, 256):
                    self.assertEqual(add(runner, 5, data), 5)
                    runner.window = 256
                with self.assertRaises(RuntimeError):
                    add(runner, 5, data)

    def test_scheduler_rejects_wrong_frontier_and_original_hit(self):
        pef.install(env(4334))
        for damaged in ("frontier", "anchor", "hit", "junction"):
            data = self._new_data(self.data.NewRequestData, n=16384, hit=128, junction=4096)
            req = self.scheduler.requests[data.req_id]
            if damaged == "frontier":
                setattr(req, dr.ATTR, (0, 0))
            elif damaged == "anchor":
                delattr(data, dr.ANCHOR_ATTR)
            elif damaged == "hit":
                data.num_computed_tokens = 0
            else:
                req.shared_prefix_boundary = 8192
            self.new[:] = [data]
            with self.subTest(damaged=damaged), self.assertRaises(RuntimeError):
                self.scheduler.schedule()
            self.assertFalse(hasattr(data, pef.EDIT_ATTR))
        self.assertNotIn(pef.LOG_EDIT_VALIDATED, self.log.getvalue())

    def test_target_requires_the_stamped_anchor_before_short_prefill(self):
        pef.install(env(4334))
        self.new.append(self._new_data(self.data.NewRequestData, n=16384, junction=4096))
        self.scheduler.schedule()
        payload = pickle.dumps(self.new[0])
        runner = worker()
        with mock.patch.object(dr.ReplayRunner, "add_request", dr.ReplayRunner.add_request):
            draft._check_edit_admissions(4334, 256)
            add = dr.ReplayRunner.add_request
            share = dr.ReplayRunner.share_prefix_boundaries
            batch = NS(num_reqs=1, num_tokens=1, req_ids=["req"], idx_mapping_np=[5], raw=([16384], [4096]))
            for field, value in ((dr.ANCHOR_ATTR, None), (dr.ANCHOR_ATTR, 0), ("num_computed_tokens", 128),
                                 ("sampling_params", NS(prompt_logprobs=0))):
                data = pickle.loads(payload)
                if value is None:
                    delattr(data, field)
                else:
                    setattr(data, field, value)
                with self.subTest(field=field), self.assertRaises(RuntimeError):
                    add(runner, 5, data)
                self.assertNotIn(5, getattr(runner, pef.EDIT_ATTR))
            data = pickle.loads(payload)
            with mock.patch.object(runner, "anchor_len", 0), self.assertRaises(RuntimeError):
                add(runner, 5, data)
            add(runner, 5, data)
            self.assertEqual(runner.anchor[5], 4096)
            share(runner, batch)
            self.assertEqual(getattr(batch, pef.EDIT_ATTR), (4334, 0, 256))
            for field, value in (("anchor", 0), ("hit", 128), ("keeps", True)):
                with (mock.patch.dict(getattr(runner, field), {5: value}), self.subTest(field=field),
                      self.assertRaises(RuntimeError)):
                    share(runner, batch)
                self.assertIsNone(getattr(batch, pef.EDIT_ATTR))
                self.assertIsNone(getattr(batch, dr.BATCH_PREFIX_ATTR))
            batch.raw = None
            with self.assertRaises(RuntimeError):
                share(runner, batch)

    def test_untrimmed_and_resumed_hits_preserve_the_full_prompt(self):
        pef.install(env(4334))
        self.new.extend([
            self._new_data(self.data.NewRequestData, "resumed", hit=8320, junction=8448),
            self._new_data(self.data.NewRequestData, "logprobs", junction=4096, keeps=True),
        ])
        self.scheduler.schedule()
        runner = worker()
        with mock.patch.object(dr.ReplayRunner, "add_request", dr.ReplayRunner.add_request):
            draft._check_edit_admissions(4334, 256)
            for slot, data in enumerate(self.new):
                dr.ReplayRunner.add_request(runner, slot, data)
            batch = NS(num_reqs=2, req_ids=["resumed", "logprobs"], idx_mapping_np=[0, 1],
                       raw=([8192, 8192], [8448, 4096]))
            dr.ReplayRunner.share_prefix_boundaries(runner, batch)
            self.assertEqual(getattr(batch, pef.EDIT_ATTR), (4334, 0, 256))
            self.assertEqual(runner.anchor, {0: 0, 1: 0})

    def test_local_warmup_and_cached_rebatch(self):
        pef.install(env(4334))
        warmup = NS(NewRequestData=self.data.NewRequestData)
        runner = worker()
        batch = NS(num_reqs=1, req_ids=["req"], idx_mapping_np=[5], raw=([8192], [0]))
        with (mock.patch.dict(sys.modules, {"vllm.v1.worker.gpu.warmup": warmup}),
              mock.patch.dict(os.environ, env(4334)),
              mock.patch.object(dr.ReplayRunner, "add_request", dr.ReplayRunner.add_request)):
            draft.install_edit_warmup()
            draft._check_edit_admissions(4334, 256)
            add = dr.ReplayRunner.add_request
            share = dr.ReplayRunner.share_prefix_boundaries
            local = self._new_data(warmup.NewRequestData)
            for dummy in (local, warmup.NewRequestData(**vars(local))):
                add(runner, 5, dummy)
                share(runner, batch)
                self.assertIs(getattr(batch, pef.EDIT_ATTR), warmup.NewRequestData)
            self.assertNotIn(draft.LOG_EDIT_VALIDATED, self.log.getvalue())
            a, b = [self._new_data(self.data.NewRequestData, name) for name in ("_warmup_0_", "other")]
            for data in (a, b):
                delattr(data, dr.JUNCTION_ATTR)
                with self.assertRaises(RuntimeError):
                    add(runner, 5, data)
                setattr(data, dr.JUNCTION_ATTR, 0)
                with self.assertRaises(RuntimeError):
                    add(runner, 5, data)
                self.new.append(data)
            self.scheduler.schedule()
            add(runner, 5, a)
            add(runner, 3, b)
            batch = NS(num_reqs=2, req_ids=["other", "_warmup_0_"], idx_mapping_np=[3, 5], raw=([8192]*2, [0]*2))
            share(runner, batch)
            self.assertEqual(getattr(batch, pef.EDIT_ATTR), (4334, 0, 256))
            self.assertIn(draft.LOG_EDIT_VALIDATED, self.log.getvalue())
            batch.req_ids.reverse()
            with self.assertRaises(RuntimeError):
                share(runner, batch)
            self.assertIsNone(getattr(batch, pef.EDIT_ATTR))
            self.assertIsNone(getattr(batch, dr.BATCH_PREFIX_ATTR))
            add(runner, 3, local)
            batch.req_ids = ["req", "_warmup_0_"]
            with self.assertRaisesRegex(RuntimeError, "mixed warmup"):
                share(runner, batch)
            self.assertIsNone(getattr(batch, pef.EDIT_ATTR))
            delattr(a, dr.JUNCTION_ATTR)
            with self.assertRaises(RuntimeError):
                add(runner, 5, a)
            self.assertNotIn(5, getattr(runner, pef.EDIT_ATTR))

    def test_draft_store_matches_selected_positions(self):
        class Speculator:
            def __getattr__(self, key):
                return None

            def propose(self, input_batch, *args, last_hidden_states=None, aux_hidden_states=None,
                        dummy_run=False, **kwargs):
                return "stock"

        stores = []
        positions = NS(device="cpu", index_select=lambda axis, indices: indices)
        spec = Speculator()
        spec.model = NS(precompute_and_store_context_kv=lambda *args: stores.append(args))
        spec.vllm_config = config()
        spec.draft_model_config = NS(hf_config=NS(sliding_window=128))
        spec.draft_kv_cache_group_id, spec.draft_kv_cache_group_ids = 0, [0]
        group = NS(is_eagle_group=True, kv_cache_spec=NS(sliding_window=128, block_size=64))
        spec.kv_cache_config = NS(kv_cache_groups=[group])
        spec.block_tables = NS(slot_mappings={0: None}, input_block_tables={0: None},
                               kernel_block_sizes={0: 64}, cp_rank=0, cp_size=1, cp_interleave=1)
        spec.num_query_per_req, spec.max_model_len = 6, 500000
        spec.context_positions, spec._context_slot_mappings, spec._layer_group_idx = positions, [positions], None
        spec.draft_tokens = [0]
        seq = mock.MagicMock()
        seq.__getitem__.return_value.max.return_value.item.return_value = 119500
        batch = NS(query_start_loc_np=[0, 1000], num_reqs=1, num_tokens=1000, has_prefill=True,
                   num_computed_tokens_np=[118500], prefill_len_np=[120000], seq_lens_cpu_upper_bound=seq)
        setattr(batch, dr.BATCH_PREFIX_ATTR, ([120000], [0]))
        fake = {
            "torch": NS(inference_mode=lambda: lambda f: f, int64=int, tensor=lambda rows, **kwargs: rows,
                        cuda=NS(is_current_stream_capturing=lambda: False)),
            "vllm.config.compilation": NS(CUDAGraphMode=None),
            "vllm.v1.kv_cache_interface": NS(SlidingWindowSpec=NS, iter_layer_specs=lambda spec: (spec,)),
            "vllm.v1.worker.gpu.attn_utils": NS(build_slot_mappings_by_layer=None),
            "vllm.v1.worker.gpu.dp_utils": NS(dispatch_cg_and_sync_dp=None),
            "vllm.v1.worker.gpu.spec_decode.dflash.speculator": NS(
                DFlashSpeculator=Speculator, prepare_dflash_inputs=lambda *args: None
            ),
        }
        with (mock.patch.dict(sys.modules, fake), mock.patch.dict(os.environ, env(4334), clear=True),
              mock.patch.dict(draft._STATE), mock.patch.object(dr.ReplayRunner, "add_request", lambda *a: None)):
            draft.install()
            self.assertIn(draft.LOG_EDIT_ARMED, self.log.getvalue())
            args = (batch, None, None, positions, None, None, None, None, None, None, None)
            self.assertEqual(spec.propose(*args, dummy_run=True), "stock")
            with self.assertRaises(RuntimeError):
                spec.propose(*args)
            setattr(batch, pef.EDIT_ATTR, (4334, 0, 256))
            with mock.patch.object(group, "is_eagle_group", False), self.assertRaises(RuntimeError):
                spec.propose(*args)
            for cfg in (NS(), NS(sliding_window=None), NS(sliding_window=256)):
                with mock.patch.object(spec.draft_model_config, "hf_config", cfg), self.assertRaises(RuntimeError):
                    spec.propose(*args)
            with mock.patch.object(draft, "plan_prefill", side_effect=ValueError("bad plan")), self.assertRaises(ValueError):
                spec.propose(*args)
            self.assertNotIn(draft.LOG_EDIT_ENGAGED, self.log.getvalue())
            self.assertEqual(spec.propose(*args), [0])
            self.assertIn(draft.LOG_EDIT_ENGAGED, self.log.getvalue())
            keep = list(range(284, 476)) + list(range(796, 1000))
            self.assertEqual(stores, [(keep, keep, keep)])


if __name__ == "__main__":
    unittest.main()
