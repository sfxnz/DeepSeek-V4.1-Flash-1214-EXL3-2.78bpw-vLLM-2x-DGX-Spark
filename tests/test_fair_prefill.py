# SPDX-License-Identifier: MIT
"""Exercise the optional cap against the pinned scheduler, using CPU fixtures."""
from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
from itertools import product
from types import MethodType, SimpleNamespace as NS
import unittest

import test_sched_prefill_cap as pin

from fair_prefill import _share, fair_plan, fair_share, supported


def scheduler(count=8, prompt=12288, *, slots=16, fair=True, async_=True, pages=8738, limit=0):
    """Actual V1 loop. Tiny manager doubles expose sizing and never assert capacity."""
    s = pin.make_scheduler(async_, lpt=limit, max_seqs=slots, budget=2048)
    s._dsv41_replay_geometry = (2670, 21, 40)
    s.num_spec_tokens = s.num_lookahead_tokens = 5
    s.dynamic_sd_lookup = [0, 5, 5, 3, 3, 2, 2, 2, 2] + [1] * max(0, slots - 8)
    s.vllm_config.speculative_config.max_num_new_slots_for_drafting = 4
    s.vllm_config.parallel_config = NS(pipeline_parallel_size=1)
    s.vllm_config.max_concurrent_batches = 2 if async_ else 1
    s.kv_cache_config.num_blocks = pages
    s.kv_cache_manager.watermark_blocks = 0

    def group(name, size):
        return type(name, (), dict(block_size=size, dcp_world_size=1, pcp_world_size=1,
                                   sliding_window=128, extra_retained_tokens=0))()

    managers = ([group("SlidingWindowManager", 64) for _ in range(43)]
                + [group("CircularBufferManager", 8) for _ in range(3)]
                + [group("FullAttentionManager", 128) for _ in range(3)]
                + [group("FullAttentionManager", 64)])
    s.kv_cache_manager.coordinator = NS(single_type_managers=managers)
    s.schedule = MethodType(pin.spc.wrap(type(s).schedule, 2048, 1, fair=fair), s)
    for i in range(count):
        s.add_request(pin.FakeRequest(str(i), prompt, 512))
    return s


def step(s):
    with redirect_stdout(StringIO()):
        return s.schedule().num_scheduled_tokens


class FairPrefillTests(unittest.TestCase):
    def test_rounding_and_reassigning_unused_rows(self):
        for needs in product(range(1, 6), repeat=3):
            for left in range(1, 18):
                expected = max(x for x in range(9) if sum(min(x, n) for n in needs) <= left)
                self.assertEqual(_share(8, left, list(needs)), expected)

    def test_admission_source_pin(self):
        source = pin.segments()["Scheduler.schedule"]
        self.assertTrue(supported(source))
        self.assertFalse(supported(source.replace("self.max_num_running_reqs", "another_limit")))

    def test_single_and_disabled(self):
        self.assertEqual(step(scheduler(1)), {"0": 2044})
        self.assertEqual(step(scheduler(fair=False)), {"0": 2044})

    def test_no_hard_concurrency_bound(self):
        for n in (4, 8, 16, 17, 32):
            s = scheduler(n, 4096, slots=32, pages=139810)
            budget = 2048 // n - 4
            self.assertEqual(step(s), {str(i): budget for i in range(n)})
            self.assertEqual(s.max_num_running_reqs, 32)

    def test_draft_and_main_budgets(self):
        s = scheduler()
        self.assertEqual(fair_share(s, 2048), 252)
        s.max_num_scheduled_tokens = 800
        self.assertEqual(fair_share(s, 2048), 100)
        s.max_num_scheduled_tokens = 2048
        s.vllm_config.speculative_config.max_num_new_slots_for_drafting = 6
        self.assertEqual(fair_share(s, 2048), 250)

    def test_asynchronous_capacity(self):
        # Every active verifier can still need its widest pending tile.
        s = scheduler(prompt=16384)
        self.assertEqual(set(step(s).values()), {190})
        self.assertEqual(set(step(s).values()), {252})
        self.assertEqual(set(step(scheduler(prompt=16384, async_=False)).values()), {252})
        self.assertEqual(s.scheduler_config.long_prefill_token_threshold, 0)

    def test_preserve_user_threshold_and_watermark(self):
        self.assertEqual(set(step(scheduler(limit=100)).values()), {100})
        s = scheduler(prompt=16384)
        s.kv_cache_manager.watermark_blocks = 512
        self.assertLess(fair_share(s, 2048), 190)

    def test_overflow_queue_keeps_fifo(self):
        s = scheduler(18, 8192, slots=4)
        self.assertEqual(step(s), {str(i): 508 for i in range(4)})
        self.assertEqual(fair_share(s, 2048), 508)
        self.assertEqual([q.request_id for q in s.waiting], [str(i) for i in range(4, 18)])

    def test_active_decoders_keep_their_rows(self):
        s = scheduler(prompt=128)
        step(s)
        s.add_request(pin.FakeRequest("p", 12288, 512))
        # Eight 3-row verifies, 4 extra slots for each request including p.
        self.assertEqual(fair_share(s, 2048), 1988)
        s.prefill_capacity_bound = True
        self.assertEqual(step(s), {**{str(i): 3 for i in range(8)}, "p": 1988})

    def test_fallback_for_non_text_and_unusual_layouts(self):
        s = scheduler()
        s.requests["0"].mm_features = [NS()]
        self.assertEqual(fair_share(s, 2048), 2048)
        s = scheduler()
        s.kv_cache_manager.coordinator = NS(single_type_managers=[NS()])
        self.assertEqual(fair_share(s, 2048), 2048)
        for field, value in (("connector", NS()), ("defer_block_free", True),
                             ("num_waiting_for_streaming_input", 1), ("is_encoder_decoder", True)):
            s = scheduler()
            setattr(s, field, value)
            self.assertEqual(fair_share(s, 2048), 2048)
        s = scheduler()
        s.scheduler_config.enable_chunked_prefill = False
        self.assertEqual(fair_share(s, 2048), 2048)

    def test_preserve_atomic_multimodal_floor(self):
        s = scheduler()
        s.scheduler_config.disable_chunked_mm_input = True
        s.requests["1"].mm_features = [NS(mm_position=NS(length=1024))]
        self.assertEqual(step(s), {"0": 2044})

    def test_no_early_admission_when_oversubscribed(self):
        s = scheduler(prompt=32768)
        self.assertEqual(fair_share(s, 2048), 2048)
        self.assertEqual(step(s), {"0": 2044})

    def test_cli_cannot_clip_one_token_cached_admission(self):
        for fair in (False, True):
            for async_ in (False, True):
                s = scheduler(1, 65, fair=fair, async_=async_, limit=1)
                s.dynamic_sd_lookup = None
                s._spec_token_placeholders = [-1] * 5
                s._get_local_prefix_cache_hit = lambda _: (pin.FakeBlocks(), 64, 0, False)
                self.assertEqual(step(s), {"0": 6})
                self.assertEqual(s.scheduler_config.long_prefill_token_threshold, 1)

    def test_cli_cannot_clip_running_verify_or_one_token_waiter(self):
        s = scheduler(1, 128)
        s.dynamic_sd_lookup = None
        s._spec_token_placeholders = [-1] * 5
        step(s)
        s.scheduler_config.long_prefill_token_threshold = 1
        s.add_request(pin.FakeRequest("tail", 1, 20))
        self.assertEqual(step(s), {"0": 6, "tail": 6})
        self.assertEqual(s.scheduler_config.long_prefill_token_threshold, 1)

    def test_atomic_offset_one_survives_cli_and_recipe_thresholds(self):
        for count in (1, 2):
            for base in (1, 100, 248):
                for fair in (False, True):
                    s = scheduler(count, 512, fair=fair, limit=base)
                    s.scheduler_config.disable_chunked_mm_input = True
                    req = s.requests["0"]
                    req.has_encoder_inputs = True
                    req.mm_features = [NS(mm_position=NS(offset=1, length=256))]

                    def check_image(request, start, count, budget, shift_computed_tokens):
                        # A partial atomic item at offset 1 rolls back to zero.
                        self.assertEqual((start, shift_computed_tokens), (0, 1))
                        return [], count if count >= 257 else 0, budget, []

                    s._try_schedule_encoder_inputs = check_image
                    self.assertEqual(step(s)["0"], 257)
                    self.assertEqual(s.scheduler_config.long_prefill_token_threshold, base)

    def test_active_share_defers_unfit_waiter_then_releases_it(self):
        s = scheduler(prompt=16384)
        step(s)
        s.add_request(pin.FakeRequest("big", 65024, 512))
        self.assertEqual(step(s), {str(i): 252 for i in range(8)})
        self.assertEqual([r.request_id for r in s.waiting], ["big"])
        self.assertEqual(s.max_num_running_reqs, 16)
        # Simulate completion of the old cohort before the next scheduling call.
        s.running.clear()
        self.assertEqual(step(s), {"big": 2044})
        self.assertEqual(s.max_num_running_reqs, 16)
        self.assertFalse(s._dsv41_fair_ids)

    def test_maximal_eligible_fcfs_prefix(self):
        s = scheduler(prompt=16384)
        step(s)
        for rid, size in (("short", 64), ("big", 65024), ("later", 32)):
            s.add_request(pin.FakeRequest(rid, size, 512))
        rows = step(s)
        self.assertEqual(rows["short"], 64)
        self.assertEqual(len(rows), 9)
        self.assertEqual([r.request_id for r in s.waiting], ["big", "later"])
        self.assertTrue(s.prefill_capacity_bound)
        self.assertEqual(s.max_num_running_reqs, 16)

    def test_ineligible_image_does_not_widen_active_text(self):
        for slots in (8, 16):
            s = scheduler(prompt=16384, slots=slots)
            step(s)
            s.scheduler_config.disable_chunked_mm_input = True
            s.scheduler_config.long_prefill_token_threshold = 248
            image = pin.FakeRequest("image", 1900, 512)
            image.has_encoder_inputs = True
            image.mm_features = [NS(mm_position=NS(offset=1, length=1800))]
            s.add_request(image)
            self.assertEqual(step(s), {str(i): 248 for i in range(8)})
            self.assertIs(s.waiting.peek_request(), image)
            self.assertEqual(s.max_num_running_reqs, slots)

    def test_admission_and_threshold_restored_on_error(self):
        s = scheduler(prompt=16384, limit=500)
        step(s)
        s.add_request(pin.FakeRequest("big", 65024, 512))
        s.kv_cache_manager.fail_next = True
        with self.assertRaises(RuntimeError):
            step(s)
        self.assertEqual(s.scheduler_config.long_prefill_token_threshold, 500)
        self.assertEqual(s.max_num_running_reqs, 16)
        self.assertEqual([r.request_id for r in s.waiting], ["big"])

    def test_release_non_text_as_soon_as_wide_prefills_retire(self):
        s = scheduler(prompt=16384)
        step(s)
        request = pin.FakeRequest("image", 64, 128)
        request.mm_features = [NS(mm_position=NS(offset=1, length=20))]
        s.add_request(request)
        for r in s.running:
            r.is_prefill_chunk = False
            r.num_computed_tokens = r.num_tokens
            r.num_in_flight_tokens = 64
        self.assertEqual(fair_plan(s, 1075), (1075, 8))
        for r in s.running:
            r.num_in_flight_tokens = 3
        self.assertEqual(fair_plan(s, 1075), (1075, None))

    def test_invalid_option_fails_before_installation(self):
        for value, cap in (("yes", "2048"), ("1", "0")):
            with self.assertRaises(ValueError):
                pin.spc.install({"DSV41_SCHED_FAIR_PREFILL": value, pin.spc.ENV_CAP: cap})


if __name__ == "__main__":
    unittest.main()
