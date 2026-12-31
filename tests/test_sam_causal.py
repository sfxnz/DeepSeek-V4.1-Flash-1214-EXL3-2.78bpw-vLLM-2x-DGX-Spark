# SPDX-License-Identifier: MIT
"""CPU checks for causal suffix copying with the pinned vLLM async scheduler."""

from __future__ import annotations

import io
import random
import sys
import unittest
from contextlib import ExitStack, contextmanager, redirect_stdout
from pathlib import Path
from types import SimpleNamespace as Obj

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docker" / "patch"))

import dspark_block2 as b2
import sam_draft_ext as sam


def _reference(tokens, pattern, min_match, maximum, skip, factor):
    """Brute-force longest suffix, longest usable tail, then newest source."""
    for length in range(len(pattern), min_match - 1, -1):
        best = []
        for start in range(len(tokens) - skip - length - 1, -1, -1):
            if tokens[start : start + length] == pattern[-length:]:
                pos = start + length + skip
                tail = tokens[pos : pos + min(maximum, max(1, int(factor * length)))]
                if len(tail) > len(best):
                    best = tail
        if best:
            return length, best
    return 0, []


class CausalMatches(unittest.TestCase):
    def test_online_against_brute_force(self):
        rng = random.Random(1214)
        for vocab in (1, 2, 4, 16, 130000):
            index = sam.CausalSuffixAutomaton()
            tokens = []
            for _ in range(100):
                tokens.append(rng.randrange(vocab))
                index.extend(tokens[-1])
                n = rng.randint(1, 12)
                stop = rng.randrange(1, len(tokens) + 1)
                for pattern in (
                    tokens[-n:], tokens[max(0, stop - n) : stop],
                    [rng.randrange(vocab) for _ in range(n)],
                ):
                    args = (rng.randint(1, 5), rng.randint(1, 15), rng.randint(0, 16), rng.choice((0.5, 1, 1.5)))
                    self.assertEqual(index.query(pattern, *args), _reference(tokens, pattern, *args))

    def test_repeated_and_ambiguous_suffixes(self):
        index = sam.CausalSuffixAutomaton()
        prefix = [1, 2, 3, 4]
        index.extend_many(prefix + [10, 11, 12, 13, 14, 15] + prefix + [20, 21, 22, 23, 24, 25] + prefix)
        self.assertEqual(index.query(prefix, 4, 3, 2), (4, [22, 23, 24]))
        # The more recent source no longer has enough lookahead.
        self.assertEqual(index.query(prefix, 4, 3, 10), (4, [20, 21, 22]))
        index.extend_many([0] * 4096)
        self.assertEqual(index.query([0] * 32, 4, 10, 11), (32, [0] * 10))
        with self.assertRaises(ValueError):
            index.query(prefix, 4, 1, -1)

    def test_copied_prompt_after_commit_and_nonrepeated_control(self):
        tracker = sam.RequestSAMTracker(sam.SAMConfig(enabled=True))
        tracker.on_add_request("copy", list(range(1, 201)) + [301])
        tracker.on_add_request("independent", list(range(400, 600)))
        for start in range(1, 50, 7):
            committed = list(range(start, start + 7))
            for name in ("copy", "independent"):
                tracker.on_committed_tokens(name, committed, k_base=5)
            ext = tracker.propose_extension("copy", k_base=5, pending_tokens=6)
            pos = start + 7 + 6 + 5
            self.assertEqual(ext, list(range(pos, pos + min(10, start + 6))))
            self.assertEqual(tracker.propose_extension("independent", k_base=5, pending_tokens=6), [])
        tracker.on_add_request("copy", list(range(900, 930)))
        self.assertEqual(tracker.propose_extension("copy", 5), [])
        self.assertEqual(tracker.propose_extension("copy", 5, dspark_drafts=[901, 902, 903, 904]), [])
        self.assertEqual(tracker.propose_extension("copy", 5, dspark_drafts=[901, 902, 903, 904, -1]), [])

    def test_opt_in_only(self):
        self.assertEqual(sam.install({}), "off")
        self.assertEqual(sam.install({sam.ENV_FLAG: "1", sam.ENV_MAX_EXTRA: "0"}), "off")
        for value in ("nan", "inf"):
            with self.assertRaises(ValueError):
                sam.config_from_env({sam.ENV_SPEC_FACTOR: value})


def _request(name="r", temperature=0.0, **fields):
    values = dict(
        request_id=name, sampling_params=Obj(temperature=temperature),
        prompt_token_ids=list(range(100, 180)) + [900] + list(range(100, 110)),
        max_tokens=500, num_output_placeholders=0, output_token_ids=[],
        is_prefill_chunk=False, use_structured_output=False,
        spec_token_ids=[], is_finished=lambda: False, status="running",
    )
    values.update(fields)
    return Obj(**values)


def _step(drafts, width=5):
    return Obj(
        scheduled_spec_decode_tokens=drafts, pending_structured_output_tokens=False,
        num_scheduled_tokens={rid: 1 + len(row) for rid, row in drafts.items()},
        num_spec_tokens_to_schedule=width,
    )


def _scheduler_types():
    # The pinned fixture supplies the real placeholder arithmetic. The
    # lightweight parent covers only the entry points that the hooks call.
    class Scheduler:
        num_spec_tokens = 5
        num_sampled_tokens_per_step = 1
        use_v2_model_runner = False
        parallel_config = Obj(pipeline_parallel_size=1)

        def __init__(self, **options):
            spec = dict(method="dspark", draft_sample_method="greedy", rejection_sample_method="standard")
            spec.update(options)
            self.vllm_config = Obj(speculative_config=Obj(**spec))
            self.requests = {}

        def _update_after_schedule(self, scheduler_output):
            pass

        def add_request(self, request):
            self.requests[request.request_id] = request

        def finish_requests(self, ids):
            if ids is None:
                ids = list(self.requests)
            elif isinstance(ids, str):
                ids = [ids]
            return [self.requests.pop(rid) for rid in ids if rid in self.requests]

        def _preempt_request(self, request):
            request.num_output_placeholders = 0

        def update_from_output(self, scheduler_output, model_runner_output):
            for rid, tokens in model_runner_output.items():
                self._update_request_with_output(self.requests[rid], tokens)

        def _update_request_with_output(self, request, tokens):
            request.output_token_ids.extend(tokens)
            return tokens, request.is_finished()

        def update_draft_token_ids(self, data):
            for rid, row in zip(data.req_ids, data.draft_token_ids):
                self.requests[rid].spec_token_ids = row

        def update_draft_token_ids_in_output(self, data, scheduler_output):
            for rid, row in zip(data.req_ids, data.draft_token_ids):
                drafts = scheduler_output.scheduled_spec_decode_tokens
                width = len(drafts[rid])
                drafts[rid] = row[:width] + [-1] * max(0, width - len(row))

    fixture = (ROOT / "tests" / "fixtures" / "sched_e15.pin.py").read_text()
    ns = {"Scheduler": Scheduler, "RequestStatus": Obj(RUNNING="running")}
    exec(fixture[fixture.index("class AsyncScheduler(Scheduler):"):], ns)
    return Scheduler, ns["AsyncScheduler"]


@contextmanager
def _stub_modules(modules):
    # Only restore the named entries. Removing other modules imported by
    # the installer is unsafe when those modules contain native extensions.
    with ExitStack() as restore:
        for name, module in modules.items():
            if name in sys.modules:
                restore.callback(sys.modules.__setitem__, name, sys.modules[name])
            else:
                restore.callback(sys.modules.pop, name, None)
            sys.modules[name] = module
        yield


def _metric_types():
    # Both installers patch these classes in place. Give each scheduler
    # fresh classes and exercise the real hooks without loading vLLM.
    class DraftStats:
        def __init__(self):
            self.num_drafts = self.num_draft_tokens = self.num_accepted_tokens = 0
            self.num_accepted_tokens_per_pos = [0] * 5
            self.num_draft_tokens_per_pos = [0] * 5

        def observe_draft(self, num_draft_tokens, num_accepted_tokens):
            raise AssertionError("wide draft metrics hook was not installed")

    class RequestStats:
        def __init__(self):
            self.histogram = [0] * 6

        def observe(self, num_draft_tokens, num_accepted, detailed=False):
            self.histogram[num_accepted] += 1
            return num_draft_tokens, num_accepted, detailed

    return DraftStats, RequestStats


class SchedulerIntegration(unittest.TestCase):
    def scheduler(self, block2=False, sync=False, **options):
        scheduler, async_scheduler = _scheduler_types()
        self.draft_stats, self.request_stats = _metric_types()
        modules = {
            "vllm.v1.spec_decode.metrics": Obj(SpecDecodingStats=self.draft_stats),
            "vllm.v1.metrics.stats": Obj(RequestSpecDecodeMetrics=self.request_stats),
            "vllm.v1.core.sched.async_scheduler": Obj(AsyncScheduler=async_scheduler),
            "vllm.v1.core.sched.scheduler": Obj(Scheduler=scheduler),
        }
        with _stub_modules(modules), redirect_stdout(io.StringIO()):
            sam._install_scheduler_hooks(sam.SAMConfig(enabled=True, max_extra=6, hysteresis_miss=1))
            if block2:
                b2._install_scheduler_hooks(b2.Block2Config(enabled=True))
            return (scheduler if sync else async_scheduler)(**options)

    def test_wide_metrics_use_fresh_classes_for_each_scheduler(self):
        previous = None
        for block2 in (False, True):
            with self.subTest(block2=block2):
                self.scheduler(block2=block2)
                self.assertIsNot(previous, self.draft_stats)
                previous = self.draft_stats
                stats = self.draft_stats()
                stats.observe_draft(9, 8)
                self.assertEqual((stats.num_drafts, stats.num_draft_tokens,
                                  stats.num_accepted_tokens), (1, 9, 8))
                self.assertEqual(stats.num_draft_tokens_per_pos, [1] * 5)
                self.assertEqual(stats.num_accepted_tokens_per_pos, [1] * 5)
                request = self.request_stats()
                self.assertEqual(request.observe(9, 8, detailed=True), (9, 8, True))
                self.assertEqual(request.histogram, [0] * 8 + [1])

    def test_pending_bonus_and_inflight_drafts_align_forecast(self):
        for outstanding, verifying in [(0, 0), (0, 5), (6, 5), (6, 9)]:
            scheduler = self.scheduler()
            request = _request(num_output_placeholders=outstanding)
            scheduler.add_request(request)
            step = _step({"r": [-1] * verifying})
            scheduler._update_after_schedule(step)
            pending = outstanding + verifying + 1
            self.assertEqual(request.num_output_placeholders, pending)
            pos = 110 + pending + 5
            self.assertEqual(request.spec_token_ids, [-1] * 5 + list(range(pos, pos + 6)))
            self.assertEqual(scheduler._spec_token_placeholders, [-1] * 5)
            self.assertEqual(scheduler._dsv41_sam._sams["r"].tokens, request.prompt_token_ids)

    def test_target_sampling_grammar_and_non_text_are_untouched(self):
        scheduler = self.scheduler()
        requests = [
            _request("copy"), _request("sample", temperature=0.7),
            _request("grammar", use_structured_output=True), _request("vision", mm_features=[object()]),
            _request("embeds", prompt_embeds=object()), _request("stream", resumable=True),
            _request("unknown", sampling_params=None),
        ]
        for req in requests:
            scheduler.add_request(req)
        scheduler._update_after_schedule(_step({req.request_id: [-1] * 5 for req in requests}))
        self.assertEqual(set(scheduler._dsv41_sam._sams), {"copy"})
        self.assertEqual(requests[0].spec_token_ids[5:], list(range(121, 127)))
        for req in requests[1:]:
            self.assertEqual(req.spec_token_ids, [-1] * 5)

    def test_incompatible_draft_policies_do_not_arm(self):
        for opts in (dict(draft_sample_method="probabilistic"), dict(rejection_sample_method="synthetic"),
                     dict(enable_adaptive_verification=True), dict(method="other")):
            scheduler = self.scheduler(**opts)
            self.assertFalse(hasattr(scheduler, "_dsv41_sam"))
            scheduler.add_request(_request())
            scheduler._update_after_schedule(_step({"r": [-1] * 5}))
            self.assertEqual(scheduler.requests["r"].spec_token_ids, [-1] * 5)

    def test_short_tier_and_remaining_output_budget(self):
        scheduler = self.scheduler()
        req = _request(max_tokens=13)
        scheduler.add_request(req)
        scheduler._update_after_schedule(_step({"r": [-1] * 5}))
        self.assertEqual(req.spec_token_ids, [-1] * 5 + [121])
        scheduler._update_after_schedule(_step({"r": [-1] * 5}, width=3))
        self.assertEqual(req.spec_token_ids, [-1] * 3)

    def test_commit_feedback_belongs_to_verified_step(self):
        scheduler = self.scheduler(sync=True)
        req = _request()
        scheduler.add_request(req)
        tracker = scheduler._dsv41_sam
        self.assertTrue(tracker.propose_extension("r", 5))
        scheduler.update_from_output(_step({"r": [-1] * 9}), {"r": [110]})
        self.assertEqual(tracker._cooldown["r"], 0)
        self.assertFalse(tracker.propose_extension("r", 5, remaining_tokens_budget=5))
        scheduler.update_from_output(_step({"r": [-1] * 5 + [0, 119]}), {"r": [111]})
        self.assertEqual(tracker._cooldown["r"], 2)
        self.assertEqual(tracker._sams["r"].tokens, req.prompt_token_ids + [110, 111])

    def test_sync_known_and_unknown_drafts_and_deferred_grammar(self):
        scheduler = self.scheduler(sync=True)
        req = _request()
        sampled = _request("sample", temperature=0.5)
        scheduler.add_request(req)
        scheduler.add_request(sampled)
        for base in ([-1] * 5, list(range(110, 115))):
            data = Obj(req_ids=["r", "sample"], draft_token_ids=[base + [0] * 6, base + [0] * 6])
            scheduler.update_draft_token_ids(data)
            self.assertEqual(req.spec_token_ids, base + list(range(115, 121)))
            self.assertEqual(sampled.spec_token_ids, base)
        step = _step({"r": [-1] * 5 + [0, 116], "sample": [-1] * 5})
        scheduler.update_draft_token_ids_in_output(data, step)
        self.assertEqual(step.scheduled_spec_decode_tokens["r"], list(range(110, 115)) + [0, 116])
        self.assertEqual(step.scheduled_spec_decode_tokens["sample"], list(range(110, 115)))

    def test_block2_coexists_with_copy_and_abort_resets_ids(self):
        scheduler = self.scheduler(block2=True)
        copy = _request("copy")
        other = _request("other", prompt_token_ids=list(range(30)))
        gate = scheduler._dsv41_b2
        for req in (copy, other):
            scheduler.add_request(req)
            for _ in range(2):
                gate.on_committed_step(req.request_id, 6, 5)
        step = _step({"copy": [-1] * 5, "other": [-1] * 5})
        scheduler._update_after_schedule(step)
        self.assertEqual(copy.spec_token_ids[5:], list(range(121, 127)))
        self.assertEqual(other.spec_token_ids, [-1] * 9)
        self.assertEqual(step.num_spec_tokens_to_schedule, 9)
        self.assertEqual(scheduler.finish_requests(iter(["copy"])), [copy])
        self.assertNotIn("copy", scheduler._dsv41_sam._sams)
        self.assertNotIn("copy", gate._reqs)
        fresh = _request("copy", prompt_token_ids=list(range(50)))
        scheduler.add_request(fresh)
        scheduler._update_after_schedule(_step({"copy": [-1] * 5}))
        self.assertEqual(fresh.spec_token_ids, [-1] * 5)
        scheduler._preempt_request(fresh)
        self.assertNotIn("copy", scheduler._dsv41_sam._sams)
        scheduler.finish_requests(None)
        self.assertFalse(scheduler._dsv41_sam._sams)
        self.assertFalse(gate._reqs)
        self.assertFalse(scheduler.requests)

    def test_stopped_or_stale_request_cannot_change_reused_id(self):
        scheduler = self.scheduler(sync=True)
        old = _request(is_finished=lambda: True)
        scheduler.add_request(old)
        scheduler._update_request_with_output(old, [110])
        self.assertNotIn("r", scheduler._dsv41_sam._sams)
        scheduler.finish_requests("r")
        fresh = _request(prompt_token_ids=list(range(70)))
        scheduler.add_request(fresh)
        scheduler._update_request_with_output(old, [111])
        old.is_finished = lambda: False
        scheduler._update_request_with_output(old, [112])
        self.assertEqual(scheduler._dsv41_sam._sams["r"].tokens, fresh.prompt_token_ids)


class WorkerRows(unittest.TestCase):
    def test_row_reuse_and_block2_placeholders(self):
        class Buffer:
            device = "cpu"
            dtype = int
            rows = [list(range(9)), list(range(10, 19))]

            def __getitem__(self, key):
                idx, cols = key
                row = self.rows[idx]

                def copy_(values, non_blocking=False):
                    row[cols] = values

                return Obj(copy_=copy_, zero_=lambda: copy_([0] * len(row[cols])))

        buf = Buffer()
        states = Obj(req_id_to_index={"copy": 0, "b2": 1}, draft_tokens=buf)
        runner = Obj(req_states=states, _dsv41_sam_k_base=5, _dsv41_sam_k_wide=9)
        with _stub_modules({"torch": Obj(tensor=lambda tokens, **kwargs: list(tokens))}):
            sam._apply_sam_tails(runner, _step({"copy": [-1] * 5 + [0, 42], "b2": [-1] * 9}))
            self.assertEqual(buf.rows[0], [0, 1, 2, 3, 4, 0, 42, 0, 0])
            self.assertEqual(buf.rows[1], list(range(10, 19)))
            states.req_id_to_index = {"new": 0, "b2": 1}
            sam._apply_sam_tails(runner, _step({"new": [-1] * 5, "copy": [-1] * 5 + [73]}))
            self.assertEqual(buf.rows[0][5:], [0] * 4)
            sam._apply_sam_tails(runner, _step({"new": [-1] * 5 + [17, 18, 19]}))
            self.assertEqual(buf.rows[0][5:], [17, 18, 19, 0])
            sam._apply_sam_tails(runner, _step({"new": [-1] * 5 + [17, -1, 19]}))
            self.assertEqual(buf.rows[0][5:], [0] * 4)
            self.assertEqual(buf.rows[1], list(range(10, 19)))


if __name__ == "__main__":
    unittest.main()
