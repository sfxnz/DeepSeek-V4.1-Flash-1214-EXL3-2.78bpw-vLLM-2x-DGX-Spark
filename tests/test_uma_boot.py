"""Allocation and identity checks for the 1214 shared-vocabulary loader."""
import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docker/patch"))
import dspark_alias as alias
import uma_pool_pacing as pace


class TestAllocation(unittest.TestCase):
    def test_budget(self):
        g = pace.GIB
        self.assertEqual(pace.delay(8*g, 2*g, 0.125), 0.375)
        self.assertEqual(pace.delay(40*g, 2*g, 0.125), 0)
        self.assertEqual(pace.delay(8*g, -1, 0), 0)
        self.assertEqual(pace.delay(4*g + 4096, g, 0.125), 0.375)
        self.assertEqual(pace.delay(4*g + 4096, g, 0.5), 0)
        for used in (g, 0, -1):
            with self.assertRaisesRegex(MemoryError, pace.LOG_DISARMED):
                pace.delay(4*g, used, 0)

    def test_unsafe_host_skips_allocation_or_aborts_on_wake(self):
        g = pace.GIB
        allocate = Mock()
        with patch.object(pace, "available_bytes", return_value=4*g), \
                self.assertRaisesRegex(MemoryError, pace.LOG_DISARMED):
            pace._paced(allocate)()
        allocate.assert_not_called()
        with patch.object(pace, "available_bytes", side_effect=[8*g, 5*g, 4*g]), \
                patch.object(pace.time, "monotonic", side_effect=[0, 0.125, 0.625]), \
                patch.object(pace.time, "sleep") as sleep, \
                self.assertRaisesRegex(MemoryError, pace.LOG_DISARMED):
            pace._paced(allocate)()
        allocate.assert_called_once()
        sleep.assert_called_once_with(pace.PROJECTION_S)

    def test_projection_rechecks_reclaim_and_actual_elapsed_time(self):
        g = pace.GIB
        for after, elapsed, expected in (
            ([10*g], [0.625], [call(0.5)]),
            ([5*g], [1.75], [call(0.5)]),
            ([5*g, 5*g, 5*g], [0.625, 1.125, 1.5], [call(0.5), call(0.5), call(0.375)]),
        ):
            with self.subTest(after=after, elapsed=elapsed), \
                    patch.object(pace, "available_bytes", side_effect=[8*g, 5*g, *after]), \
                    patch.object(pace.time, "monotonic", side_effect=[0, 0.125, *elapsed]), \
                    patch.object(pace.time, "sleep") as sleep:
                self.assertEqual(pace._paced(dict)(a=5), {"a": 5})
                self.assertEqual(sleep.call_args_list, expected)

    def test_pacing_includes_allocations_hidden_by_reclaim(self):
        g = pace.GIB
        counter = iter((88*g, 90*g))
        with patch.object(pace, "available_bytes", side_effect=[7*g, 8*g, 8*g]), \
                patch.object(pace.time, "monotonic", side_effect=[0, 0.125, 0.5]), \
                patch.object(pace.time, "sleep") as sleep:
            self.assertEqual(pace._paced(dict, counter.__next__)(a=5), {"a": 5})
            sleep.assert_called_once_with(0.375)

    def test_paced_factory(self):
        with patch.object(pace, 'available_bytes', side_effect=[10*pace.GIB, 8*pace.GIB, 8*pace.GIB]), \
                patch.object(pace.time, 'monotonic', side_effect=[0, 0.125, 0.5]), \
                patch.object(pace.time, 'sleep') as sleep:
            self.assertEqual(pace._paced(dict)(a=5), {'a': 5})
            sleep.assert_called_once_with(0.375)

    def test_target_install_counts_cuda_when_linux_headroom_is_flat(self):
        g = pace.GIB
        method = NS(create_weights=dict)
        modules = {
            "torch": NS(cuda=NS(memory_allocated=iter([0, 2*g, 2*g, 2*g]).__next__)),
            "vllm_exl3.exl3": NS(Exl3MoEMethod=method),
        }
        log = io.StringIO()
        with patch.dict(sys.modules, modules), patch.dict(pace.os.environ, DSV41_UMA_POOL_PACING="1"), \
                patch.object(pace, "available_bytes", return_value=8*g), \
                patch.object(pace.time, "monotonic", side_effect=[0, 0.125, 0.5, 1, 1.5]), \
                patch.object(pace.time, "sleep") as sleep, redirect_stdout(log):
            pace.install()
            hook = method.create_weights
            pace.install()
            self.assertIs(method.create_weights, hook)
            self.assertNotIn(pace.LOG_ENGAGED, log.getvalue())
            self.assertEqual(method.create_weights(a=5), {"a": 5})
            self.assertEqual(method.create_weights(), {})
            sleep.assert_called_once_with(0.375)
            self.assertEqual(log.getvalue().count(pace.LOG_ENGAGED), 1)


class TestAlias(unittest.TestCase):
    def setUp(self):
        self.target = NS(model=NS(embed_tokens=object()), lm_head=object())
        self.cls = NS(has_own_embed_tokens=False, has_own_lm_head=False)
        config = NS(get_vocab_size=lambda: 129280, hf_config=NS())
        self.cfg = NS(model_config=config, speculative_config=NS(draft_model_config=config))
        self.factory = alias._defer(object)

    def load(self, func):
        return alias._wrap(func, self.cls, lambda t, lang: lang.lm_head)(self.target, self.cfg)

    def test_alias(self):
        def loader(target, cfg):
            self.assertIsNone(self.factory())
            return target
        self.assertIs(self.load(loader), self.target)
        self.assertIsNotNone(self.factory())

    def test_wrong_alias_and_loader_exception_restore(self):
        with self.assertRaises(RuntimeError):
            self.load(lambda t, c: NS(model=t.model, lm_head=None))
        self.assertIsNotNone(self.factory())
        with self.assertRaises(ZeroDivisionError):
            self.load(lambda t, c: 1/0)
        self.assertIsNotNone(self.factory())

    def test_unshared_vocab(self):
        self.cls.has_own_embed_tokens = True
        self.assertIsNotNone(self.load(lambda t, c: self.factory()))
        self.cls.has_own_embed_tokens = False
        self.cfg.model_config.hf_config.draft_vocab_size = 1024
        self.assertIsNotNone(self.load(lambda t, c: self.factory()))


if __name__ == '__main__':
    unittest.main()
