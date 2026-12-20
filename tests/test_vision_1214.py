"""CPU contract checks for the 1214 layout. No containers, weights or network."""
import importlib.util
import subprocess
import unittest
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


layout = load("vision_1214", "docker/patch/vision_1214.py")
check = load("api_gateway_image_check", "tests/api_gateway_image_check.py")


def fake_processor():
    """Give the module four live alignment consumers as in the pinned processor."""
    module = ModuleType("mm_preprocess")
    exec("""
COMPRESS_PAD_TO = 2
IMAGE_SENTINEL_BASE_ID = 129264
IMAGE_PAD_ID = 129265

def safe_resize():
    return 1024 - (COMPRESS_PAD_TO - 1)

class DeepseekV4VLProcessingInfo:
    def get_mm_max_tokens_per_item(self):
        return 1024 + COMPRESS_PAD_TO - 1

    def get_image_size_with_most_features(self):
        return 1024 - (COMPRESS_PAD_TO - 1)

class DeepseekV4VLMultiModalProcessor:
    def _apply_token_matches_with_placeholders(self, offset, cached):
        n = COMPRESS_PAD_TO - 1 - offset % COMPRESS_PAD_TO
        return [IMAGE_PAD_ID] * n + cached
""", vars(module))
    return module


def causal(window, extra):
    return 0


class LayoutTests(unittest.TestCase):
    def test_all_consumers_share_the_full_budget(self):
        mm = fake_processor()
        info = mm.DeepseekV4VLProcessingInfo()
        splice = mm.DeepseekV4VLMultiModalProcessor()._apply_token_matches_with_placeholders
        row = [129264] * 1024
        self.assertEqual(mm.safe_resize(), 1023)
        self.assertEqual(splice(0, row), [129265] + row)
        layout._install(mm, causal)
        self.assertEqual(layout._install(mm, causal), "already installed")
        self.assertEqual(mm.safe_resize(), 1024)
        self.assertEqual(info.get_image_size_with_most_features(), 1024)
        self.assertEqual(info.get_mm_max_tokens_per_item(), 1024)
        for pos in (0, 1, 27, 212, 1024):
            self.assertEqual(splice(pos, row), [129264] * 1024)

    def test_drift_and_noncausal_attention_fail_before_mutation(self):
        for field, replacement in (("IMAGE_PAD_ID", 42), ("IMAGE_SENTINEL_BASE_ID", 0),
                                   ("COMPRESS_PAD_TO", 4), ("safe_resize", lambda: 1023),
                                   ("safe_resize", fake_processor().safe_resize)):
            with self.subTest(field=field):
                mm = fake_processor()
                setattr(mm, field, replacement)
                before = mm.COMPRESS_PAD_TO
                with self.assertRaises(RuntimeError):
                    layout._install(mm, causal)
                self.assertEqual(mm.COMPRESS_PAD_TO, before)
        mm = fake_processor()
        with self.assertRaises(RuntimeError):
            layout._install(mm, lambda window, extra: extra)
        self.assertEqual(mm.COMPRESS_PAD_TO, 2)

    def test_exact_span_check_rejects_wrong_offsets_extents_or_pads(self):
        image = 129264
        prompt = [image, image, 42]
        ids = [image] * 1208 + [42]
        spans = [[0, 1024], [1024, 184]]
        args = (prompt, (1024, 184))
        self.assertTrue(check.exact_image_spans(*args, ids, spans))
        self.assertFalse(check.exact_image_spans(*args, ids, [[0, 184], [184, 1024]]))
        self.assertFalse(check.exact_image_spans(*args, ids, [[1, 1024], [1024, 184]]))
        self.assertFalse(check.exact_image_spans(*args, [129265] + ids[1:], spans))
        self.assertFalse(check.exact_image_spans(*args, ids[:-1], spans))

    def test_auto_follows_checkpoint_never_served_alias(self):
        source = (ROOT / "run.sh").read_text()
        start = source.index('case "${DSV41_VISION_NO_PAD:-auto}" in')
        script = source[start:source.index("\nesac", start)] + '\nesac\nprintf "%s" "$DSV41_VISION_NO_PAD"\n'
        pack = "sfxnz/DeepSeek-V4.1-Flash-1214-EXL3"
        original = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
        other = "example/DeepSeek-V4.1-Flash-0909"
        for model, alias, env, expect in ((pack, other, "", "1"), (original, other, "auto", "1"),
                                          (other, original, "auto", "0"), (other, other, "1", "1"),
                                          (pack, original, "0", "0"), (pack, original, "bad", None)):
            with self.subTest(model=model, alias=alias, env=env):
                p = subprocess.run(["bash", "-c", script], text=True, capture_output=True,
                                   env={"MODEL": model, "SERVED_NAME": alias, "DSV41_VISION_NO_PAD": env})
                if expect is None:
                    self.assertEqual(p.returncode, 2)
                else:
                    self.assertEqual(p.returncode, 0, p.stderr)
                    self.assertEqual(p.stdout, expect)


if __name__ == "__main__":
    unittest.main()
