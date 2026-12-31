"""CPU-only tests for the API worker image memory checks."""
import contextlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from types import SimpleNamespace as Obj
from unittest import TestCase, main, mock

PATCH = Path(__file__).resolve().parents[1] / "docker" / "patch"
sys.path.insert(0, str(PATCH))
import vision_admission as guard  # noqa: E402


class VisionAdmissionTests(TestCase):
    def setUp(self):
        self.assertEqual(guard._pending, 0)
        self.room = mock.patch.object(guard, "_room", return_value=10**9).start()
        self.addCleanup(mock.patch.stopall)
        self.checked = []

        def resize(*args):
            self.checked.append(args)
            return 31, 31, 1302, 1302

        transform = Obj(patch_size=14, downsample_ratio=3, min_pixels=295936,
                        max_wh_ratio=None, max_n_token=1024)
        self.transform = transform
        self.calls = []

        calls = self.calls

        class Processor:
            image_processor = transform

            def __call__(self, text=None, images=None, return_tensors=None, **kwargs):
                calls.append((text, images, return_tensors, kwargs, guard._pending))
                return 73

        class Pipeline:
            def _apply_hf_processor_main(self, mm_items, hf_processor_mm_kwargs):
                try:
                    return mm_items()
                except Exception as exc:
                    raise ValueError("data and kwargs") from exc

        self.pipeline = Pipeline()
        self.module = Obj(DeepseekV4VLProcessor=Processor, DeepseekV4VLMultiModalProcessor=Pipeline,
                          safe_resize=resize,
                          num_image_tokens=lambda y, x: 2 + y * (x + 1))
        guard.install_processor(self.module)
        self.proc = Processor()
        self.image = Obj(size=(2048, 2048), mode="RGB")

    def tearDown(self):
        self.assertEqual(guard._pending, 0)

    def test_nested_charges_and_refusal_restore_budget(self):
        self.room.return_value = 100
        with guard.claim(35):
            with guard.claim(64):
                with self.assertRaisesRegex(ValueError, "Insufficient"):
                    with guard.claim(1):
                        self.fail()
            self.assertEqual(guard._pending, 35)
        self.assertEqual(guard._pending, 0)

    def test_failure_while_in_flight(self):
        with self.assertRaises(OSError):
            with guard.claim(999):
                raise OSError("read")
        self.assertEqual(guard._pending, 0)

    def test_concurrent(self):
        self.room.return_value = 500

        def consume():
            with guard.claim(250):
                return True

        with ThreadPoolExecutor(max_workers=1) as pool:
            with guard.claim(300):
                with self.assertRaises(ValueError):
                    pool.submit(consume).result()
            self.assertTrue(pool.submit(consume).result())

    def test_unavailable_refuses(self):
        for error in (OSError, ValueError, RuntimeError):
            self.room.side_effect = error
            with self.assertRaisesRegex(ValueError, "accounting unavailable"):
                self.proc(images=[self.image])
        self.assertFalse(self.calls)

    def test_pressure_is_actionable_only_for_our_typed_cause(self):
        run = self.pipeline._apply_hf_processor_main
        self.assertEqual(run(lambda: 9, {}), 9)
        self.room.return_value = 1
        with self.assertRaisesRegex(guard.ImageAdmissionError, "Insufficient") as caught:
            run(lambda: self.proc(images=[self.image]), {})
        self.assertIsNone(caught.exception.__context__)
        self.assertNotIn("kwargs", str(caught.exception))
        other = ValueError("Insufficient available memory")
        with self.assertRaisesRegex(ValueError, "data and kwargs") as original:
            run(mock.Mock(side_effect=other), {})
        self.assertIs(original.exception.__cause__, other)

    def test_one_buffer_size(self):
        images = [self.image] * 128
        plan, compact, stock = guard._plan(self.module, self.transform, images)
        self.assertEqual(len(plan), 128)
        self.assertEqual(compact, 128 * (6 * 1302**2 + 8 * 994 + 32) + 40 * 1302**2)
        self.assertEqual(stock, 2 * 128 * (6 * 1302**2 + 8 * 994) + 32 * 128)
        self.assertEqual(plan[0], (93 * 93, 994, (93, 93, 31, 31)))
        self.assertEqual(guard.patch_bytes(self.module, self.transform, images), compact)
        self.assertLess(compact, stock)
        self.assertFalse(self.proc.__call__._dsv41_packed_images)

    def test_full_batch_headroom(self):
        # Actual 1214 square grid. Model just the shape, allocate no pixels.
        count = 128
        each = 1302**2 * 6 + 994 * 8
        need = 2 * count * each + 32 * count
        imgs = [self.image] * count
        self.room.return_value = need
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            self.proc(images=imgs)
        self.assertFalse(self.calls)
        self.room.return_value += 1
        self.assertEqual(self.proc("sample", imgs, "pt", other=None), 73)
        self.assertEqual(self.calls, [("sample", imgs, "pt", {"other": None}, need)])
        self.assertIs(self.calls[0][1], imgs)
        self.assertEqual(self.checked[0], (2048, 2048, 2058, 2058, 14, 3, 1024))

    def test_tiny_image_scaling(self):
        self.proc(images=[Obj(size=(40, 40), mode="RGBA")])
        self.assertEqual(self.checked[0], (544, 544, 546, 546, 14, 3, 1024))

    def test_single_transform_peak(self):
        self.proc(images=[self.image])
        self.assertEqual(self.calls[0][-1], 40 * 1302**2)

    def test_empty(self):
        self.room.side_effect = AssertionError
        self.assertEqual(self.proc(text="a"), 73)
        self.assertEqual(self.proc(images=[]), 73)

    def test_bytes(self):
        self.assertEqual(guard.pixel_bytes(70, 35, "RGB"), 70*35*12)
        self.assertEqual(guard.pixel_bytes(70, 35, "I;16B"), 70*35*16)
        for mode in ("LA", "PA"):
            self.assertEqual(guard.pixel_bytes(70, 35, mode), 70*35*16)
        for mode, size in (("RGBA", 12), ("P", 13), ("L", 13), ("RGB", 16), ("I;16", 18)):
            self.assertEqual(guard.pixel_bytes(70, 35, mode, keyed=True), 70*35*size)
        with self.assertRaises(ValueError):
            guard.pixel_bytes(0, 5, "L")

    def test_guarded_header(self):
        old = []

        class Decoder:
            def load_bytes(self, data):
                old.append((data, guard._pending))
                return "unchanged"

        module = Obj(ImageMediaIO=Decoder)
        guard.install_media(module)
        self.assertIn("already", guard.install_media(module))
        data = b"example"
        header = Obj(size=(1024, 1024), mode="RGBA")
        pil = Obj(Image=Obj(open=lambda f: contextlib.nullcontext(header)))
        with mock.patch.dict(sys.modules, {"PIL": pil}):
            need = 12*1024**2 + len(data)
            self.room.return_value = need
            with self.assertRaises(ValueError):
                Decoder().load_bytes(data)
            self.assertFalse(old)
            self.room.return_value += 1
            self.assertEqual(Decoder().load_bytes(data), "unchanged")
            self.assertEqual(old, [(data, need)])
            header.mode = "RGB"
            header.info = {"transparency": (0, 0, 0)}
            # The original RGBA charge fits, the additional RGB source does not.
            with self.assertRaisesRegex(ValueError, "Insufficient"):
                Decoder().load_bytes(data)
            self.assertEqual(len(old), 1)
            pil.Image.open = mock.Mock(side_effect=OSError("invalid"))
            with self.assertRaisesRegex(ValueError, "Failed to load image"):
                Decoder().load_bytes(data)
            self.assertEqual(len(old), 1)

    def test_install_checks(self):
        self.assertIn("already", guard.install_processor(self.module))
        with self.assertRaises(RuntimeError):
            guard.install_processor(Obj(DeepseekV4VLProcessor=Obj(__call__=lambda: 0)))
        with self.assertRaises(RuntimeError):
            guard.install_media(Obj(ImageMediaIO=Obj(load_bytes=lambda data: data)))

    def test_bad_shape_does_not_reach_producer(self):
        for w, h in ((0, 1), (1, 0), (-1, 1)):
            with self.assertRaises(ValueError):
                self.proc(images=[Obj(size=(w, h), mode="RGB")])
        self.assertFalse(self.calls)


if __name__ == "__main__":
    main()
