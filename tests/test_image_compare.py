import importlib.util
from pathlib import Path
import sys
import unittest

import torch


MODULE_PATH = Path(__file__).resolve().parents[1] / "nodes" / "image_compare.py"

_ROOT = MODULE_PATH.parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import tests as _tests  # noqa: E402  （测试引导，见 tests/__init__.py）

_tests.install()

SPEC = importlib.util.spec_from_file_location("ln_image_compare_tests", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("无法加载图像对比节点测试目标")
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

prepare = MODULE.prepare_comparison_preview


def _image(width, height, value=0.5, channels=3, batch=1):
    return torch.full((batch, height, width, channels), value, dtype=torch.float32)


class PreparePreviewTests(unittest.TestCase):
    def test_same_size_images_pass_through(self):
        a = _image(64, 48, 0.25)
        b = _image(64, 48, 0.75)
        out = prepare(a, b)
        self.assertEqual(tuple(out.shape), (2, 48, 64, 3))
        self.assertAlmostEqual(float(out[0, 0, 0, 0]), 0.25)
        self.assertAlmostEqual(float(out[1, 0, 0, 0]), 0.75)

    def test_wider_b_is_letterboxed_not_cropped(self):
        a = _image(100, 100, 0.0)
        b = _image(200, 50, 1.0)
        out = prepare(a, b)
        preview_b = out[1]
        # B 等比缩到 100x25 后上下补边：内容不被裁剪，补边为 PAD_VALUE
        self.assertAlmostEqual(float(preview_b[0, 50, 0]), MODULE.PAD_VALUE)
        self.assertAlmostEqual(float(preview_b[50, 50, 0]), 1.0)
        self.assertAlmostEqual(float(preview_b[99, 50, 0]), MODULE.PAD_VALUE)
        # 内容行数约为 25（允许取整误差）
        content_rows = int((preview_b[:, 50, 0] > 0.9).sum())
        self.assertGreaterEqual(content_rows, 24)
        self.assertLessEqual(content_rows, 26)

    def test_taller_b_is_letterboxed(self):
        a = _image(100, 100, 0.0)
        b = _image(50, 200, 1.0)
        out = prepare(a, b)
        preview_b = out[1]
        self.assertAlmostEqual(float(preview_b[50, 0, 0]), MODULE.PAD_VALUE)
        self.assertAlmostEqual(float(preview_b[50, 50, 0]), 1.0)

    def test_extreme_aspect_does_not_raise(self):
        a = _image(64, 64, 0.5)
        b = _image(4000, 2, 1.0)
        out = prepare(a, b)
        self.assertEqual(tuple(out.shape), (2, 64, 64, 3))

    def test_rgba_transparent_area_shows_checkerboard_not_rgb(self):
        a = _image(32, 32, 0.0)
        b = torch.zeros((1, 32, 32, 4), dtype=torch.float32)
        b[..., 0] = 1.0  # 透明区的原始 RGB 为红色，不应显形
        b[..., 3] = 0.0
        out = prepare(a, b)
        pixel = out[1, 0, 0]
        self.assertAlmostEqual(float(pixel[0]), float(pixel[1]), places=5)
        self.assertAlmostEqual(float(pixel[1]), float(pixel[2]), places=5)
        self.assertGreater(float(pixel[0]), 0.3)
        self.assertLess(float(pixel[0]), 0.7)

    def test_grayscale_and_la_channels(self):
        a = _image(16, 16, 0.5, channels=1)
        b = _image(16, 16, 0.5, channels=2)
        out = prepare(a, b)
        self.assertEqual(tuple(out.shape), (2, 16, 16, 3))

    def test_batch_uses_first_image_only(self):
        a = _image(16, 16, 0.0, batch=3)
        a[1] = 1.0
        b = _image(16, 16, 0.0, batch=2)
        out = prepare(a, b)
        self.assertAlmostEqual(float(out[0, 0, 0, 0]), 0.0)

    def test_large_a_is_capped_to_max_edge(self):
        a = _image(4096, 2048, 0.5)
        b = _image(100, 100, 0.5)
        out = prepare(a, b)
        self.assertEqual(tuple(out.shape), (2, 1024, 2048, 3))

    def test_invalid_inputs_raise_clear_errors(self):
        with self.assertRaises(ValueError):
            prepare(torch.zeros((16, 16, 3)), _image(16, 16))
        with self.assertRaises(ValueError):
            prepare(_image(16, 16, channels=5), _image(16, 16))


class ExecuteTests(unittest.TestCase):
    def test_execute_returns_a_and_b_image_lists(self):
        result = MODULE.LNImageCompare.execute(_image(32, 24, 0.2), _image(32, 24, 0.8))
        self.assertIn("a_images", result.ui)
        self.assertIn("b_images", result.ui)
        self.assertEqual(len(result.ui["a_images"]), 1)
        self.assertEqual(len(result.ui["b_images"]), 1)
        self.assertIn("filename", result.ui["a_images"][0])
        self.assertEqual(result.ui["a_images"][0]["type"], "temp")


if __name__ == "__main__":
    unittest.main()
