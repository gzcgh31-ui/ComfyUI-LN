"""2026-12-12 外部审查报告修复的回归测试（A/B 级条目）。"""

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import tests as _tests  # noqa: E402

_tests.install()


def _load(name, relative):
    path = _ROOT / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


text_adder = _load("ln_text_adder_review", "nodes/text_adder.py")
slider = _load("ln_slider_review", "nodes/slider.py")
random_seed = _load("ln_random_seed_review", "nodes/random_seed.py")
outpaint = _load("ln_outpaint_review", "nodes/outpaint_board.py")
detect_common = _load("ln_detect_common_review", "nodes/detect_common.py")


class TextAdderReviewTests(unittest.TestCase):
    def test_parse_rgba_four_digit_hex(self):
        self.assertEqual(text_adder._parse_rgba("#f008"), (255, 0, 0, 136))

    def test_effective_max_width_chars_to_pixels(self):
        font = text_adder._load_font("", 48)
        self.assertEqual(text_adder._effective_max_width(12, font), 576)
        self.assertEqual(text_adder._effective_max_width(800, font), 800)
        self.assertEqual(text_adder._effective_max_width(0, font), 0)

    def test_center_align_small_max_width_stays_on_canvas(self):
        image = torch.zeros((1, 200, 800, 3))
        out = text_adder.render_text(
            image, "测试文字居中对齐", "", 48, 0, 0, 100, 20, 12, "center",
            "#ffffff", "#000000", 0,
        )
        ink = out[0].sum(dim=-1) > 0
        cols = ink.any(dim=0).nonzero().flatten()
        self.assertGreater(len(cols), 0)
        # 区域宽 576、起点 100：墨迹应落在 [100, 676] 内，而不是飞到左侧。
        self.assertGreaterEqual(int(cols.min()), 90)
        self.assertLessEqual(int(cols.max()), 686)

    def test_fallback_font_keeps_size(self):
        font = text_adder.ImageFont.load_default(size=48)
        hi = text_adder._load_font_scaled(font, 192)
        self.assertEqual(hi.size, 192)

    def test_supersample_factor_considers_line_width(self):
        self.assertEqual(text_adder._supersample_factor(512, 0, 200_000), 1)

    def test_huge_line_tile_raises_clear_error(self):
        image = torch.zeros((1, 64, 64, 3))
        with self.assertRaises(ValueError):
            text_adder.render_text(
                image, "长" * 400, "", 512, 0, 0, 0, 0, 0, "left",
                "#ffffff", "#000000", 0,
            )

    def test_color_alpha_applies(self):
        image = torch.zeros((1, 120, 400, 3))
        opaque = text_adder.render_text(
            image, "测试", "", 48, 0, 0, 10, 10, 0, "left", "#ffffff", "#000000", 0)
        half = text_adder.render_text(
            image, "测试", "", 48, 0, 0, 10, 10, 0, "left", "#ffffff80", "#000000", 0)
        self.assertGreater(float(opaque.max()), 0.9)
        self.assertLess(float(half.max()), 0.65)
        self.assertGreater(float(half.max()), 0.3)


class SliderReviewTests(unittest.TestCase):
    def test_half_step_rounds_up_like_frontend(self):
        self.assertEqual(slider.resolve_slider(0, 10, 0.025), 0.05)
        self.assertEqual(slider.resolve_slider(0, 10, 0.125), 0.15)


class RandomSeedReviewTests(unittest.TestCase):
    def test_server_increment_decrement(self):
        random_seed._last_server_seed = None
        self.assertEqual(random_seed.resolve_server_seed(100), 100)
        self.assertEqual(random_seed.resolve_server_seed(-2), 101)
        self.assertEqual(random_seed.resolve_server_seed(-2), 102)
        self.assertEqual(random_seed.resolve_server_seed(-3), 101)


class OutpaintReviewTests(unittest.TestCase):
    def test_total_pixel_cap(self):
        image = torch.zeros((1, 64, 64, 3))
        with self.assertRaises(ValueError):
            outpaint.outpaint(
                image, [20000, 20000, 20000, 20000], 0, 1, "#000000")


class DetectReviewTests(unittest.TestCase):
    def test_segm_gap_formula_per_side(self):
        # letterbox 画布 192x192、原图 160x120：每边 padding 应为 24 而非 48。
        h_segms = w_segms = 192
        ratio_orig = 120 / 160
        h_gap = max(0, int(round((h_segms - w_segms * ratio_orig) / 2)))
        self.assertEqual(h_gap, 24)

    def test_download_hash_mismatch_rejected(self):
        import io as _io
        import os
        import tempfile

        payload = b"x" * (2 * 1024 * 1024)

        class _Resp(_io.BytesIO):
            headers = {"Content-Length": str(len(payload))}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with tempfile.TemporaryDirectory() as tmp:
            dest = os.path.join(tmp, "model.pt")
            with mock.patch.object(
                detect_common.urllib.request, "urlopen",
                return_value=_Resp(payload),
            ):
                with self.assertRaises(RuntimeError):
                    detect_common._download_file(
                        "https://example.invalid/model.pt", dest, "测试模型", "0" * 64)
            self.assertFalse(os.path.exists(dest))


if __name__ == "__main__":
    unittest.main()
