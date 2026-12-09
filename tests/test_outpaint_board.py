import importlib.util
import json
from pathlib import Path
import random
import sys
import unittest

import torch


MODULE_PATH = Path(__file__).resolve().parents[1] / "nodes" / "outpaint_board.py"
VECTORS_PATH = Path(__file__).resolve().parent / "outpaint_geometry_vectors.json"

_ROOT = MODULE_PATH.parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import tests as _tests  # noqa: E402  （测试引导，见 tests/__init__.py）

_tests.install()

SPEC = importlib.util.spec_from_file_location("ln_outpaint_tests", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("无法加载外补画板测试目标")
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

output_geometry = MODULE.output_geometry
limit_crops = MODULE.limit_crops
outpaint = MODULE.outpaint
resolve_layout = MODULE.resolve_layout


class SharedVectorsTests(unittest.TestCase):
    def test_python_geometry_matches_shared_vectors(self):
        vectors = json.loads(VECTORS_PATH.read_text(encoding="utf-8"))
        for case in vectors["output_geometry"]:
            width, height, pads, maximum, multiple = case["input"]
            geometry = output_geometry(width, height, pads, maximum, multiple)
            expected = case["output"]
            for key in ("scaled_w", "scaled_h", "width", "height", "adjustments"):
                self.assertEqual(geometry[key], expected[key], case["input"])
        for case in vectors["limit_crops"]:
            self.assertEqual(limit_crops(*case["input"]), case["output"])


class LimitCropsTests(unittest.TestCase):
    def test_single_side_crop_limited_to_ten_percent(self):
        self.assertEqual(limit_crops(100, 100, [-50, 0, 0, 0]), [-10, 0, 0, 0])
        self.assertEqual(limit_crops(100, 100, [-95, 0, 0, 0]), [-10, 0, 0, 0])

    def test_tiny_image_allows_no_crop(self):
        self.assertEqual(limit_crops(5, 5, [-4, 0, 0, 0]), [0, 0, 0, 0])

    def test_two_sides_share_budget(self):
        self.assertEqual(limit_crops(200, 100, [-30, -30, 0, 0]), [-10, -10, 0, 0])

    def test_positive_pads_untouched(self):
        self.assertEqual(limit_crops(100, 100, [10, 10, 10, 10]), [10, 10, 10, 10])


class GeometryInvariantTests(unittest.TestCase):
    def test_maximum_and_multiple_invariants_hold(self):
        rng = random.Random(20261209)
        for _ in range(400):
            width = rng.randint(8, 1200)
            height = rng.randint(8, 1200)
            pads = [rng.randint(-20, 300) for _ in range(4)]
            if width + pads[0] + pads[1] <= 0 or height + pads[2] + pads[3] <= 0:
                continue
            maximum = rng.choice([0, 64, 100, 128, 256, 512, 1024])
            multiple = rng.choice([0, 8, 16, 32, 64])
            geometry = output_geometry(width, height, pads, maximum, multiple)
            final_w, final_h = geometry["width"], geometry["height"]
            self.assertGreater(final_w, 0)
            self.assertGreater(final_h, 0)
            if maximum > 0:
                self.assertLessEqual(max(final_w, final_h), maximum)
            multiple_eff = multiple if (maximum <= 0 or maximum >= multiple) else 0
            if multiple_eff > 0:
                horizontal = pads[0] > 0 or pads[1] > 0
                vertical = pads[2] > 0 or pads[3] > 0
                if horizontal:
                    self.assertEqual(final_w % multiple_eff, 0, (width, height, pads, maximum, multiple))
                if vertical:
                    self.assertEqual(final_h % multiple_eff, 0, (width, height, pads, maximum, multiple))
                if maximum == 0:
                    # 无上限时两轴都应对齐
                    self.assertEqual(final_w % multiple_eff, 0, (width, height, pads, maximum, multiple))
                    self.assertEqual(final_h % multiple_eff, 0, (width, height, pads, maximum, multiple))

    def test_regression_maximum_100_multiple_64(self):
        geometry = output_geometry(50, 40, [10, 0, 0, 0], 100, 64)
        self.assertLessEqual(max(geometry["width"], geometry["height"]), 100)
        self.assertEqual(geometry["width"] % 64, 0)

    def test_maximum_smaller_than_multiple_prioritizes_maximum(self):
        geometry = output_geometry(64, 64, [10, 10, 10, 10], 32, 64)
        self.assertLessEqual(max(geometry["width"], geometry["height"]), 32)

    def test_final_size_over_total_edge_cap_raises(self):
        with self.assertRaises(ValueError):
            output_geometry(40000, 10, [0, 0, 0, 0], 0, 0)

    def test_huge_total_with_maximum_is_scaled_not_rejected(self):
        geometry = output_geometry(40000, 100, [0, 0, 0, 0], 1024, 0)
        self.assertLessEqual(max(geometry["width"], geometry["height"]), 1024)


class OutpaintTests(unittest.TestCase):
    def _image(self, width=64, height=48, channels=3):
        return torch.full((1, height, width, channels), 0.5, dtype=torch.float32)

    def test_basic_outpaint_shape_and_mask(self):
        canvas, mask, outpainted, geometry = outpaint(
            self._image(), [10, 10, 5, 5], 0, 0, "#808080"
        )
        self.assertEqual(tuple(canvas.shape), (1, 58, 84, 3))
        self.assertEqual(tuple(mask.shape), (1, 58, 84))
        self.assertTrue(outpainted)
        self.assertEqual(float(mask[0, 0, 0]), 1.0)
        self.assertEqual(float(mask[0, 29, 42]), 0.0)

    def test_huge_pads_without_maximum_raise_before_allocation(self):
        with self.assertRaises(ValueError):
            outpaint(self._image(), [100000, 100000, 0, 0], 0, 0, "#808080")

    def test_huge_pads_with_maximum_use_scaled_path(self):
        canvas, mask, _outpainted, geometry = outpaint(
            self._image(), [20000, 20000, 0, 0], 512, 0, "#808080"
        )
        self.assertEqual(canvas.shape[2], geometry["width"])
        self.assertLessEqual(max(geometry["width"], geometry["height"]), 512)

    def test_extra_channels_pad_with_zeros(self):
        canvas, _mask, _outpainted, _geometry = outpaint(
            self._image(channels=5), [4, 4, 4, 4], 0, 0, "#808080"
        )
        self.assertEqual(float(canvas[0, 0, 0, 4]), 0.0)

    def test_resolve_layout_clamps_pad_magnitude(self):
        layout = json.dumps(
            {"source": [64, 48], "pads": [10**9, 0, 0, 0], "translated": False}
        )
        pads, _translated, matched = resolve_layout(layout, 64, 48, [0, 0, 0, 0])
        self.assertTrue(matched)
        self.assertLessEqual(abs(pads[0]), MODULE.MAX_TOTAL_EDGE)


if __name__ == "__main__":
    unittest.main()
