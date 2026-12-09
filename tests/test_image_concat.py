import importlib.util
import sys
import unittest
from pathlib import Path

import torch

MODULE_PATH = Path(__file__).resolve().parents[1] / "nodes" / "image_concat.py"

_ROOT = MODULE_PATH.parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import tests as _tests  # noqa: E402  （测试引导，见 tests/__init__.py）

_tests.install()

SPEC = importlib.util.spec_from_file_location("ln_image_concat_tests", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("无法加载多图拼接节点测试目标")
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

compose_grid = MODULE.compose_grid


def _compose(batches, **overrides):
    args = {
        "layout": "横向",
        "crop_mode": "none",
        "columns": 0,
        "spacing": 0,
        "background_color": "#FF0000",
    }
    args.update(overrides)
    return compose_grid(batches, **args)


class ImageConcatTests(unittest.TestCase):
    def test_single_channel_input_is_replicated_to_rgb(self):
        gray = torch.full((1, 8, 8, 1), 0.5)

        result = _compose([gray])

        self.assertEqual(tuple(result.shape), (1, 8, 8, 3))
        self.assertTrue(torch.allclose(result, torch.full_like(result, 0.5), atol=0.01))

    def test_gray_alpha_input_is_composited_on_background(self):
        # C=2：灰度 0 + Alpha 0（全透明）应显示背景色红色，而不是黑色。
        image = torch.zeros((1, 8, 8, 2))

        result = _compose([image])

        self.assertTrue(torch.allclose(result[0, 0, 0], torch.tensor((1.0, 0.0, 0.0)), atol=0.01))

    def test_rgba_transparent_pixels_use_background_color(self):
        image = torch.zeros((1, 8, 8, 4))  # 全透明黑
        image[0, :4, :, 3] = 1.0  # 上半不透明黑

        result = _compose([image])

        self.assertTrue(torch.allclose(result[0, 6, 0], torch.tensor((1.0, 0.0, 0.0)), atol=0.01))
        self.assertTrue(torch.allclose(result[0, 1, 0], torch.zeros(3), atol=0.01))

    def test_uint8_tensor_is_scaled_by_255(self):
        image = torch.full((1, 8, 8, 3), 128, dtype=torch.uint8)

        result = _compose([image])

        self.assertTrue(
            torch.allclose(result, torch.full_like(result, 128 / 255), atol=0.01),
            "uint8 输入应按 /255 换算，而不是被截断成近全白",
        )

    def test_unsupported_channel_count_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "通道数"):
            _compose([torch.zeros((1, 8, 8, 5))])

    def test_image_count_cap_is_enforced(self):
        batch = torch.zeros((257, 2, 2, 3))

        with self.assertRaisesRegex(ValueError, "256"):
            _compose([batch])

    def test_canvas_pixel_cap_is_enforced(self):
        # 30 张 64×2048 纵向拼接 + 大间距，画布远超 64MP。
        batch = torch.zeros((30, 2048, 64, 3), dtype=torch.uint8)

        with self.assertRaisesRegex(ValueError, "64MP"):
            _compose([batch], layout="纵向", spacing=1024)

    def test_crop_with_grid_columns_is_rejected(self):
        pair = [torch.zeros((1, 16, 16, 3)), torch.ones((1, 16, 16, 3))]

        with self.assertRaisesRegex(ValueError, "裁切"):
            _compose(pair, layout="网格", crop_mode="标准裁切", columns=2)
        with self.assertRaisesRegex(ValueError, "裁切"):
            _compose(pair, layout="网格", crop_mode="标准裁切", columns=0)

    def test_crop_with_single_grid_column_still_works(self):
        pair = [torch.zeros((1, 16, 16, 3)), torch.ones((1, 16, 16, 3))]

        result = _compose(pair, layout="网格", crop_mode="标准裁切", columns=1)

        self.assertEqual(tuple(result.shape), (1, 16, 16, 3))
        self.assertTrue(torch.allclose(result[0, 2, 8], torch.zeros(3), atol=0.01))
        self.assertTrue(torch.allclose(result[0, 13, 8], torch.ones(3), atol=0.01))

    def test_horizontal_and_grid_shapes(self):
        pair = [torch.zeros((1, 10, 20, 3)), torch.ones((1, 10, 20, 3))]

        horizontal = _compose(pair, spacing=2)
        self.assertEqual(tuple(horizontal.shape), (1, 14, 46, 3))

        grid = _compose(pair, layout="网格", columns=2, spacing=2)
        self.assertEqual(tuple(grid.shape), (1, 14, 46, 3))

    def test_crop_rejects_one_pixel_split_axis(self):
        pair = [torch.zeros((1, 16, 1, 3)), torch.ones((1, 16, 1, 3))]

        with self.assertRaisesRegex(ValueError, "至少为 2 像素"):
            _compose(pair, layout="横向", crop_mode="标准裁切")

        tall_pair = [torch.zeros((1, 1, 16, 3)), torch.ones((1, 1, 16, 3))]
        with self.assertRaisesRegex(ValueError, "至少为 2 像素"):
            _compose(tall_pair, layout="纵向", crop_mode="标准裁切")

    def test_schema_output_is_localized(self):
        _tests.skip_if_stubbed(self)
        schema = MODULE.LNImageConcat.define_schema()
        self.assertEqual(schema.outputs[0].id, "IMAGE")
        self.assertEqual(schema.outputs[0].display_name, "图像")


if __name__ == "__main__":
    unittest.main()
