import importlib
import sys
import types
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tests as _tests

_tests.install()

PACKAGE = "ln_nodes_watermark_tests"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(ROOT / "nodes")]
    sys.modules[PACKAGE] = package

watermark = importlib.import_module(f"{PACKAGE}.watermark")
LNWatermark = watermark.LNWatermark


def _image(width=200, height=100, value=0.0, channels=3, batch=1):
    return torch.full((batch, height, width, channels), value, dtype=torch.float32)


def _run(image, **kwargs):
    params = dict(
        text="水印",
        font="",
        size_percent=20,
        opacity=100,
        horizontal="居中",
        vertical="居中",
        x_offset_percent=0,
        y_offset_percent=0,
        color="#ffffff",
        tile=False,
        angle=0,
        spacing_percent=10,
        output_alpha=False,
    )
    params.update(kwargs)
    result = LNWatermark.execute(image, **params)
    return result.args[0]


class PositionTests(unittest.TestCase):
    def test_center(self):
        self.assertEqual(watermark._position(200, 100, 40, 20, "居中", "居中", 0, 0), (80, 40))

    def test_corners_with_offset(self):
        self.assertEqual(watermark._position(200, 100, 40, 20, "靠左", "靠上", 10, 10), (20, 10))
        self.assertEqual(watermark._position(200, 100, 40, 20, "靠右", "靠下", 10, 10), (140, 70))

    def test_center_offset_moves_right_down(self):
        self.assertEqual(watermark._position(200, 100, 40, 20, "居中", "居中", 10, 10), (100, 50))


class TextWatermarkTests(unittest.TestCase):
    def test_text_watermark_draws_white_pixels(self):
        output = _run(_image())
        self.assertEqual(output.shape, (1, 100, 200, 3))
        self.assertGreater(output.max().item(), 0.9)
        # 居中：四角应保持黑色
        self.assertEqual(output[0, 0, 0].max().item(), 0.0)
        self.assertEqual(output[0, -1, -1].max().item(), 0.0)

    def test_opacity_scales_brightness(self):
        full = _run(_image(), opacity=100)
        half = _run(_image(), opacity=50)
        self.assertAlmostEqual(half.max().item(), full.max().item() * 0.5, delta=0.02)

    def test_size_zero_and_empty_text_are_passthrough(self):
        image = _image(value=0.3)
        # 经过 uint8 往返会有 1/255 量级的量化误差
        self.assertTrue(torch.allclose(_run(image, size_percent=0), image, atol=1 / 255))
        self.assertTrue(torch.allclose(_run(image, text=""), image, atol=1 / 255))
        self.assertTrue(torch.allclose(_run(image, opacity=0), image, atol=1 / 255))

    def test_color_is_applied(self):
        output = _run(_image(), color="#ff0000")
        red = output[0, :, :, 0].max().item()
        green = output[0, :, :, 1].max().item()
        self.assertGreater(red, 0.9)
        self.assertLess(green, 0.05)

    def test_tile_covers_corners(self):
        output = _run(_image(), tile=True, size_percent=30)
        corners = [output[0, 2, 2], output[0, 2, -3], output[0, -3, 2], output[0, -3, -3]]
        # 平铺从负一格开始铺，四角附近应有水印像素（取角落小块最大值）
        blocks = [
            output[0, :20, :30].max().item(),
            output[0, :20, -30:].max().item(),
            output[0, -20:, :30].max().item(),
            output[0, -20:, -30:].max().item(),
        ]
        self.assertTrue(all(block > 0.5 for block in blocks), blocks)
        self.assertEqual(len(corners), 4)

    def test_rotation_changes_output(self):
        flat = _run(_image(), angle=0)
        rotated = _run(_image(), angle=45)
        self.assertFalse(torch.allclose(flat, rotated))

    def test_batch_frames_all_processed(self):
        output = _run(_image(batch=3))
        self.assertEqual(output.shape[0], 3)
        for index in range(3):
            self.assertGreater(output[index].max().item(), 0.9)


class ImageWatermarkTests(unittest.TestCase):
    def test_image_watermark_scales_by_own_size(self):
        mark = torch.ones((1, 40, 40, 3))
        output = _run(_image(), watermark_image=mark, size_percent=50, horizontal="靠左", vertical="靠上")
        # 水印图 40x40 缩到 20x20 贴左上角
        self.assertGreater(output[0, 5, 5].max().item(), 0.9)
        self.assertEqual(output[0, 30, 30].max().item(), 0.0)

    def test_image_watermark_ignores_text_and_tile(self):
        mark = torch.ones((1, 40, 40, 3))
        output = _run(_image(), watermark_image=mark, size_percent=50, tile=True, text="不应出现")
        # 平铺不生效：右下角保持黑色
        self.assertEqual(output[0, -5, -5].max().item(), 0.0)

    def test_image_watermark_alpha_scaled(self):
        mark = torch.ones((1, 40, 40, 4))
        output = _run(_image(), watermark_image=mark, size_percent=100, opacity=50,
                      horizontal="靠左", vertical="靠上")
        self.assertAlmostEqual(output[0, 5, 5, 0].item(), 0.5, delta=0.02)


class AlphaOutputTests(unittest.TestCase):
    def test_output_alpha_true_keeps_four_channels(self):
        output = _run(_image(channels=4), output_alpha=True)
        self.assertEqual(output.shape, (1, 100, 200, 4))

    def test_output_alpha_false_drops_alpha(self):
        output = _run(_image(channels=4), output_alpha=False)
        self.assertEqual(output.shape, (1, 100, 200, 3))


class SchemaTests(unittest.TestCase):
    def test_schema_shape(self):
        _tests.skip_if_stubbed(self)
        schema = LNWatermark.define_schema()
        self.assertEqual(schema.node_id, "LNWatermark")
        self.assertEqual(schema.display_name, "LN-图像水印")
        self.assertEqual(schema.category, "LN/图像")
        input_ids = [item.id for item in schema.inputs]
        self.assertEqual(input_ids[0], "image")
        self.assertIn("watermark_image", input_ids)
        self.assertEqual([item.id for item in schema.outputs], ["image"])


if __name__ == "__main__":
    unittest.main()
