import importlib
import sys
import types
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tests as _tests

_tests.install()

PACKAGE = "ln_nodes_text_redraw_tests"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(ROOT / "nodes")]
    sys.modules[PACKAGE] = package

text_redraw = importlib.import_module(f"{PACKAGE}.text_redraw")

SAMPLE_OCR = (
    "<ref>柳书涵（33岁）书婷</ref><box><1><9><209><56></box>, "
    "<ref>全职主妇</ref><box><442><11><538><53></box>,\n"
    "<ref>69KG</ref><box><65.5><157><135><198></box>"
)

GOLD = (232, 184, 75)


def _gold_on_black(width=800, height=450, angle=0.0):
    """合成原图：黑底金字，可选整体顺时针倾斜 angle 度。"""
    image = Image.new("RGB", (width, height), (0, 0, 0))
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    font = text_redraw._load_font(None, 40)
    draw.text((80, 200), "柳书涵全职主妇", font=font, fill=GOLD + (255,))
    if angle:
        layer = layer.rotate(-angle, resample=Image.BICUBIC, center=(width / 2, height / 2))
    image.paste(layer, (0, 0), layer)
    return np.asarray(image).astype(np.float32) / 255.0


class ParseOcrTests(unittest.TestCase):
    def test_parse_sample(self):
        entries = text_redraw.parse_ocr(SAMPLE_OCR)
        self.assertEqual(len(entries), 3)
        self.assertEqual(entries[0][0], "柳书涵（33岁）书婷")
        self.assertEqual(entries[0][1:], (1.0, 9.0, 209.0, 56.0))
        self.assertEqual(entries[2][1], 65.5)  # 小数坐标

    def test_parse_reversed_box_and_empty(self):
        entries = text_redraw.parse_ocr("<ref>甲</ref><box><200><100><50><20></box>")
        self.assertEqual(entries[0][1:], (50.0, 20.0, 200.0, 100.0))
        with self.assertRaises(ValueError):
            text_redraw.parse_ocr("没有格式的文字")
        with self.assertRaises(ValueError):
            text_redraw.parse_ocr("")


class SampleColorTests(unittest.TestCase):
    def test_gold_on_black(self):
        image = _gold_on_black()
        # 文字在 (80,200) 起、字号 40，框住整行
        color = text_redraw.sample_color(image, (70, 190, 420, 255))
        for got, want in zip(color[:3], GOLD):
            self.assertAlmostEqual(got, want, delta=25)

    def test_empty_box_falls_back_white(self):
        image = np.zeros((100, 100, 3), dtype=np.float32)
        self.assertEqual(text_redraw.sample_color(image, (200, 200, 300, 300)), (255, 255, 255, 255))


class EstimateAngleTests(unittest.TestCase):
    def test_horizontal_is_zero(self):
        image = _gold_on_black(angle=0.0)
        self.assertEqual(text_redraw.estimate_angle(image, (70, 190, 420, 255)), 0.0)

    def test_slanted_10_degrees(self):
        image = _gold_on_black(angle=10.0)
        angle = text_redraw.estimate_angle(image, (40, 150, 470, 300))
        self.assertAlmostEqual(angle, 10.0, delta=2.5)

    def test_slanted_negative(self):
        image = _gold_on_black(angle=-8.0)
        angle = text_redraw.estimate_angle(image, (40, 150, 470, 300))
        self.assertAlmostEqual(angle, -8.0, delta=2.5)


class FitFontSizeTests(unittest.TestCase):
    def test_width_fit(self):
        # 10 个全宽字、框宽 400：字号应约 40，不超过框高 51
        size = text_redraw.fit_font_size("柳书涵（33岁）书婷", 400, 51, None, bold=True)
        self.assertTrue(30 <= size <= 51)
        font = text_redraw._load_font(None, size)
        self.assertLessEqual(font.getlength("柳书涵（33岁）书婷"), 400 * 1.05)

    def test_height_cap(self):
        # 短文字宽框：字号被框高封顶
        size = text_redraw.fit_font_size("甲", 800, 40, None, bold=False)
        self.assertLessEqual(size, 40)


class ExecuteTests(unittest.TestCase):
    def _background(self, batch=1, height=450, width=800, channels=3):
        return torch.zeros((batch, height, width, channels), dtype=torch.float32)

    def test_draws_text_at_relative_position(self):
        out = text_redraw.LNTextRedraw.execute(
            self._background(), ocr_text=SAMPLE_OCR, color="#e8b84b"
        )[0]
        self.assertEqual(out.shape, (1, 450, 800, 3))
        frame = out[0].numpy()
        # 第一段文字框相对 (1,9)-(209,56) → 像素约 x 1-167, y 4-25，应有亮像素
        region = frame[0:30, 0:180]
        self.assertGreater(region.max(), 0.5)
        # 画面右下角无文字，应保持纯黑
        self.assertEqual(frame[400:, 600:].max(), 0.0)

    def test_relative_coords_scale_with_background(self):
        small = text_redraw.LNTextRedraw.execute(
            self._background(height=225, width=400), ocr_text=SAMPLE_OCR, color="#ffffff"
        )[0][0].numpy()
        # 同一相对框在小图上落在左上区域
        self.assertGreater(small[0:15, 0:90].max(), 0.5)
        self.assertEqual(small[200:, 300:].max(), 0.0)

    def test_batch_and_alpha(self):
        background = self._background(batch=2, channels=4)
        background[..., 3] = 0.5
        out = text_redraw.LNTextRedraw.execute(background, ocr_text=SAMPLE_OCR, color="#ffffff")[0]
        self.assertEqual(out.shape, (2, 450, 800, 4))
        # 文字处 alpha 被画成不透明，无文字处保持 0.5
        self.assertGreater(out[0, 0:30, 0:180, 3].max().item(), 0.9)
        self.assertAlmostEqual(out[0, 440, 790, 3].item(), 0.5, places=2)

    def test_sample_mode_requires_original(self):
        with self.assertRaises(ValueError):
            text_redraw.LNTextRedraw.execute(
                self._background(), ocr_text=SAMPLE_OCR, color_mode="原图采样"
            )

    def test_sample_mode_uses_original_color(self):
        original = torch.from_numpy(_gold_on_black()).unsqueeze(0)
        ocr = "<ref>柳书涵全职主妇</ref><box><100><422><525><567></box>"
        out = text_redraw.LNTextRedraw.execute(
            self._background(), ocr_text=ocr, color_mode="原图采样", original_image=original
        )[0][0].numpy()
        bright = out.reshape(-1, 3)[out.reshape(-1, 3).max(axis=1) > 0.5]
        self.assertGreater(len(bright), 50)
        median = np.median(bright, axis=0) * 255
        for got, want in zip(median, GOLD):
            self.assertAlmostEqual(got, want, delta=35)

    def test_schema(self):
        _tests.skip_if_stubbed(self)
        schema = text_redraw.LNTextRedraw.define_schema()
        self.assertEqual(schema.node_id, "LNTextRedraw")
        self.assertEqual(schema.category, "LN/文本")


if __name__ == "__main__":
    unittest.main()
