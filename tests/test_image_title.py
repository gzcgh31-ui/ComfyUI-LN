import importlib.util
from pathlib import Path
import sys
import unittest

import torch


MODULE_PATH = Path(__file__).resolve().parents[1] / "nodes" / "image_title.py"

_ROOT = MODULE_PATH.parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import tests as _tests  # noqa: E402  （测试引导，见 tests/__init__.py）

_tests.install()

SPEC = importlib.util.spec_from_file_location("ln_image_title_tests", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("无法加载图片标题节点测试目标")
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

add_titles = MODULE.add_titles
LNImageTitle = MODULE.LNImageTitle
LNOutputSize = MODULE.LNOutputSize
LNTitleAlign = MODULE.LNTitleAlign
LNTitlePosition = MODULE.LNTitlePosition

_DEFAULTS = {
    "titles": "image-01",
    "title_position": LNTitlePosition.INSIDE_BOTTOM,
    "title_bar_color": "#2563EB",
    "title_bar_opacity": 60,
    "title_bar_height": 10,
    "font_size": 36,
    "text_padding": 4,
    "text_color": "#FFFFFF",
    "text_align": LNTitleAlign.CENTER,
    "output_size": LNOutputSize.ORIGINAL,
}


def _image(height: int, width: int, color: float = 0.5) -> torch.Tensor:
    return torch.full((1, height, width, 3), color, dtype=torch.float32)


def _titled(image: torch.Tensor, **overrides) -> torch.Tensor:
    return add_titles(image, **(_DEFAULTS | overrides))


def _schema_inputs() -> dict:
    schema = LNImageTitle.define_schema()
    return {item.id: item for item in schema.inputs}


class ImageTitleTests(unittest.TestCase):
    def test_outside_positions_grow_the_output_height(self):
        source = _image(100, 200)
        bottom = _titled(source, title_position=LNTitlePosition.OUTSIDE_BOTTOM)
        top = _titled(source, title_position=LNTitlePosition.OUTSIDE_TOP)

        self.assertEqual(tuple(bottom.shape), (1, 110, 200, 3))
        self.assertEqual(tuple(top.shape), (1, 110, 200, 3))

    def test_outside_bar_is_placed_on_the_requested_side(self):
        source = _image(100, 200, color=1.0)
        bottom = _titled(
            source,
            title_position=LNTitlePosition.OUTSIDE_BOTTOM,
            title_bar_opacity=100,
        )
        top = _titled(
            source,
            title_position=LNTitlePosition.OUTSIDE_TOP,
            title_bar_opacity=100,
        )

        bar_color = torch.tensor((0x25, 0x63, 0xEB), dtype=torch.float32) / 255.0
        # 取标题栏最左侧像素，避开居中的白色字形。
        self.assertTrue(
            torch.allclose(bottom[0, 105, 1], bar_color, atol=0.01),
            "底部标题栏应绘制在输出底部",
        )
        self.assertTrue(
            torch.allclose(bottom[0, 4, 1], torch.ones(3), atol=0.01),
            "底部标题栏之外应保留原图内容",
        )
        self.assertTrue(
            torch.allclose(top[0, 4, 1], bar_color, atol=0.01),
            "顶部标题栏应绘制在输出顶部",
        )
        self.assertTrue(
            torch.allclose(top[0, 105, 1], torch.ones(3), atol=0.01),
            "顶部标题栏之外应保留原图内容",
        )

    def test_inside_positions_keep_the_original_size(self):
        source = _image(100, 200)
        for position in (
            LNTitlePosition.INSIDE_TOP,
            LNTitlePosition.MIDDLE,
            LNTitlePosition.INSIDE_BOTTOM,
        ):
            self.assertEqual(
                tuple(_titled(source, title_position=position).shape),
                (1, 100, 200, 3),
                position.value,
            )

    def test_inside_bar_is_blended_over_the_image(self):
        white = _image(100, 200, color=1.0)
        result = _titled(
            white,
            title_position=LNTitlePosition.INSIDE_TOP,
            title_bar_opacity=50,
        )

        bar_color = torch.tensor((0x25, 0x63, 0xEB), dtype=torch.float32) / 255.0
        expected = (bar_color + torch.ones(3)) / 2
        self.assertTrue(torch.allclose(result[0, 2, 2], expected, atol=0.02))
        self.assertTrue(torch.allclose(result[0, 50, 2], torch.ones(3), atol=0.01))

    def test_fully_transparent_bar_keeps_the_pixels_unchanged(self):
        white = _image(100, 200, color=1.0)
        result = _titled(
            white,
            title_position=LNTitlePosition.INSIDE_TOP,
            title_bar_opacity=0,
        )
        self.assertTrue(torch.allclose(result, white, atol=0.01))

    def test_titles_cover_every_frame_of_a_batch(self):
        batch = torch.cat((_image(100, 200, 0.2), _image(100, 200, 0.8)), dim=0)
        result = _titled(
            batch,
            titles="first\nsecond",
            title_position=LNTitlePosition.OUTSIDE_TOP,
        )

        self.assertEqual(tuple(result.shape), (2, 110, 200, 3))
        self.assertFalse(torch.allclose(result[0], result[1]))

    def test_missing_title_lines_leave_frames_without_a_bar(self):
        batch = torch.cat((_image(100, 200, 0.2), _image(100, 200, 0.8)), dim=0)
        outside = _titled(
            batch,
            titles="only-one",
            title_position=LNTitlePosition.OUTSIDE_TOP,
            title_bar_opacity=100,
        )
        inside = _titled(
            batch,
            titles="only-one",
            title_bar_opacity=100,
        )

        bar_color = torch.tensor((0x25, 0x63, 0xEB), dtype=torch.float32) / 255.0
        # 图外模式仍扩展高度保持批次等高，但无标题帧的扩展区是边缘像素复制，
        # 不是色条颜色。
        self.assertEqual(tuple(outside.shape), (2, 110, 200, 3))
        self.assertTrue(
            torch.allclose(outside[1, :10], batch[1, :1].expand(10, 200, 3), atol=0.01),
            "缺少标题行的帧扩展区应复制边缘像素",
        )
        self.assertFalse(
            torch.allclose(outside[1, 5, 1], bar_color, atol=0.01),
            "缺少标题行的帧不应绘制色条",
        )
        self.assertTrue(
            torch.allclose(outside[1, 10:], batch[1], atol=0.01),
            "缺少标题行的帧不应改动原图内容",
        )
        # 图内模式下无标题帧应完全不变。
        self.assertEqual(tuple(inside.shape), (2, 100, 200, 3))
        self.assertTrue(
            torch.allclose(inside[1], batch[1], atol=0.01),
            "图内模式缺少标题行的帧不应有任何改动",
        )

    def test_outside_bar_opacity_applies_to_rgb_output(self):
        white = _image(100, 200, color=1.0)
        result = _titled(
            white,
            title_position=LNTitlePosition.OUTSIDE_BOTTOM,
            title_bar_opacity=50,
        )

        bar_color = torch.tensor((0x25, 0x63, 0xEB), dtype=torch.float32) / 255.0
        expected = (bar_color + torch.ones(3)) / 2
        self.assertTrue(
            torch.allclose(result[0, 105, 1], expected, atol=0.02),
            "图外色条透明度应对 RGB 输出生效（与白色混合）",
        )

    def test_text_shrinks_to_fit_the_bar(self):
        from PIL import Image, ImageDraw

        draw = ImageDraw.Draw(Image.new("RGBA", (200, 10)))
        font, fitted = MODULE._fit_text(
            draw, "image-01", 36, max_width=192, max_height=10
        )
        left, top, right, bottom = draw.textbbox((0, 0), fitted, font=font)
        self.assertLessEqual(bottom - top, 10)
        self.assertLessEqual(right - left, 192)
        # 36px 字体的字形高度必然超过 10px，能适配说明字号已被缩小。
        _, top36, _, bottom36 = draw.textbbox(
            (0, 0), "image-01", font=MODULE._load_font(36)
        )
        self.assertGreater(bottom36 - top36, 10)

    def test_overlong_text_is_truncated_with_ellipsis(self):
        from PIL import Image, ImageDraw

        draw = ImageDraw.Draw(Image.new("RGBA", (100, 40)))
        font, fitted = MODULE._fit_text(
            draw, "a-very-long-title-that-cannot-fit", 36, max_width=60, max_height=40
        )
        left, _, right, _ = draw.textbbox((0, 0), fitted, font=font)
        self.assertLessEqual(right - left, 60)
        self.assertTrue(fitted.endswith("…"))

    def test_eight_digit_hex_colors_are_accepted(self):
        source = _image(100, 200)
        result = _titled(
            source,
            title_bar_color="#2563EBFF",
            text_color="#FFFFFF80",
        )
        self.assertEqual(tuple(result.shape), (1, 100, 200, 3))
    def test_blank_titles_keep_the_input_untouched(self):
        source = _image(100, 200)
        result = _titled(source, titles="")
        self.assertIs(result, source)

    def test_blank_titles_still_apply_the_requested_output_size(self):
        source = _image(100, 200)
        result = _titled(source, titles="", output_size=LNOutputSize.K1)
        self.assertEqual(tuple(result.shape), (1, 512, 1024, 3))

    def test_output_size_scales_the_longest_edge(self):
        portrait = _titled(_image(200, 100), output_size=LNOutputSize.K2)
        small = _titled(_image(64, 64), output_size=LNOutputSize.K1)
        kept = _titled(_image(64, 64), output_size=LNOutputSize.ORIGINAL)

        self.assertEqual(tuple(portrait.shape), (1, 2048, 1024, 3))
        self.assertEqual(tuple(small.shape), (1, 1024, 1024, 3))
        self.assertEqual(tuple(kept.shape), (1, 64, 64, 3))

    def test_string_and_enum_options_are_accepted(self):
        source = _image(100, 200)
        from_strings = _titled(
            source,
            title_position="outside_bottom",
            text_align="left",
            output_size="original",
            title_bar_opacity="60",
            title_bar_height="10%",
        )
        from_enums = _titled(
            source,
            title_position=LNTitlePosition.OUTSIDE_BOTTOM,
            text_align=LNTitleAlign.LEFT,
        )

        self.assertEqual(tuple(from_strings.shape), (1, 110, 200, 3))
        self.assertTrue(torch.allclose(from_strings, from_enums, atol=0.001))

    def test_chinese_titles_are_rendered(self):
        source = _image(200, 400, color=0.0)
        result = _titled(
            source,
            titles="图片标题",
            title_position=LNTitlePosition.INSIDE_BOTTOM,
            title_bar_opacity=0,
            text_color="#FFFFFF",
            font_size=64,
            title_bar_height=40,
        )

        self.assertEqual(tuple(result.shape), (1, 200, 400, 3))
        self.assertGreater(
            result.max().item(), 0.5, "标题文字应绘制到输出图像上"
        )

    def test_invalid_inputs_are_rejected(self):
        source = _image(100, 200)
        with self.assertRaises(ValueError):
            _titled(source, title_bar_color="蓝色")
        with self.assertRaises(ValueError):
            _titled(source, text_color="#FFFF")
        with self.assertRaises(ValueError):
            _titled(source, title_bar_opacity=120)
        with self.assertRaises(ValueError):
            _titled(source, title_bar_height=-5)
        with self.assertRaises(ValueError):
            _titled(source, title_position="左上")
        with self.assertRaises(ValueError):
            _titled(source, output_size="8K")
        with self.assertRaises(ValueError):
            _titled(source, font_size=0)
        with self.assertRaises(ValueError):
            _titled(torch.zeros((2, 3, 4), dtype=torch.float32))

    def test_input_channels_decide_the_output_channels(self):
        rgb = _image(64, 128)
        rgba = torch.cat((rgb, torch.full((1, 64, 128, 1), 0.5)), dim=-1)

        self.assertEqual(tuple(_titled(rgb).shape), (1, 64, 128, 3))
        self.assertEqual(
            tuple(_titled(rgba, title_position="outside_top").shape), (1, 70, 128, 4)
        )
        self.assertEqual(tuple(_titled(rgba).shape), (1, 64, 128, 4))

    def test_rgba_input_keeps_its_alpha_values(self):
        rgb = _image(64, 128, color=0.25)
        alpha = torch.full((1, 64, 128, 1), 0.5)
        rgba = torch.cat((rgb, alpha), dim=-1)

        result = _titled(rgba, title_position="outside_top", title_bar_height=50)
        bar_height = round(64 * 50 / 100)
        self.assertEqual(tuple(result.shape), (1, 64 + bar_height, 128, 4))
        self.assertTrue(
            torch.allclose(
                result[0, bar_height:, :, 3],
                torch.full_like(result[0, bar_height:, :, 3], 0.5),
                atol=0.01,
            ),
            "图片区域应保留输入 alpha",
        )
        # 标题栏叠加后透明度不会低于标题栏自身的不透明度。
        self.assertGreaterEqual(result[0, :bar_height, :, 3].min().item(), 0.55)

    def test_schema_is_localized_and_defaults_match_the_reference(self):
        _tests.skip_if_stubbed(self)
        schema = LNImageTitle.define_schema()
        inputs = _schema_inputs()

        self.assertEqual(schema.node_id, "LNImageTitle")
        self.assertEqual(schema.display_name, "LN-图片标题")
        self.assertEqual(schema.category, "LN/文本")
        self.assertEqual(inputs["image"].display_name, "图片")
        self.assertEqual(inputs["titles"].display_name, "独立标题（每行一个）")
        self.assertEqual(inputs["titles"].default, "image-01")
        self.assertTrue(inputs["titles"].multiline)
        self.assertEqual(
            inputs["title_position"].options,
            ["outside_top", "inside_top", "middle", "inside_bottom", "outside_bottom"],
        )
        self.assertEqual(inputs["title_position"].default, "inside_bottom")
        self.assertEqual(inputs["title_bar_color"].default, "#2563EB")
        self.assertEqual(inputs["title_bar_opacity"].default, 60)
        self.assertEqual(inputs["title_bar_height"].default, 10)
        self.assertEqual(inputs["font_size"].default, 36)
        self.assertEqual(inputs["text_padding"].default, 4)
        self.assertEqual(inputs["text_color"].default, "#FFFFFF")
        self.assertEqual(inputs["text_align"].options, ["left", "center", "right"])
        self.assertEqual(inputs["text_align"].default, "center")
        self.assertEqual(
            inputs["output_size"].options, ["original", "1k", "2k", "4k"]
        )
        self.assertEqual(inputs["output_size"].default, "original")
        self.assertEqual([item.id for item in schema.outputs], ["IMAGE"])

    def test_widgets_use_socketless_colors_and_percent_suffixes(self):
        _tests.skip_if_stubbed(self)
        inputs = _schema_inputs()
        self.assertTrue(inputs["title_bar_color"].socketless)
        self.assertTrue(inputs["text_color"].socketless)
        self.assertEqual(inputs["title_bar_opacity"].extra_dict, {"suffix": "%"})
        self.assertEqual(inputs["title_bar_height"].extra_dict, {"suffix": "%"})
        self.assertEqual((inputs["title_bar_opacity"].min, inputs["title_bar_opacity"].max), (0, 100))
        self.assertEqual((inputs["title_bar_height"].min, inputs["title_bar_height"].max), (1, 100))


if __name__ == "__main__":
    unittest.main()
