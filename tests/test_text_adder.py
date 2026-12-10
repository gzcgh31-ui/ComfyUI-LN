import importlib.util
import os
from pathlib import Path
import sys
import unittest

import numpy as np
import torch


MODULE_PATH = Path(__file__).resolve().parents[1] / "nodes" / "text_adder.py"

_ROOT = MODULE_PATH.parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import tests as _tests  # noqa: E402  （测试引导，见 tests/__init__.py）

_tests.install()

SPEC = importlib.util.spec_from_file_location("ln_text_adder_tests", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("无法加载文字添加节点测试目标")
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

font_names = MODULE._font_names
load_font = MODULE._load_font
parse_rgba = MODULE._parse_rgba
resolve_font_path = MODULE._resolve_font_path
wrap_lines = MODULE._wrap_lines
render_text = MODULE.render_text

WIDTH, HEIGHT = 640, 480
BACKGROUND = (30, 30, 40)
# 固定使用随包中文字体，保证结果可复现
CJK_FONT = "思源黑体-常规 (随包)"
# 随包字体未下载时（fonts/ 为空），依赖真实字形的用例应跳过而不是失败：
# 节点运行时会回退到 PIL 内置字体，但测试的像素断言只对随包字体成立。
_HAS_BUNDLED_CJK = bool(resolve_font_path(CJK_FONT))
_SKIP_NO_BUNDLED = "随包字体未下载（先运行 _download_fonts.py）"


def _canvas(color=BACKGROUND, batch=1, channels=3):
    tensor = torch.zeros((batch, HEIGHT, WIDTH, channels), dtype=torch.float32)
    for index in range(channels):
        # 颜色不足 4 个分量时，第 4 个通道（alpha）取 1.0
        value = color[index] if index < len(color) else 255
        tensor[..., index] = value / 255.0
    return tensor


def _render(image=None, text="测试", **overrides):
    args = {
        "font": CJK_FONT,
        "font_size": 48,
        "letter_spacing": 0,
        "line_spacing": 0,
        "x": 40,
        "y": 40,
        "max_width": 0,
        "align": "left",
        "color": "#ffffff",
        "outline_color": "#000000",
        "outline_width": 0,
    }
    args.update(overrides)
    return render_text(image if image is not None else _canvas(), text, **args)


def _pixels(tensor, index=0):
    return (tensor[index].detach().cpu().numpy() * 255.0).round().astype(np.int16)


def _ink(tensor, index=0):
    """与底色不同的像素掩码（即文字 + 描边覆盖处）"""
    return np.abs(_pixels(tensor, index) - np.array(BACKGROUND, np.int16)).sum(axis=2) > 24


def _bounds(tensor, index=0):
    mask = _ink(tensor, index)
    if mask.ndim == 3:
        mask = mask.any(axis=2)
    rows, cols = np.where(mask)
    if len(rows) == 0:
        return None
    return int(rows.min()), int(rows.max()), int(cols.min()), int(cols.max())


def _row_bands(tensor, index=0):
    mask = _ink(tensor, index)
    if mask.ndim == 3:
        mask = mask.any(axis=2)
    rows = np.where(mask.any(axis=1))[0]
    bands = []
    if len(rows) == 0:
        return bands
    start = previous = int(rows[0])
    for row in rows[1:]:
        row = int(row)
        if row != previous + 1:
            bands.append((start, previous))
            start = row
        previous = row
    bands.append((start, previous))
    return bands


class FontResolutionTests(unittest.TestCase):
    def test_font_list_is_not_empty(self):
        self.assertGreater(len(font_names()), 0)

    @unittest.skipUnless(_HAS_BUNDLED_CJK, _SKIP_NO_BUNDLED)
    def test_bundled_font_can_be_loaded_and_draws_cjk(self):
        font = load_font(CJK_FONT, 48)
        self.assertGreater(font.getbbox("国")[2], 10)

    def test_unknown_font_name_falls_back_without_raising(self):
        self.assertIsNotNone(load_font("绝对不存在的字体XYZ", 32))
        self.assertIsNotNone(load_font("", 32))
        self.assertIsNotNone(load_font(None, 32))

    @unittest.skipUnless(_HAS_BUNDLED_CJK, _SKIP_NO_BUNDLED)
    def test_fuzzy_name_and_direct_path_resolve(self):
        self.assertIsNotNone(load_font("LXGWWenKai", 32))
        path = resolve_font_path(CJK_FONT)
        self.assertTrue(path)
        self.assertIsNotNone(load_font(path, 32))

    def test_font_size_is_clamped_to_at_least_one(self):
        self.assertIsNotNone(load_font(CJK_FONT, 0))

    def test_font_index_only_lists_fonts_folder(self):
        # 字体下拉只列 fonts/ 文件夹里的字体，不读取系统字体。
        self.assertEqual(MODULE._font_dirs(), [("随包", MODULE.FONTS_DIR)])
        for name in font_names():
            self.assertNotIn("(系统)", name)
        for path in MODULE._font_index().values():
            if path:
                self.assertTrue(
                    os.path.abspath(path).startswith(os.path.abspath(MODULE.FONTS_DIR)),
                    path,
                )

    def test_bundled_fonts_render_cjk_without_error(self):
        for name in font_names():
            if "(随包)" not in name:
                continue
            with self.subTest(font=name):
                self.assertIsNotNone(_bounds(_render(text="国永龍", font=name)))


class ColorParsingTests(unittest.TestCase):
    def test_hex_forms(self):
        self.assertEqual(parse_rgba("#ff0000"), (255, 0, 0, 255))
        self.assertEqual(parse_rgba("#f00"), (255, 0, 0, 255))
        self.assertEqual(parse_rgba("#ff000080"), (255, 0, 0, 128))

    def test_color_names_are_not_mistaken_for_hex_shorthand(self):
        self.assertEqual(parse_rgba("red"), (255, 0, 0, 255))
        self.assertEqual(parse_rgba("#red"), (255, 0, 0, 255))
        self.assertEqual(parse_rgba("white"), (255, 255, 255, 255))

    def test_invalid_and_empty_fall_back_to_default(self):
        self.assertEqual(parse_rgba("不是颜色"), (0, 0, 0, 255))
        self.assertEqual(parse_rgba(""), (0, 0, 0, 255))
        self.assertEqual(parse_rgba(None), (0, 0, 0, 255))

    def test_tuple_input(self):
        self.assertEqual(parse_rgba((1, 2, 3)), (1, 2, 3, 255))


class WrappingTests(unittest.TestCase):
    def setUp(self):
        if not _HAS_BUNDLED_CJK:
            self.skipTest(_SKIP_NO_BUNDLED)
    def test_max_width_zero_keeps_single_line(self):
        font = load_font(CJK_FONT, 48)
        self.assertEqual(wrap_lines("一段不算短的文字", font, 0, 0), ["一段不算短的文字"])

    def test_wide_text_wraps_by_pixel_width(self):
        font = load_font(CJK_FONT, 48)
        lines = wrap_lines("这是一段需要自动折行的很长很长的测试文字内容", font, 200, 0)
        self.assertGreaterEqual(len(lines), 2)
        for line in lines:
            self.assertLessEqual(font.getlength(line), 200 + font.size)

    def test_small_max_width_is_treated_as_characters_per_line(self):
        font = load_font(CJK_FONT, 48)
        lines = wrap_lines("这是一段需要自动折行的很长很长的测试文字内容", font, 6, 0)
        self.assertGreaterEqual(len(lines), 4)

    def test_explicit_newlines_and_blank_lines_are_kept(self):
        font = load_font(CJK_FONT, 48)
        self.assertEqual(wrap_lines("第一段\n\n第二段", font, 0, 0), ["第一段", "", "第二段"])


class RenderingTests(unittest.TestCase):
    def setUp(self):
        if not _HAS_BUNDLED_CJK:
            self.skipTest(_SKIP_NO_BUNDLED)
    def test_output_shape_matches_input(self):
        image = _canvas()
        result = _render(image)
        self.assertEqual(tuple(result.shape), (1, HEIGHT, WIDTH, 3))
        self.assertEqual(result.dtype, image.dtype)

    def test_empty_text_returns_original_image(self):
        image = _canvas()
        self.assertTrue(torch.equal(_render(image, text=""), image))

    def test_text_is_actually_drawn(self):
        self.assertGreater(int(_ink(_render()).sum()), 100)

    def test_y_is_the_top_of_the_first_line(self):
        bands = _row_bands(_render(text="国国\n国国\n国国", font_size=60, y=100, line_spacing=30))
        self.assertEqual(len(bands), 3)
        self.assertLessEqual(abs(bands[0][0] - 100), 2)

    def test_line_spacing_shifts_lines_linearly(self):
        def gap(spacing):
            bands = _row_bands(_render(text="国\n国", font_size=60, y=40, line_spacing=spacing))
            self.assertEqual(len(bands), 2)
            return bands[1][0] - bands[0][0]

        self.assertEqual(gap(12) - gap(0), 12)
        self.assertEqual(gap(40) - gap(0), 40)
        self.assertLess(gap(-14), gap(0))

    def test_letter_spacing_widens_and_tightens_text(self):
        def width(spacing):
            bounds = _bounds(_render(text="国国国国", font_size=60, letter_spacing=spacing))
            return bounds[3] - bounds[2]

        base = width(0)
        self.assertEqual(width(40) - base, 120)
        self.assertEqual(width(-20) - base, -60)

    def test_glyph_width_cache_is_keyed_by_font_and_size(self):
        """回归：缓存键不能用 id(font)，否则字号之间会串味、结果随调用顺序漂移"""
        small = load_font(CJK_FONT, 24)
        large = load_font(CJK_FONT, 60)
        small_width = MODULE._measure(small, "国")
        large_width = MODULE._measure(large, "国")
        self.assertAlmostEqual(small_width, 24.0, delta=0.5)
        self.assertAlmostEqual(large_width, 60.0, delta=0.5)
        # 再问一次小字号，必须还是小字号的值
        self.assertAlmostEqual(MODULE._measure(small, "国"), small_width, delta=0.01)

    def test_alignment_places_text_inside_max_width(self):
        limit = 400
        left = _bounds(_render(text="国", font_size=60, x=100, max_width=limit, align="left"))
        center = _bounds(_render(text="国", font_size=60, x=100, max_width=limit, align="center"))
        right = _bounds(_render(text="国", font_size=60, x=100, max_width=limit, align="right"))
        self.assertLessEqual(left[2] - 100, 12)
        self.assertLessEqual(abs((center[2] + center[3]) / 2 - (100 + limit / 2)), 2)
        self.assertLessEqual(abs(right[3] - (100 + limit)), 12)

    def test_color_control_changes_fill(self):
        pixels = _pixels(_render(text="国", font_size=80, color="#ff0000",
                                 outline_color="#00ff00", outline_width=0))
        red = int(((pixels[..., 0] > 200) & (pixels[..., 1] < 70) & (pixels[..., 2] < 70)).sum())
        self.assertGreater(red, 200)

    def test_outline_adds_color_and_expands_bounds(self):
        plain = _render(text="国", font_size=80, color="#ff0000")
        outlined = _render(text="国", font_size=80, color="#ff0000",
                           outline_color="#00ff00", outline_width=6)
        plain_bounds, outlined_bounds = _bounds(plain), _bounds(outlined)
        pixels = _pixels(outlined)
        green = int(((pixels[..., 1] > 170) & (pixels[..., 0] < 90) & (pixels[..., 2] < 90)).sum())
        self.assertGreater(green, 500)
        self.assertGreater(outlined_bounds[1] - outlined_bounds[0], plain_bounds[1] - plain_bounds[0])
        self.assertGreater(outlined_bounds[3] - outlined_bounds[2], plain_bounds[3] - plain_bounds[2])
        # 描边不应吞掉字芯
        self.assertGreater(int(_ink(plain).sum()), 0)
        self.assertGreaterEqual(int(_ink(outlined).sum()), int(_ink(plain).sum()))

    def test_outline_corners_are_round(self):
        outlined = _render(text="国", font_size=90, color="#ff0000",
                           outline_color="#00ff00", outline_width=8)
        top, _, left, _ = _bounds(outlined)
        corner = _pixels(outlined)[top:top + 3, left:left + 3, 1]
        self.assertFalse(bool((corner > 170).all()))

    def test_outline_width_is_accurate(self):
        """描边厚度必须等于设定值（旧算法按整数偏移盖章，厚度会偏细/不匀）"""
        for stroke in (3, 6, 12):
            image = _render(text="国", font_size=120, color="#000000",
                            outline_color="#FF0000", outline_width=stroke)
            pixels = _pixels(image)
            # 精确匹配纯色：底色是 (30,30,40)，别把它误当成黑色字芯
            red = np.all(pixels == np.array([255, 0, 0]), axis=2)
            core = np.all(pixels == np.array([0, 0, 0]), axis=2)
            thickness = []
            for row in range(pixels.shape[0]):
                red_cols = np.where(red[row])[0]
                core_cols = np.where(core[row])[0]
                if len(red_cols) and len(core_cols):
                    delta = int(red_cols.max()) - int(core_cols.max())
                    if 0 < delta < 3 * stroke:
                        thickness.append(delta)
            with self.subTest(stroke=stroke):
                self.assertTrue(thickness, "没有量到描边厚度")
                median = float(np.median(thickness))
                self.assertLessEqual(abs(median - stroke), 1.0,
                                     f"设定 {stroke}px，实测中位数 {median}px")

    def test_outline_edge_has_smooth_transition(self):
        """描边外沿必须有成片的中间过渡色（= 抗锯齿渐变），而不是硬台阶"""
        image = _render(text="国", font_size=120, color="#000000",
                        outline_color="#FF0000", outline_width=10)
        pixels = _pixels(image)
        # 红(255,0,0) 与底色(30,30,40) 之间：红通道在 60..240 之间的即过渡像素
        red = pixels[..., 0]
        band = (red > 60) & (red < 240)
        self.assertGreater(int(band.sum()), 300, f"过渡带只有 {int(band.sum())} 像素")
        self.assertGreaterEqual(len(np.unique(red[band])), 20,
                                f"过渡层次太少：{len(np.unique(red[band]))}")

    def test_disk_dilation_is_symmetric_and_round(self):
        """回归：轴向分解曾漏掉正方向，导致描边只朝一个斜角扩张"""
        mask = np.zeros((160, 160), dtype=np.uint8)
        mask[80, 80] = 255
        for radius in (3, 7, 15):
            dilated = MODULE._dilate_disk(mask, radius)
            rows, cols = np.where(dilated > 0)
            width = cols.max() - cols.min() + 1
            height = rows.max() - rows.min() + 1
            with self.subTest(radius=radius):
                # 圆形：宽高相等，且直径约为 2r+1
                self.assertEqual(width, height)
                self.assertLessEqual(abs(width - (2 * radius + 1)), 2)
                # 左右、上下扩张量必须对称
                self.assertLessEqual(abs((80 - cols.min()) - (cols.max() - 80)), 1)
                self.assertLessEqual(abs((80 - rows.min()) - (rows.max() - 80)), 1)

        square = np.zeros((160, 160), dtype=np.uint8)
        square[60:100, 60:100] = 255
        dilated = MODULE._dilate_disk(square, 10)
        rows, cols = np.where(dilated > 0)
        self.assertEqual((cols.min(), cols.max()), (50, 109))
        self.assertEqual((rows.min(), rows.max()), (50, 109))
        # 圆角：膨胀块的四角必须留空
        self.assertEqual(int(dilated[50, 50]), 0)
        self.assertEqual(int(dilated[109, 109]), 0)

    def test_distance_stroke_covers_radius_and_is_soft(self):
        """描边：完全覆盖半径以内、半径外衰减、且一定包住字芯"""
        glyph = np.zeros((200, 200), dtype=np.uint8)
        glyph[80:120, 80:120] = 255          # 40x40 方块，圆心 (100, 100)
        radius = 20.0
        stroke = MODULE._stroke_from_distance(glyph, radius, softness=4.0)
        self.assertEqual(int(stroke[100, 100]), 255)              # 字芯保留
        self.assertEqual(int(stroke[100, 80 - 14]), 255)          # 半径内完全覆盖
        self.assertEqual(int(stroke[100, 80 - 30]), 0)            # 半径外为空
        # 边缘附近必须存在中间覆盖值（= 平滑过渡，不是硬台阶）
        mid = stroke[(stroke > 10) & (stroke < 245)]
        self.assertGreater(int(mid.size), 100, f"过渡像素只有 {int(mid.size)}")
        rows, cols = np.where(stroke > 127)
        self.assertLessEqual(abs((100 - cols.min()) - (cols.max() - 100)), 1)
        self.assertLessEqual(abs((100 - rows.min()) - (rows.max() - 100)), 1)

    def test_stroke_layer_picks_available_backend(self):
        glyph = np.zeros((80, 80), dtype=np.uint8)
        glyph[30:50, 30:50] = 255
        layer = MODULE._build_stroke_layer(glyph, 8.0)
        self.assertEqual(layer.shape, glyph.shape)
        rows, cols = np.where(layer > 0)
        self.assertLessEqual(abs((40 - cols.min()) - (cols.max() - 40)), 2)
        self.assertLessEqual(abs((40 - rows.min()) - (rows.max() - 40)), 2)
    def test_batch_is_processed_per_image(self):
        result = _render(_canvas(batch=3), text="国", font_size=60)
        self.assertEqual(tuple(result.shape), (3, HEIGHT, WIDTH, 3))
        for index in range(3):
            self.assertGreater(int(_ink(result, index).sum()), 50)

    def test_rgba_input_keeps_alpha_channel(self):
        image = _canvas(channels=4)
        result = _render(image, text="国", font_size=60)
        self.assertEqual(tuple(result.shape), (1, HEIGHT, WIDTH, 4))
        self.assertTrue(torch.allclose(result[..., 3], image[..., 3]))

    def test_grayscale_input_is_supported(self):
        image = torch.full((1, HEIGHT, WIDTH, 1), 0.2, dtype=torch.float32)
        result = render_text(image, "国", CJK_FONT, 60, 0, 0, 40, 40, 0, "left",
                             "#ffffff", "#000000", 0)
        self.assertEqual(tuple(result.shape), (1, HEIGHT, WIDTH, 1))

    def test_negative_coordinates_do_not_raise(self):
        result = _render(text="国", x=-5000, y=-5000, outline_width=12)
        self.assertEqual(tuple(result.shape), (1, HEIGHT, WIDTH, 3))

    def test_long_text_does_not_raise(self):
        result = _render(text="国" * 400, font_size=48, max_width=300, align="center")
        self.assertEqual(tuple(result.shape), (1, HEIGHT, WIDTH, 3))

    def test_invalid_inputs_raise_clear_errors(self):
        with self.assertRaises(TypeError):
            render_text("not a tensor", "国", CJK_FONT, 48, 0, 0, 0, 0, 0, "left",
                        "#ffffff", "#000000", 0)
        with self.assertRaises(ValueError):
            render_text(torch.zeros((HEIGHT, WIDTH, 3)), "国", CJK_FONT, 48, 0, 0, 0, 0, 0,
                        "left", "#ffffff", "#000000", 0)


class SchemaTests(unittest.TestCase):
    def test_schema_matches_requirements(self):
        _tests.skip_if_stubbed(self)
        schema = MODULE.LNTextAdder.define_schema()
        self.assertEqual(schema.node_id, "LNTextAdder")
        self.assertEqual(schema.display_name, "LN-TextAdder")
        self.assertEqual(schema.category, "LN/文本")
        ids = [item.id for item in schema.inputs]
        for expected in (
            "image", "text", "font", "font_size", "letter_spacing", "line_spacing",
            "x", "y", "max_width", "align", "color", "outline_color", "outline_width",
        ):
            self.assertIn(expected, ids)
        self.assertEqual([output.id for output in schema.outputs], ["IMAGE"])

        inputs = {item.id: item for item in schema.inputs}
        self.assertEqual(inputs["font"].options, font_names())
        self.assertIn(inputs["font"].default, inputs["font"].options)
        self.assertIn(inputs["align"].default, inputs["align"].options)
        self.assertEqual(type(inputs["color"]).__name__, "Input")

    def test_execute_returns_image_output(self):
        _tests.skip_if_stubbed(self)
        output = MODULE.LNTextAdder.execute(
            image=_canvas(), text="国", font=CJK_FONT, font_size=48,
            letter_spacing=0, line_spacing=0, x=10, y=10, max_width=0,
            align="left", color="#ffffff", outline_color="#000000", outline_width=0,
        )
        result = output[0] if not isinstance(output, torch.Tensor) else output
        self.assertEqual(tuple(result.shape), (1, HEIGHT, WIDTH, 3))



class DefaultFontDownloadTests(unittest.TestCase):
    def setUp(self):
        self._fonts_dir = MODULE.FONTS_DIR
        self._cache = dict(MODULE._FONT_CACHE)
        self._tried = MODULE._font_download_tried

    def tearDown(self):
        MODULE.FONTS_DIR = self._fonts_dir
        MODULE._FONT_CACHE.clear()
        MODULE._FONT_CACHE.update(self._cache)
        MODULE._font_download_tried = self._tried

    def test_empty_fonts_dir_downloads_default_font_once(self):
        import tempfile
        from unittest import mock

        font_bytes = open(MODULE._font_index()[MODULE._font_names()[0]], "rb").read()             if MODULE._font_names() and MODULE._font_index()[MODULE._font_names()[0]] else None
        if not font_bytes:
            self.skipTest("no bundled font available to simulate download payload")

        class _Response:
            def read(self):
                return font_bytes

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with tempfile.TemporaryDirectory() as tmp:
            MODULE.FONTS_DIR = tmp
            MODULE._FONT_CACHE.update({"names": [], "index": {}, "signature": None})
            MODULE._font_download_tried = False
            with mock.patch.object(
                MODULE.urllib.request, "urlopen", return_value=_Response()
            ) as urlopen:
                font = MODULE._load_font("PIL 内置默认字体 (无)", 32)
                MODULE._load_font("PIL 内置默认字体 (无)", 32)
            self.assertEqual(urlopen.call_count, 1)
            self.assertTrue(os.path.isfile(os.path.join(tmp, MODULE.DEFAULT_FONT_NAME)))
            self.assertGreater(font.getbbox("国")[2], 0)

    def test_download_failure_falls_back_without_retry(self):
        import tempfile
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            MODULE.FONTS_DIR = tmp
            MODULE._FONT_CACHE.update({"names": [], "index": {}, "signature": None})
            MODULE._font_download_tried = False
            with mock.patch.object(
                MODULE.urllib.request, "urlopen", side_effect=OSError("no network")
            ) as urlopen:
                font = MODULE._load_font("PIL 内置默认字体 (无)", 32)
                MODULE._load_font("PIL 内置默认字体 (无)", 32)
            self.assertEqual(urlopen.call_count, len(MODULE.DEFAULT_FONT_URLS))
            self.assertIsNotNone(font)

if __name__ == "__main__":
    unittest.main()
