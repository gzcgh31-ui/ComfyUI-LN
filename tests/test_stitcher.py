import importlib
import sys
from pathlib import Path
import types
import unittest

import torch


ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tests as _tests  # noqa: E402  （测试引导，见 tests/__init__.py）

_tests.install()

PACKAGE = "ln_nodes_stitcher_tests"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(ROOT / "nodes")]
    sys.modules[PACKAGE] = package

mask_crop = importlib.import_module(f"{PACKAGE}.mask_crop")
stitcher_module = importlib.import_module(f"{PACKAGE}.stitcher")

crop_for_inpaint = mask_crop.crop_for_inpaint
_raw_stitch = stitcher_module.stitch
read_stitcher_region = stitcher_module.read_stitcher_region
match_color = stitcher_module.match_color


def stitch(*args, **kwargs):
    """与配色无关的断言关闭色彩匹配。"""
    kwargs.setdefault("color_match_strength", 0.0)
    return _raw_stitch(*args, **kwargs)


def _image(height: int = 600, width: int = 800, value: float = 0.2) -> torch.Tensor:
    return torch.full((1, height, width, 3), float(value))


def _crop(image, mask, **overrides):
    options = dict(
        fill_holes=True,
        expand_pixels=0,
        invert=False,
        feather_pixels=0,
        hipass_threshold=0.0,
        context_factor=1.0,
        resize_to_target=False,
        target_width=512,
        target_height=512,
        align_multiple=1,
    )
    options.update(overrides)
    return crop_for_inpaint(image, mask, **options)


def _case(image, box, **crop_options):
    """在 image 上按 box=(x, y, 宽, 高) 造一次裁剪，返回 (拼接器, 裁剪图, 裁剪遮罩)。"""
    x, y, width, height = box
    mask = torch.zeros(1, *image.shape[1:3])
    mask[:, y : y + height, x : x + width] = 1.0
    return _crop(image, mask, **crop_options)


class StitcherTests(unittest.TestCase):
    def test_stitcher_carries_original_image(self):
        image = _image()
        stitcher, _, _ = _case(image, (300, 200, 200, 200))

        self.assertIn("original_image", stitcher)
        self.assertTrue(torch.equal(stitcher["original_image"], image))

    def test_stitches_without_base_image_input(self):
        """主路径：原图由拼接器带出，不用再连一次图像。"""
        image = _image()
        stitcher, cropped, _ = _case(image, (300, 200, 200, 200))
        repainted = torch.full_like(cropped, 0.85)

        out = stitch(repainted, stitcher=stitcher)

        self.assertEqual(tuple(out.shape), (1, 600, 800, 3))
        self.assertAlmostEqual(float(out[0, 300, 400, 0]), 0.85, places=4)
        self.assertTrue(torch.equal(out[0, 10, 10], image[0, 10, 10]))

    def test_background_replaces_original(self):
        image = _image()
        stitcher, cropped, _ = _case(image, (300, 200, 200, 200))
        background = _image(value=0.9)
        repainted = torch.full_like(cropped, 0.85)

        out = stitch(repainted, stitcher=stitcher, background_image=background)

        self.assertAlmostEqual(float(out[0, 550, 750, 0]), 0.9, places=4)
        self.assertAlmostEqual(float(out[0, 300, 400, 0]), 0.85, places=4)

    def test_background_is_resized_to_original(self):
        image = _image()
        stitcher, cropped, _ = _case(image, (300, 200, 200, 200))
        background = _image(300, 400, value=0.9)
        repainted = torch.full_like(cropped, 0.85)

        out = stitch(repainted, stitcher=stitcher, background_image=background)

        self.assertEqual(tuple(out.shape), (1, 600, 800, 3))
        self.assertAlmostEqual(float(out[0, 550, 750, 0]), 0.9, places=4)

    def test_bbox_mode_uses_stored_original_image_coordinates(self):
        base = _image()
        stitcher, _, _ = _case(base, (200, 150, 120, 100))
        patch = torch.full((1, 100, 120, 3), 0.8)

        out = stitch(patch, stitcher=stitcher, blend_mode="边界框")

        self.assertAlmostEqual(float(out[0, 200, 250, 0]), 0.8, places=4)
        self.assertAlmostEqual(float(out[0, 50, 50, 0]), 0.2, places=4)

    def test_bbox_position_is_independent_of_crop_scale(self):
        base = _image()
        stitcher, _, _ = _case(base, (300, 200, 100, 100), context_factor=1.5, resize_to_target=True, target_width=400, target_height=400)
        patch = torch.full((1, 50, 50, 3), 0.85)

        out = stitch(patch, stitcher=stitcher)

        self.assertAlmostEqual(float(out[0, 210, 310, 0]), 0.85, places=4)
        # 裁剪块内、遮罩左上角之前的位置不该被贴
        self.assertAlmostEqual(float(out[0, 180, 290, 0]), 0.2, places=4)

    def test_without_stitcher_raises(self):
        patch = torch.full((1, 100, 100, 3), 0.8)

        with self.assertRaises(ValueError):
            stitch(patch)

    def test_mask_override_applies_in_bbox_mode(self):
        base = _image()
        stitcher, cropped, _ = _case(base, (300, 200, 200, 200))
        repainted = torch.full_like(cropped, 0.85)
        overlay = torch.zeros(1, 100, 100)
        overlay[:, :50, :] = 1.0

        out = stitch(repainted, stitcher=stitcher, blend_mode="边界框", mask=overlay)

        self.assertAlmostEqual(float(out[0, 250, 450, 0]), 0.85, places=4)
        self.assertTrue(torch.equal(out[0, 380, 450], base[0, 380, 450]))

    def test_only_mask_area_is_replaced(self):
        base = _image()
        stitcher, cropped, _ = _case(base, (300, 200, 100, 100))
        patch = torch.full_like(cropped, 0.9)
        overlay = torch.zeros(1, 100, 100)
        overlay[:, :50, :] = 1.0

        out = stitch(patch, stitcher=stitcher, mask=overlay)

        self.assertAlmostEqual(float(out[0, 220, 340, 0]), 0.9, places=5)
        self.assertAlmostEqual(float(out[0, 280, 340, 0]), 0.2, places=5)

    def test_mask_overrides_stitcher_mask(self):
        image = _image()
        stitcher, cropped, _ = _case(image, (300, 200, 200, 200))
        repainted = torch.full_like(cropped, 0.85)
        overlay = torch.zeros(1, *cropped.shape[1:3])
        overlay[:, : cropped.shape[1] // 2, :] = 1.0

        out = stitch(repainted, stitcher=stitcher, mask=overlay)

        self.assertAlmostEqual(float(out[0, 250, 400, 0]), 0.85, places=4)
        self.assertTrue(torch.equal(out[0, 380, 400], image[0, 380, 400]))

    def test_region_outside_image_raises(self):
        base = _image()
        stitcher, cropped, _ = _case(base, (0, 0, 100, 100))
        patch = torch.full_like(cropped, 0.9)

        stitcher["crop_x"] = 2000
        with self.assertRaises(ValueError):
            stitch(patch, stitcher=stitcher)

    def test_partially_outside_region_is_clipped(self):
        base = _image()
        stitcher, cropped, _ = _case(base, (0, 0, 100, 100))
        patch = torch.full_like(cropped, 0.9)

        stitcher["crop_x"] = -50
        stitcher["crop_y"] = -50
        out = stitch(patch, stitcher=stitcher)

        self.assertEqual(tuple(out.shape), (1, 600, 800, 3))
        self.assertAlmostEqual(float(out[0, 10, 10, 0]), 0.9, places=5)
        self.assertAlmostEqual(float(out[0, 100, 100, 0]), 0.2, places=5)

    def test_color_match_pulls_back_drift(self):
        base = _image(value=0.5)
        stitcher, cropped, _ = _case(base, (50, 50, 100, 100), context_factor=1.5)
        patch = torch.full_like(cropped, 0.4)

        without = stitch(patch, stitcher=stitcher, color_match_strength=0.0)
        with_match = stitch(patch, stitcher=stitcher, color_match_strength=1.0)

        self.assertAlmostEqual(float(without[0, 100, 100, 0]), 0.4, places=3)
        self.assertAlmostEqual(float(with_match[0, 100, 100, 0]), 0.5, delta=0.02)

    def test_color_match_keeps_real_edits(self):
        base = _image(value=0.5)
        stitcher, cropped, _ = _case(base, (50, 50, 100, 100), context_factor=1.5)
        patch = torch.full_like(cropped, 0.45)
        patch[:, 65:85, 65:85, :] = 0.9

        out = stitch(patch, stitcher=stitcher, color_match_strength=1.0)

        self.assertGreater(float(out[0, 100, 100, 0]), 0.85)
        self.assertAlmostEqual(float(out[0, 70, 70, 0]), 0.5, delta=0.03)

    def test_match_color_ignores_big_differences(self):
        source = torch.full((64, 64, 3), 0.1)
        reference = torch.full((64, 64, 3), 0.9)

        corrected = match_color(source, reference, 1.0, torch.ones(64, 64))

        self.assertTrue(torch.allclose(corrected, source, atol=1e-6))

    def test_roundtrip_keeps_outside_pixels(self):
        image = _image()
        stitcher, cropped, _ = _case(
            image,
            (300, 200, 200, 200),
            expand_pixels=16,
            context_factor=1.2,
            resize_to_target=True,
            target_width=256,
            target_height=256,
            align_multiple=32,
        )
        repainted = torch.full_like(cropped, 0.85)
        out = stitch(repainted, stitcher=stitcher)

        self.assertEqual(tuple(out.shape), (1, 600, 800, 3))
        self.assertAlmostEqual(float(out[0, 300, 400, 0]), 0.85, places=4)
        self.assertTrue(torch.equal(out[0, 10, 10], image[0, 10, 10]))
        self.assertTrue(torch.equal(out[0, 590, 790], image[0, 590, 790]))

    def test_reads_third_party_stitcher(self):
        third_party = {
            "canvas_to_orig_x": [10],
            "canvas_to_orig_y": [20],
            "cropped_to_canvas_x": [110],
            "cropped_to_canvas_y": [220],
            "cropped_to_canvas_w": [300],
            "cropped_to_canvas_h": [400],
        }

        self.assertEqual(read_stitcher_region(third_party), (100, 200, 300, 400))

    def test_third_party_stitcher_needs_background(self):
        third_party = {
            "cropped_to_canvas_x": [0],
            "cropped_to_canvas_y": [0],
            "cropped_to_canvas_w": [100],
            "cropped_to_canvas_h": [100],
        }
        patch = torch.full((1, 100, 100, 3), 0.8)

        with self.assertRaises(ValueError):
            stitch(patch, stitcher=third_party)

        out = stitch(patch, stitcher=third_party, background_image=_image())
        self.assertAlmostEqual(float(out[0, 50, 50, 0]), 0.8, places=4)

    def test_rejects_bad_stitcher(self):
        patch = torch.full((1, 100, 100, 3), 0.8)
        with self.assertRaises(TypeError):
            read_stitcher_region("not a stitcher")
        with self.assertRaises(ValueError):
            read_stitcher_region({"crop_x": 0, "crop_y": 0, "crop_width": 0, "crop_height": 0})
        with self.assertRaises(ValueError):
            stitch(patch, stitcher={"crop_x": 0, "crop_y": 0, "crop_width": 0, "crop_height": 0})

    def test_rgba_patch_onto_rgb_base(self):
        """Qwen 等编辑模型输出 RGBA：alpha=0 的地方应保留底图，而不是贴成黑块。"""
        base = _image(value=0.3)
        stitcher, cropped, _ = _case(base, (100, 100, 100, 100))
        patch = torch.zeros((1, *cropped.shape[1:3], 4))
        patch[..., 0] = 0.9
        patch[..., 1] = 0.2
        patch[..., 2] = 0.2
        patch[..., 3] = 1.0
        patch[:, : cropped.shape[1] // 2, :, 3] = 0.0

        out = stitch(patch, stitcher=stitcher)

        self.assertEqual(out.shape[-1], 3)
        self.assertAlmostEqual(float(out[0, 180, 150, 0]), 0.9, places=4)
        self.assertAlmostEqual(float(out[0, 130, 150, 0]), 0.3, places=4)

    def test_rgba_patch_with_color_match(self):
        base = _image(value=0.5)
        stitcher, cropped, _ = _case(base, (50, 50, 100, 100), context_factor=1.5)
        patch = torch.full((1, *cropped.shape[1:3], 4), 0.4)
        patch[..., 3] = 1.0

        out = stitch(patch, stitcher=stitcher, color_match_strength=1.0)

        self.assertEqual(out.shape[-1], 3)
        self.assertAlmostEqual(float(out[0, 100, 100, 0]), 0.5, delta=0.02)

    def test_rgb_patch_onto_rgba_base(self):
        base = torch.cat([_image(value=0.3), torch.ones(1, 600, 800, 1)], dim=-1)
        stitcher, cropped, _ = _case(base, (100, 100, 100, 100))
        patch = torch.full_like(cropped[..., :3], 0.85)

        out = stitch(patch, stitcher=stitcher)

        self.assertEqual(out.shape[-1], 4)
        self.assertAlmostEqual(float(out[0, 150, 150, 0]), 0.85, places=4)

    def test_default_color_match_is_disabled(self):
        _tests.skip_if_stubbed(self)
        schema = stitcher_module.LNStitcher.define_schema()
        strength = next(item for item in schema.inputs if item.id == "color_match_strength")
        self.assertAlmostEqual(float(strength.default), 0.0)

    def test_schema_has_no_redundant_position_inputs(self):
        _tests.skip_if_stubbed(self)
        schema = stitcher_module.LNStitcher.define_schema()
        inputs = {item.id: item for item in schema.inputs}
        self.assertNotIn("bbox", inputs)
        self.assertNotIn("mask_space", inputs)
        self.assertEqual(inputs["feather_pixels"].display_name, "遮罩羽化像素")
        self.assertEqual(inputs["color_match_strength"].display_name, "色彩匹配强度")

    def test_color_match_skips_when_no_unchanged_context_exists(self):
        info, cropped, _ = _case(_image(64, 64, 0.5), (10, 10, 32, 32))
        patch = torch.full_like(cropped, 0.6)
        out = stitch(patch, stitcher=info, color_match_strength=1.0)
        self.assertAlmostEqual(float(out[0, 20, 20, 0]), 0.6, places=5)

    def test_bbox_color_match_uses_original_mask_for_sampling(self):
        info, cropped, _ = _case(_image(64, 64, 0.5), (20, 20, 20, 20), context_factor=2)
        patch = torch.full_like(cropped, 0.4)
        patch[:, 10:30, 10:30] = 0.7
        out = stitch(patch, stitcher=info, blend_mode="边界框", color_match_strength=1)
        self.assertAlmostEqual(float(out[0, 15, 15, 0]), 0.5, delta=0.01)
        self.assertAlmostEqual(float(out[0, 25, 25, 0]), 0.8, delta=0.01)

    def test_color_match_excludes_transparent_context(self):
        info, cropped, _ = _case(_image(64, 64, 0.5), (20, 20, 20, 20), context_factor=2)
        patch = torch.full((*cropped.shape[:3], 4), 0.4)
        patch[..., 3] = 0
        patch[:, 10:30, 10:30, 3] = 1
        out = stitch(patch, stitcher=info, color_match_strength=1)
        self.assertAlmostEqual(float(out[0, 25, 25, 0]), 0.4, places=5)

    def test_color_match_skips_missing_reference_mask(self):
        info, cropped, _ = _case(_image(64, 64, 0.5), (20, 20, 20, 20), context_factor=2)
        del info["crop_mask"]
        del info["cropped_mask_for_blend"]
        out = stitch(torch.full_like(cropped, 0.6), stitcher=info, color_match_strength=1)
        self.assertAlmostEqual(float(out[0, 25, 25, 0]), 0.6, places=5)

    def test_outpaint_color_match_ignores_gray_fill(self):
        base = _image(64, 96, 0.3)
        base[:, :, 72:] = 0.5
        mask = torch.zeros(1, 64, 96)
        mask[:, :, 72:] = 1
        info, cropped, _ = _crop(base, mask, expand_pixels=8, context_factor=2)
        patch = torch.full_like(cropped, 0.25)
        patch[:, :, 72 - info["crop_x"] :] = 0.6
        out = stitch(patch, stitcher=info, color_match_strength=1)
        self.assertAlmostEqual(float(out[0, 32, 80, 0]), 0.65, delta=0.01)

    def test_color_match_partial_strength(self):
        info, cropped, _ = _case(_image(64, 64, 0.5), (20, 20, 20, 20), context_factor=2)
        out = stitch(torch.full_like(cropped, 0.4), stitcher=info, color_match_strength=0.5)
        self.assertAlmostEqual(float(out[0, 25, 25, 0]), 0.45, delta=0.01)

    def test_color_match_corrects_channel_gain_and_offset_from_context(self):
        ramp = torch.linspace(0.2, 0.7, 96).expand(96, 96)
        base = torch.stack([ramp, ramp.flip(0), ramp.flip(1)], dim=-1)[None]
        info, cropped, _ = _case(base, (32, 32, 32, 32), context_factor=2)
        gain = torch.tensor([0.95, 1.05, 0.9])
        offset = torch.tensor([0.02, -0.01, 0.03])
        patch = cropped * gain + offset
        out = stitch(patch, stitcher=info, color_match_strength=1)
        self.assertTrue(torch.allclose(out, base, atol=0.003))

    def test_mask_override_cannot_turn_repainted_area_into_color_reference(self):
        info, cropped, _ = _case(_image(64, 64, 0.5), (20, 20, 20, 20), context_factor=2)
        patch = torch.full_like(cropped, 0.4)
        patch[:, 10:30, 10:30] = 0.6
        override = torch.zeros(1, 40, 40)
        out = stitch(patch, stitcher=info, mask=override, color_match_strength=1)
        self.assertTrue(torch.equal(out, info["original_image"]))

    def test_unmodified_crop_roundtrip_is_exact_with_padding(self):
        image = torch.linspace(0, 1, 63 * 65 * 3).reshape(1, 63, 65, 3)
        mask = torch.zeros(1, 63, 65)
        mask[:, :19, :17] = 0.6
        info, cropped, _ = _crop(image, mask, context_factor=1.2, align_multiple=32)
        for mode in ("遮罩", "边界框"):
            with self.subTest(mode=mode):
                out = _raw_stitch(cropped, stitcher=info, blend_mode=mode)
                self.assertTrue(torch.allclose(out, image, atol=1e-7))

    def test_resized_crop_mask_cannot_be_confused_with_full_image(self):
        base = _image(64, 64)
        info, cropped, cropped_mask = _case(base, (20, 20, 20, 20), context_factor=2.0, resize_to_target=True, target_width=64, target_height=64)
        patch = torch.full_like(cropped, 0.9)
        out = stitch(patch, stitcher=info)
        self.assertTrue(torch.equal(out[:, :20], base[:, :20]))
        self.assertAlmostEqual(float(out[0, 25, 25, 0]), 0.9, places=5)
        out = stitch(patch, stitcher=info, mask=cropped_mask)
        self.assertAlmostEqual(float(out[0, 25, 17, 0]), 0.2, places=5)

    def test_override_always_uses_crop_coordinates_when_sizes_coincide(self):
        base = _image(64, 64)
        info, cropped, _ = _case(base, (20, 20, 20, 20), context_factor=2.0, resize_to_target=True, target_width=64, target_height=64)
        mask = torch.zeros(1, 64, 64)
        mask[:, :32, :32] = 1
        out = stitch(torch.full_like(cropped, 0.9), stitcher=info, mask=mask)
        self.assertAlmostEqual(float(out[0, 22, 22, 0]), 0.9, places=5)
        self.assertAlmostEqual(float(out[0, 32, 32, 0]), 0.2, places=5)

    def test_single_repair_preserves_each_original_mask(self):
        base = _image(64, 64).repeat(2, 1, 1, 1)
        masks = torch.zeros(2, 64, 64)
        masks[0, 10:20, 10:20] = 1
        masks[1, 10:20, 40:50] = 1
        info, cropped, _ = _crop(base, masks)
        out = stitch(torch.full_like(cropped[:1], 0.9), stitcher=info)
        self.assertAlmostEqual(float(out[0, 15, 15, 0]), 0.9, places=5)
        self.assertAlmostEqual(float(out[1, 15, 15, 0]), 0.2, places=5)
        self.assertAlmostEqual(float(out[1, 15, 45, 0]), 0.9, places=5)

    def test_bbox_mode_replaces_the_entire_crop_without_an_extra_input(self):
        base = _image(64, 64)
        info, cropped, _ = _case(base, (20, 20, 20, 20), context_factor=2.0)
        patch = torch.full_like(cropped, 0.9)
        masked = stitch(patch, stitcher=info)
        boxed = stitch(patch, stitcher=info, blend_mode="边界框")
        self.assertAlmostEqual(float(masked[0, 15, 15, 0]), 0.2, places=5)
        self.assertAlmostEqual(float(boxed[0, 15, 15, 0]), 0.9, places=5)
        self.assertTrue(torch.equal(boxed[:, :10], base[:, :10]))

    def test_feather_softens_tight_crop_edges_in_both_modes(self):
        base = _image(64, 64)
        info, cropped, _ = _case(base, (20, 20, 24, 24))
        for mode in ("遮罩", "边界框"):
            with self.subTest(mode=mode):
                out = stitch(torch.full_like(cropped, 0.9), stitcher=info, blend_mode=mode, feather_pixels=4)
                self.assertTrue(torch.equal(out[0, 32, 20], base[0, 32, 20]))
                self.assertGreater(float(out[0, 32, 21, 0]), 0.2)
                self.assertLess(float(out[0, 32, 21, 0]), 0.5)
                self.assertAlmostEqual(float(out[0, 32, 32, 0]), 0.9, places=5)
                self.assertTrue(torch.equal(out[:, :, :20], base[:, :, :20]))

    def test_feather_does_not_fade_at_original_image_edges(self):
        base = _image(20, 20)
        info, cropped, _ = _crop(base, torch.ones(1, 20, 20), align_multiple=32)
        out = stitch(torch.full_like(cropped, 0.9), stitcher=info, blend_mode="边界框", feather_pixels=8)
        self.assertTrue(torch.allclose(out, torch.full_like(base, 0.9)))

    def test_feather_never_changes_pixels_outside_override(self):
        base = _image(64, 64)
        info, cropped, _ = _case(base, (10, 10, 40, 40))
        mask = torch.zeros(1, 40, 40)
        mask[:, 10:30, 10:30] = 1
        out = stitch(torch.full_like(cropped, 0.9), stitcher=info, mask=mask, feather_pixels=4)
        self.assertTrue(torch.equal(out[:, :20], base[:, :20]))
        self.assertTrue(torch.equal(out[:, :, :20], base[:, :, :20]))
        self.assertTrue(torch.equal(out[:, 40:], base[:, 40:]))
        self.assertAlmostEqual(float(out[0, 25, 25, 0]), 0.9, places=5)

    def test_zero_feather_preserves_supplied_soft_mask(self):
        base = _image(32, 32, 0)
        info, cropped, _ = _case(base, (8, 8, 16, 16))
        mask = torch.linspace(0, 1, 16).expand(1, 16, 16)
        out = stitch(torch.ones_like(cropped), stitcher=info, mask=mask, feather_pixels=0)
        self.assertTrue(torch.equal(out[0, 8:24, 8:24, 0], mask[0]))

    def test_outpaint_feather_preserves_generated_area(self):
        base = _image(1067, 702, 0.2)
        base[:, :, 600:] = 0.5
        mask = torch.zeros(1, 1067, 702)
        mask[:, :, 600:] = 1
        info, cropped, _ = _crop(base, mask, expand_pixels=20, feather_pixels=20, hipass_threshold=1, context_factor=2, align_multiple=32)
        out = stitch(torch.full_like(cropped, 0.9), stitcher=info, feather_pixels=20)
        self.assertTrue(torch.allclose(out[:, :, 600:], torch.full_like(out[:, :, 600:], 0.9)))
        self.assertTrue(torch.equal(out[:, :, :580], base[:, :, :580]))
        self.assertGreater(float(out[0, 500, 590, 0]), 0.2)
        self.assertLess(float(out[0, 500, 590, 0]), 0.9)

    def test_transparent_rgba_patch_preserves_rgba_background(self):
        base = torch.cat([_image(64, 64, 0.3), torch.ones(1, 64, 64, 1)], dim=-1)
        info, cropped, _ = _case(base, (10, 10, 20, 20))
        patch = torch.zeros_like(cropped)
        patch[..., 0] = 0.9
        out = stitch(patch, stitcher=info)
        self.assertTrue(torch.equal(out, base))

    def test_rgba_patch_composites_with_background_alpha(self):
        base = torch.cat([_image(64, 64, 0.2), torch.full((1, 64, 64, 1), 0.5)], dim=-1)
        info, cropped, _ = _case(base, (10, 10, 20, 20))
        patch = torch.full_like(cropped, 0.8)
        patch[..., 3] = 0.5
        out = stitch(patch, stitcher=info)
        self.assertAlmostEqual(float(out[0, 15, 15, 3]), 0.75, places=5)
        self.assertAlmostEqual(float(out[0, 15, 15, 0]), 0.6, places=5)

    def test_default_stitch_preserves_deliberate_color_change(self):
        info, cropped, _ = _case(_image(64, 64, 0.5), (10, 10, 32, 32))
        out = _raw_stitch(torch.full_like(cropped, 0.6), stitcher=info)
        self.assertAlmostEqual(float(out[0, 20, 20, 0]), 0.6, places=5)

    def test_rgba_resize_does_not_create_dark_fringes(self):
        base = _image(32, 32, 1.0)
        info, _, _ = _case(base, (8, 8, 16, 16))
        patch = torch.zeros(1, 2, 2, 4)
        patch[:, :, 0, 0] = 1
        patch[:, :, 0, 3] = 1
        out = stitch(patch, stitcher=info)
        self.assertTrue(torch.allclose(out[0, 8:24, 8:24, 0], torch.ones(16, 16)))

    def test_grayscale_patch_onto_transparent_base_is_opaque(self):
        base = torch.zeros(1, 32, 32, 4)
        info, _, _ = _case(base, (8, 8, 16, 16))
        out = stitch(torch.full((1, 16, 16, 1), 0.7), stitcher=info)
        self.assertTrue(torch.allclose(out[0, 10, 10], torch.tensor([0.7, 0.7, 0.7, 1.0])))

    def test_third_party_batches_keep_their_positions_and_canvases(self):
        third_party = {
            "canvas_to_orig_x": [4, 4], "canvas_to_orig_y": [4, 4],
            "canvas_to_orig_w": [64, 64], "canvas_to_orig_h": [64, 64],
            "canvas_image": [_image(72, 72, 0.2), _image(72, 72, 0.3)],
            "cropped_to_canvas_x": [14, 44], "cropped_to_canvas_y": [14, 44],
            "cropped_to_canvas_w": [10, 10], "cropped_to_canvas_h": [10, 10],
            "cropped_mask_for_blend": [torch.ones(1, 10, 10), torch.ones(1, 10, 10)],
        }
        out = stitch(torch.full((1, 10, 10, 3), 0.9), stitcher=third_party)
        self.assertEqual(tuple(out.shape), (2, 64, 64, 3))
        self.assertAlmostEqual(float(out[0, 15, 15, 0]), 0.9, places=5)
        self.assertAlmostEqual(float(out[1, 15, 15, 0]), 0.3, places=5)
        self.assertAlmostEqual(float(out[1, 45, 45, 0]), 0.9, places=5)

    def test_third_party_batch_canvas_tensor_does_not_double_batch(self):
        third_party = {
            "canvas_to_orig_x": [4, 4], "canvas_to_orig_y": [4, 4],
            "canvas_to_orig_w": [64, 64], "canvas_to_orig_h": [64, 64],
            "canvas_image": torch.cat([_image(72, 72, 0.2), _image(72, 72, 0.3)], dim=0),
            "cropped_to_canvas_x": [14, 44], "cropped_to_canvas_y": [14, 44],
            "cropped_to_canvas_w": [10, 10], "cropped_to_canvas_h": [10, 10],
            "cropped_mask_for_blend": torch.ones(2, 10, 10),
        }
        out = stitch(torch.full((1, 10, 10, 3), 0.9), stitcher=third_party)
        self.assertEqual(tuple(out.shape), (2, 64, 64, 3))
        self.assertAlmostEqual(float(out[0, 15, 15, 0]), 0.9, places=5)
        self.assertAlmostEqual(float(out[1, 15, 15, 0]), 0.3, places=5)
        self.assertAlmostEqual(float(out[1, 45, 45, 0]), 0.9, places=5)

    def test_read_stitcher_mask_keeps_every_list_frame(self):
        first = torch.zeros(1, 4, 4)
        second = torch.ones(1, 4, 4)
        mask = stitcher_module.read_stitcher_mask({"crop_mask": [first, second]})
        self.assertEqual(tuple(mask.shape), (2, 4, 4))
        self.assertTrue(torch.equal(mask[0], first[0]))
        self.assertTrue(torch.equal(mask[1], second[0]))

    def test_rgba_patch_onto_grayscale_base_keeps_transparent_area(self):
        base = torch.full((1, 64, 64, 1), 0.25)
        info, cropped, _ = _case(base, (10, 10, 20, 20))
        patch = torch.zeros((1, *cropped.shape[1:3], 4))
        patch[..., 0] = 1.0
        patch[..., 1] = 0.0
        patch[..., 2] = 0.0
        patch[..., 3] = 0.0
        out = stitch(patch, stitcher=info)
        self.assertEqual(out.shape[-1], 1)
        self.assertAlmostEqual(float(out[0, 20, 20, 0]), 0.25, places=5)

        patch[..., 3] = 1.0
        out = stitch(patch, stitcher=info)
        self.assertAlmostEqual(float(out[0, 20, 20, 0]), 0.299, places=4)

    def test_rgb_patch_onto_grayscale_base_uses_luminance(self):
        base = torch.full((1, 64, 64, 1), 0.0)
        info, cropped, _ = _case(base, (10, 10, 20, 20))
        patch = torch.zeros((1, *cropped.shape[1:3], 3))
        patch[..., 1] = 1.0
        out = stitch(patch, stitcher=info)
        self.assertAlmostEqual(float(out[0, 20, 20, 0]), 0.587, places=4)

    def test_unknown_blend_mode_is_rejected(self):
        info, cropped, _ = _case(_image(64, 64), (10, 10, 20, 20))
        with self.assertRaisesRegex(ValueError, "拼接方式"):
            stitch(torch.full_like(cropped, 0.9), stitcher=info, blend_mode="bogus")

    def test_background_resized_to_canvas_to_orig_size_without_original(self):
        third_party = {
            "canvas_to_orig_x": [0], "canvas_to_orig_y": [0],
            "canvas_to_orig_w": [64], "canvas_to_orig_h": [64],
            "cropped_to_canvas_x": [10], "cropped_to_canvas_y": [10],
            "cropped_to_canvas_w": [20], "cropped_to_canvas_h": [20],
        }
        background = _image(32, 32, 0.4)
        resolved = stitcher_module.resolve_base_image(third_party, background)
        self.assertEqual(tuple(resolved.shape), (1, 64, 64, 3))

        out = stitch(
            torch.full((1, 20, 20, 3), 0.9),
            stitcher=third_party,
            background_image=background,
            blend_mode="边界框",
        )
        self.assertEqual(tuple(out.shape), (1, 64, 64, 3))
        self.assertAlmostEqual(float(out[0, 20, 20, 0]), 0.9, places=4)
        self.assertAlmostEqual(float(out[0, 0, 0, 0]), 0.4, places=4)

    def test_bbox_mode_uses_padded_region_without_an_extra_input(self):
        base = _image(64, 64)
        info, cropped, _ = _case(base, (0, 0, 13, 11), context_factor=1.2, align_multiple=32)
        out = stitch(torch.full_like(cropped, 0.9), stitcher=info, blend_mode="边界框")
        self.assertAlmostEqual(float(out[0, 0, 0, 0]), 0.9, places=5)
        self.assertTrue(torch.equal(out[:, 50:], base[:, 50:]))

    def test_batch_mismatch_is_broadcast(self):
        base = _image()
        stitcher, cropped, _ = _case(base, (0, 0, 100, 100))
        patch = torch.full_like(cropped, 0.9).repeat(3, 1, 1, 1)

        out = stitch(patch, stitcher=stitcher)

        self.assertEqual(out.shape[0], 3)

    def test_absurd_region_size_raises_value_error(self):
        # 第三方拼接器的异常区域尺寸必须在分配前被拦下，而不是触发内存分配失败
        base = _image(64, 64)
        bad = {
            "cropped_to_canvas_x": [0],
            "cropped_to_canvas_y": [0],
            "cropped_to_canvas_w": [10**9],
            "cropped_to_canvas_h": [10**9],
            "canvas_to_orig_x": [0],
            "canvas_to_orig_y": [0],
            "canvas_to_orig_w": [64],
            "canvas_to_orig_h": [64],
            "canvas_image": [base],
            "cropped_mask_for_blend": [torch.ones(1, 64, 64)],
        }
        with self.assertRaisesRegex(ValueError, "裁剪区域尺寸"):
            stitch(torch.ones(1, 64, 64, 3), stitcher=bad)


if __name__ == "__main__":
    unittest.main()
