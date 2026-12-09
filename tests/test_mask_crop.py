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

# 按包加载单个节点模块，避免执行 nodes/__init__.py 里的全部节点
PACKAGE = "ln_nodes_mask_crop_tests"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(ROOT / "nodes")]
    sys.modules[PACKAGE] = package

mask_crop = importlib.import_module(f"{PACKAGE}.mask_crop")

crop_for_inpaint = mask_crop.crop_for_inpaint
_dilate_mask = mask_crop._dilate_mask
_fill_holes = mask_crop._fill_holes
_align_size = mask_crop._align_size


def _image(height: int = 600, width: int = 800, value: float = 0.2) -> torch.Tensor:
    image = torch.zeros(1, height, width, 3)
    image[..., 0] = value
    return image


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


class MaskCropTests(unittest.TestCase):
    def test_crops_to_mask_region(self):
        image = _image()
        mask = torch.zeros(1, 600, 800)
        mask[:, 200:400, 300:500] = 1.0

        stitcher, cropped, cropped_mask = _crop(image, mask)

        self.assertEqual(tuple(cropped.shape), (1, 200, 200, 3))
        self.assertEqual(tuple(cropped_mask.shape), (1, 200, 200))
        self.assertEqual(
            (stitcher["crop_x"], stitcher["crop_y"], stitcher["crop_width"], stitcher["crop_height"]),
            (300, 200, 200, 200),
        )
        self.assertAlmostEqual(float(cropped_mask.mean()), 1.0, places=5)

    def test_resizes_mask_to_image_size(self):
        """遮罩与图像尺寸不同时必须自动缩放，否则裁剪框会错位。"""
        image = _image()
        mask = torch.zeros(1, 300, 400)
        mask[:, 100:200, 150:250] = 1.0

        stitcher, _, _ = _crop(image, mask)

        self.assertAlmostEqual(stitcher["crop_x"], 300, delta=2)
        self.assertAlmostEqual(stitcher["crop_y"], 200, delta=2)
        self.assertAlmostEqual(stitcher["crop_width"], 200, delta=2)
        self.assertAlmostEqual(stitcher["crop_height"], 200, delta=2)

    def test_empty_mask_falls_back_to_full_image(self):
        image = _image()
        mask = torch.zeros(1, 600, 800)

        stitcher, cropped, _ = _crop(image, mask)

        self.assertEqual(
            (stitcher["crop_x"], stitcher["crop_y"], stitcher["crop_width"], stitcher["crop_height"]),
            (0, 0, 800, 600),
        )
        self.assertEqual(tuple(cropped.shape), (1, 600, 800, 3))

    def test_expand_pixels_is_real_pixels(self):
        mask = torch.zeros(1, 200, 200)
        mask[:, 90:110, 90:110] = 1.0

        expanded = _dilate_mask(mask, 10)
        rows, columns = torch.where(expanded[0] > 0.0)

        self.assertEqual(int(columns.min()), 80)
        self.assertEqual(int(columns.max()), 119)
        self.assertEqual(int(rows.min()), 80)
        self.assertEqual(int(rows.max()), 119)

    def test_fill_holes_keeps_soft_edge(self):
        mask = torch.zeros(1, 100, 100)
        mask[:, 20:80, 20:80] = 1.0
        mask[:, 45:55, 45:55] = 0.0
        mask[:, 18:20, 20:80] = 0.5

        filled = _fill_holes(mask)

        self.assertAlmostEqual(float(filled[0, 50, 50]), 1.0, places=5)
        self.assertAlmostEqual(float(filled[0, 19, 50]), 0.5, places=5)

    def test_align_size_rounds_up(self):
        self.assertEqual(_align_size(500, 32), 512)
        self.assertEqual(_align_size(512, 32), 512)
        self.assertEqual(_align_size(4, 32), 32)
        self.assertEqual(_align_size(500, 1), 500)

    def test_context_grow_is_clipped_to_image(self):
        """上下文扩展被画面边界截断：贴边时只往有空间的一侧扩，不补假像素。"""
        image = _image()
        mask = torch.zeros(1, 600, 800)
        mask[:, 0:60, 0:60] = 1.0

        stitcher, cropped, cropped_mask = _crop(image, mask, context_factor=1.5)

        # 60 → 每边 15，左上被截断 → (0, 0, 75, 75)
        self.assertEqual(
            (stitcher["crop_x"], stitcher["crop_y"], stitcher["crop_width"], stitcher["crop_height"]),
            (0, 0, 75, 75),
        )
        self.assertEqual(tuple(cropped.shape[:3]), (1, 75, 75))
        self.assertAlmostEqual(float(cropped_mask.mean()), 0.64, delta=0.02)

    def test_target_size_is_aligned(self):
        image = _image()
        mask = torch.zeros(1, 600, 800)
        mask[:, 200:400, 300:500] = 1.0

        stitcher, cropped, cropped_mask = _crop(
            image,
            mask,
            resize_to_target=True,
            target_width=500,
            target_height=500,
            align_multiple=32,
        )

        self.assertEqual(tuple(cropped.shape[:3]), (1, 512, 512))
        self.assertEqual(tuple(cropped_mask.shape), (1, 512, 512))
        self.assertEqual((stitcher["target_width"], stitcher["target_height"]), (512, 512))

    def test_stitcher_keeps_inpaint_crop_keys(self):
        image = _image()
        mask = torch.zeros(1, 600, 800)
        mask[:, 200:400, 300:500] = 1.0

        stitcher, _, _ = _crop(image, mask)

        for key in (
            "canvas_to_orig_x",
            "canvas_to_orig_y",
            "canvas_to_orig_w",
            "canvas_to_orig_h",
            "cropped_to_canvas_x",
            "cropped_to_canvas_y",
            "cropped_to_canvas_w",
            "cropped_to_canvas_h",
            "cropped_mask_for_blend",
        ):
            self.assertIn(key, stitcher)
        self.assertIsInstance(stitcher["canvas_to_orig_w"], list)
        self.assertIsInstance(stitcher["cropped_mask_for_blend"], list)
        self.assertIsInstance(stitcher["cropped_mask_for_blend"][0], torch.Tensor)

    def test_batch_shares_one_region(self):
        image = _image()
        image = image.repeat(2, 1, 1, 1)
        mask = torch.zeros(2, 600, 800)
        mask[0, 100:200, 100:200] = 1.0
        mask[1, 300:500, 400:600] = 1.0

        stitcher, cropped, cropped_mask = _crop(image, mask)

        self.assertEqual(
            (stitcher["crop_x"], stitcher["crop_y"], stitcher["crop_width"], stitcher["crop_height"]),
            (100, 100, 500, 400),
        )
        self.assertEqual(cropped.shape[0], 2)
        self.assertEqual(cropped_mask.shape[0], 2)

    def test_full_coverage_context_grow_is_noop(self):
        """遮罩已经覆盖整幅画面时，扩展量被边界全部截断，输出仍是原尺寸。"""
        image = _image()
        mask = torch.ones(1, 600, 800)

        stitcher, cropped, _ = _crop(image, mask, context_factor=2.0, align_multiple=1)

        self.assertEqual(
            (stitcher["crop_x"], stitcher["crop_y"], stitcher["crop_width"], stitcher["crop_height"]),
            (0, 0, 800, 600),
        )
        self.assertEqual(tuple(cropped.shape[:3]), (1, 600, 800))

    def test_alignment_pads_region_without_scaling(self):
        """不缩放时靠多裁一点补齐倍数，输出像素与原图一一对应。"""
        image = _image()
        mask = torch.zeros(1, 600, 800)
        mask[:, 200:400, 300:500] = 1.0

        stitcher, cropped, _ = _crop(image, mask, align_multiple=32)

        self.assertEqual(stitcher["crop_width"], 224)
        self.assertEqual(stitcher["crop_height"], 224)
        self.assertEqual(tuple(cropped.shape[:3]), (1, 224, 224))

    def test_hipass_runs_before_fill_holes(self):
        """淡灰噪点应先被高通滤掉，再参与孔洞填充的判定。"""
        image = _image()
        mask = torch.zeros(1, 600, 800)
        mask[:, 200:400, 300:500] = 1.0
        mask[:, 40:60, 40:60] = 0.02   # 远离主体的淡灰噪点

        stitcher, _, _ = _crop(image, mask, hipass_threshold=0.1, align_multiple=1)

        self.assertEqual(
            (stitcher["crop_x"], stitcher["crop_y"], stitcher["crop_width"], stitcher["crop_height"]),
            (300, 200, 200, 200),
        )

    def test_blur_softens_edge(self):
        """模糊把硬边变成渐变：边界值下降，两侧出现中间值，深处仍是 1。"""
        mask = torch.zeros(1, 200, 200)
        mask[:, 50:150, 50:150] = 1.0

        blurred = mask_crop._blur_mask(mask, 8)[0]

        row = blurred[100]
        self.assertAlmostEqual(float(row[50]), 0.55, delta=0.1)   # 硬边被拉低到中间值
        self.assertGreater(float(row[42]), 0.0)                    # 外侧出现渐变
        self.assertLess(float(row[58]), 0.999)                     # 内侧也被拉低
        self.assertAlmostEqual(float(row[100]), 1.0, delta=0.01)   # 深处仍是 1

    def test_blur_zero_is_noop(self):
        mask = torch.zeros(1, 100, 100)
        mask[:, 40:60, 40:60] = 1.0
        self.assertTrue(torch.equal(mask_crop._blur_mask(mask, 0), mask))

    def test_invert_swaps_regions(self):
        image = _image()
        mask = torch.zeros(1, 600, 800)
        mask[:, 200:400, 300:500] = 1.0

        stitcher, _, cropped_mask = _crop(image, mask, invert=True)

        # 反相后只剩四周被算作重绘区域，裁剪框退化成整图
        self.assertEqual(stitcher["crop_width"], 800)
        self.assertEqual(stitcher["crop_height"], 600)
        expected = 1.0 - (200 * 200) / (800 * 600)
        self.assertAlmostEqual(float(cropped_mask.mean()), expected, delta=0.02)

    def test_fill_holes_preserves_values_above_half(self):
        mask = torch.zeros(1, 24, 24)
        mask[:, 4:20, 4:20] = 0.6
        mask[:, 10:14, 10:14] = 0
        filled = _fill_holes(mask)
        self.assertAlmostEqual(float(filled[0, 4, 4]), 0.6, places=5)
        self.assertAlmostEqual(float(filled[0, 11, 11]), 1.0, places=5)

    def test_mask_resize_keeps_content_at_edges(self):
        mask = torch.zeros(1, 64, 64)
        mask[:, :8] = 1
        resized = mask_crop._resize_mask(mask, 128, 64)
        self.assertTrue(torch.equal(resized[:, :8], torch.ones(1, 8, 128)))
        self.assertEqual(float(resized[:, 8:].sum()), 0)

    def test_image_resize_keeps_content_at_edges(self):
        image = torch.zeros(1, 64, 64, 3)
        image[:, :8] = 1
        resized = mask_crop._resize_image(image, 128, 64)
        self.assertAlmostEqual(float(resized[0, 0, 0, 0]), 1.0, places=5)
        self.assertAlmostEqual(float(resized[0, 63, 0, 0]), 0.0, places=5)

    def test_blend_mask_stays_in_original_crop_coordinates(self):
        image = _image(64, 64)
        mask = torch.zeros(1, 64, 64)
        mask[:, 20:40, 20:40] = 1
        info, _, sampled_mask = _crop(image, mask, context_factor=2.0, feather_pixels=8, resize_to_target=True, target_width=64, target_height=64)
        self.assertEqual(tuple(info["crop_mask"].shape), (1, 40, 40))
        self.assertTrue(torch.equal(info["crop_mask"], mask[:, 10:50, 10:50]))
        self.assertEqual(tuple(sampled_mask.shape), (1, 64, 64))
        self.assertGreater(float(sampled_mask[0, 16, 16]), 0)
        self.assertLess(float(sampled_mask[0, 16, 16]), 1)

    def test_execute_rejects_out_of_range_parameters(self):
        image = _image(64, 64)
        mask = torch.ones(1, 64, 64)
        base = dict(
            fill_holes=True, expand_pixels=0, feather_pixels=0, invert=False,
            hipass_threshold=0.0, context_factor=1.0, resize_to_target=False,
            target_width=512, target_height=512, align_multiple="8",
        )
        cases = [
            ({"context_factor": float("inf")}, "context_factor"),
            ({"context_factor": 0.5}, "context_factor"),
            ({"context_factor": 101.0}, "context_factor"),
            ({"hipass_threshold": 1.5}, "hipass_threshold"),
            ({"hipass_threshold": float("nan")}, "hipass_threshold"),
            ({"target_width": 32}, "target_width"),
            ({"target_height": 20000}, "target_height"),
        ]
        for overrides, name in cases:
            with self.subTest(name=name, overrides=overrides):
                with self.assertRaisesRegex(ValueError, name):
                    mask_crop.LNMaskCrop.execute(image, mask, **{**base, **overrides})

    def test_rgba_resize_does_not_bleed_transparent_color(self):
        image = torch.zeros(1, 4, 4, 4)
        image[:, :, :2, 0] = 1.0  # 左半红色不透明
        image[:, :, :2, 3] = 1.0
        image[:, :, 2:, 2] = 1.0  # 右半蓝色但全透明
        image[:, :, 2:, 3] = 0.0

        resized = mask_crop._resize_image(image, 8, 4)

        self.assertEqual(tuple(resized.shape), (1, 4, 8, 4))
        # 透明区的蓝色不应渗入不透明区：有 alpha 的像素蓝色分量应为 0
        opaque = resized[..., 3] > 0.5
        self.assertTrue(torch.all(resized[..., 2][opaque] < 1e-4))
        self.assertTrue(torch.all(resized[..., 0][opaque] > 0.99))

    def test_mask_resize_mixed_axes_keeps_shape_and_range(self):
        mask = torch.zeros(1, 64, 64)
        mask[:, 16:48, 16:48] = 1.0

        resized = mask_crop._resize_mask(mask, 128, 32)

        self.assertEqual(tuple(resized.shape), (1, 32, 128))
        self.assertGreaterEqual(float(resized.min()), 0.0)
        self.assertLessEqual(float(resized.max()), 1.0)
        self.assertAlmostEqual(float(resized[0, 16, 64]), 1.0, places=4)
        self.assertEqual(float(resized[0, 0, 0]), 0.0)

    def test_rgba_input_as_mask_multiplies_alpha(self):
        rgba = torch.ones(1, 8, 8, 4)
        rgba[:, :, 4:, 3] = 0.0  # 右半全透明

        mask = mask_crop._normalize_mask(rgba)

        self.assertTrue(torch.all(mask[0, :, :4] == 1.0))
        self.assertTrue(torch.all(mask[0, :, 4:] == 0.0))

    def test_third_party_export_maps_padded_canvas_for_each_frame(self):
        image = _image(20, 20).repeat(2, 1, 1, 1)
        info, _, _ = _crop(image, torch.ones(2, 20, 20), align_multiple=32)
        self.assertEqual(len(info["canvas_image"]), 2)
        for index in range(2):
            self.assertEqual(info["cropped_to_canvas_x"][index] - info["canvas_to_orig_x"][index], info["crop_x"])
            self.assertEqual(info["cropped_to_canvas_y"][index] - info["canvas_to_orig_y"][index], info["crop_y"])
            self.assertEqual(tuple(info["cropped_mask_for_blend"][index].shape), (1, 32, 32))

    def test_extreme_target_aspect_raises_instead_of_huge_canvas(self):
        # 目标宽高比 256:1 会把裁剪框扩到 51200 宽，必须明确报错而不是分配巨型画布
        image = _image(256, 256)
        mask = torch.zeros(1, 256, 256)
        mask[:, 28:228, 28:228] = 1.0
        with self.assertRaisesRegex(ValueError, "裁剪框尺寸"):
            _crop(
                image,
                mask,
                resize_to_target=True,
                target_width=16384,
                target_height=64,
                align_multiple=8,
            )

    def test_moderate_target_aspect_still_works(self):
        image = _image(256, 256)
        mask = torch.zeros(1, 256, 256)
        mask[:, 28:228, 28:228] = 1.0
        _, cropped_image, cropped_mask = _crop(
            image,
            mask,
            resize_to_target=True,
            target_width=1024,
            target_height=512,
            align_multiple=8,
        )
        self.assertEqual(tuple(cropped_image.shape[1:3]), (512, 1024))
        self.assertEqual(tuple(cropped_mask.shape[1:3]), (512, 1024))


if __name__ == "__main__":
    unittest.main()
