import importlib.util
from pathlib import Path
import sys
import unittest

import torch


MODULE_PATH = Path(__file__).resolve().parents[1] / "nodes" / "remove_solid_color_background.py"

_ROOT = MODULE_PATH.parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import tests as _tests  # noqa: E402  （测试引导，见 tests/__init__.py）

_tests.install()

SPEC = importlib.util.spec_from_file_location("ln_remove_solid_color_background_tests", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("无法加载纯色背景移除节点测试目标")
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)
remove_solid_color_background = MODULE.remove_solid_color_background
disk_dilate = MODULE._disk_dilate


def _run(
    image: torch.Tensor,
    *,
    threshold: float = 0.05,
    samples: int = 10,
    expansion: int = 0,
    blur: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return remove_solid_color_background(
        image,
        threshold,
        samples,
        expansion,
        blur,
    )


class RemoveSolidColorBackgroundTests(unittest.TestCase):
    def test_removes_white_border_and_keeps_colored_subject(self):
        image = torch.ones((1, 16, 16, 3), dtype=torch.float32)
        image[:, 5:11, 5:11] = torch.tensor((0.8, 0.1, 0.1))
        original = image.clone()

        rgba, mask, _ = _run(image)

        self.assertEqual(tuple(rgba.shape), (1, 16, 16, 4))
        self.assertEqual(tuple(mask.shape), (1, 16, 16))
        self.assertLess(mask[0, 0, 0].item(), 0.001)
        self.assertGreater(mask[0, 8, 8].item(), 0.999)
        self.assertAlmostEqual(rgba[0, 0, 0, 3].item(), 0.0, places=6)
        self.assertAlmostEqual(rgba[0, 8, 8, 3].item(), 1.0, places=6)
        self.assertTrue(torch.equal(mask, rgba[..., 3]))
        self.assertTrue(torch.equal(image, original))

    def test_removes_enclosed_region_that_matches_background(self):
        image = torch.ones((1, 17, 17, 3), dtype=torch.float32)
        image[:, 4:13, 4:13] = 0.0
        image[:, 7:10, 7:10] = 1.0

        rgba, mask, _ = _run(image)

        self.assertLess(mask[0, 0, 0].item(), 0.001)
        self.assertLess(mask[0, 8, 8].item(), 0.001)
        self.assertLess(rgba[0, 8, 8, 3].item(), 0.001)

    def test_threshold_uses_normalized_average_channel_difference(self):
        # 距离是平均每通道差：灰度差 0.03 的像素在阈值 0.035 下被移除，
        # 灰度差 0.04 的像素保留；旧的「三通道差之和」语义下两者都会被移除。
        image = torch.zeros((1, 7, 7, 3), dtype=torch.float32)
        image[0, 3, 1] = torch.tensor((0.03, 0.03, 0.03))
        image[0, 3, 2] = torch.tensor((0.04, 0.04, 0.04))

        _, mask, _ = _run(image, threshold=0.035, blur=0.0)

        self.assertLess(mask[0, 3, 1].item(), 0.001)
        self.assertGreater(mask[0, 3, 2].item(), 0.999)

    def test_threshold_one_removes_everything(self):
        # 归一化后阈值拉满（1.0）应能移除任意颜色，而不是最多移除平均差 85/255。
        image = torch.ones((1, 9, 9, 3), dtype=torch.float32)
        image[:, 3:6, 3:6] = torch.tensor((0.0, 0.0, 1.0))

        _, mask, _ = _run(image, threshold=1.0, blur=0.0)

        self.assertTrue(torch.all(mask < 0.001))

    def test_inpaint_mask_is_complement_of_foreground_mask(self):
        image = torch.ones((1, 16, 16, 3), dtype=torch.float32)
        image[:, 5:11, 5:11] = torch.tensor((0.8, 0.1, 0.1))

        rgba, mask, inpaint = _run(image)

        self.assertEqual(tuple(rgba.shape), (1, 16, 16, 4))
        self.assertEqual(tuple(inpaint.shape), (1, 16, 16))
        self.assertTrue(torch.allclose(inpaint, 1.0 - mask))
        self.assertGreater(inpaint[0, 0, 0].item(), 0.999)
        self.assertLess(inpaint[0, 8, 8].item(), 0.001)

    def test_semitransparent_edge_is_despilled(self):
        # 灰色主体在白底上，模糊产生半透明边缘像素；去污染后该像素的
        # RGB 应按 fg=(rgb-(1-α)·bg)/α 反解，而不是保留混背景的原始灰色。
        image = torch.ones((1, 21, 21, 3), dtype=torch.float32)
        image[:, 6:15, 6:15] = 0.6

        rgba, mask, _ = _run(image, blur=1.0)

        alpha = mask[0, 10, 5].item()  # 主体左边缘外侧的半透明像素
        self.assertGreater(alpha, 0.0)
        self.assertLess(alpha, 1.0)
        # 该像素源 RGB 为白色背景（1.0），反解结果仍为 1.0；
        # 改取主体内侧半透明像素（源 RGB 0.6）验证反解公式。
        alpha = mask[0, 10, 6].item()
        self.assertGreater(alpha, 0.0)
        self.assertLess(alpha, 1.0)
        expected = max(0.0, min(1.0, (0.6 - (1.0 - alpha) * 1.0) / alpha))
        self.assertAlmostEqual(rgba[0, 10, 6, 0].item(), expected, places=4)
        self.assertLess(rgba[0, 10, 6, 0].item(), 0.6)

    def test_processes_each_batch_item_with_its_own_background(self):
        white = torch.ones((12, 12, 3), dtype=torch.float32)
        white[4:8, 4:8] = torch.tensor((1.0, 0.0, 0.0))
        green = torch.zeros((12, 12, 3), dtype=torch.float32)
        green[..., 1] = 1.0
        green[4:8, 4:8] = torch.tensor((0.0, 0.0, 1.0))
        image = torch.stack((white, green), dim=0)

        rgba, mask, _ = _run(image)

        self.assertEqual(tuple(rgba.shape), (2, 12, 12, 4))
        self.assertTrue(torch.all(mask[:, 0, 0] < 0.001))
        self.assertTrue(torch.all(mask[:, 6, 6] > 0.999))

    def test_rgba_alpha_is_preserved_and_mask_matches_original_foreground_semantics(self):
        image = torch.ones((1, 12, 12, 4), dtype=torch.float32)
        image[:, 3:9, 3:9, :3] = torch.tensor((0.8, 0.1, 0.1))
        image[:, 3:9, 3:9, 3] = 1.0
        image[0, 6, 6, 3] = 0.5

        rgba, mask, _ = _run(image)

        self.assertAlmostEqual(rgba[0, 6, 6, 3].item(), 0.5, places=5)
        self.assertAlmostEqual(mask[0, 6, 6].item(), 0.5, places=5)
        self.assertLess(mask[0, 0, 0].item(), 0.001)
        self.assertTrue(torch.equal(mask, rgba[..., 3]))

    def test_rgba_sampling_weights_many_translucent_background_pixels(self):
        image = torch.ones((1, 12, 12, 4), dtype=torch.float32)
        image[..., 3] = 0.5
        image[0, 0, 6, :3] = torch.tensor((1.0, 0.0, 0.0))
        image[0, 0, 6, 3] = 1.0

        rgba, mask, _ = _run(image)

        self.assertLess(mask[0, 0, 0].item(), 0.001)
        self.assertGreater(mask[0, 0, 6].item(), 0.999)
        self.assertGreater(rgba[0, 0, 6, 3].item(), 0.999)

    def test_expansion_only_increases_removed_area(self):
        image = torch.ones((1, 21, 21, 3), dtype=torch.float32)
        image[:, 5:16, 5:16] = 0.0

        _, base_mask, _ = _run(image, expansion=0)
        _, expanded_mask, _ = _run(image, expansion=2)

        self.assertTrue(torch.all(expanded_mask <= base_mask))
        self.assertLess(expanded_mask.sum().item(), base_mask.sum().item())

    def test_expansion_uses_true_disk_semantics(self):
        seed = torch.zeros((1, 7, 7), dtype=torch.bool)
        seed[0, 3, 3] = True

        # 半径 1 是十字形（欧氏距离 ≤1），不是旧实现的 3×3 方形核。
        expanded = disk_dilate(seed, 1)
        self.assertEqual(expanded.sum().item(), 5)
        self.assertFalse(bool(expanded[0, 2, 2]))

        # 半径 2 包含对角 (1,1)（距离 √2），但不含 (2,1)（距离 √5）。
        expanded = disk_dilate(seed, 2)
        self.assertEqual(expanded.sum().item(), 13)
        self.assertTrue(bool(expanded[0, 2, 2]))
        self.assertFalse(bool(expanded[0, 1, 2]))

    def test_dilation_of_empty_mask_stays_empty(self):
        empty = torch.zeros((2, 5, 5), dtype=torch.bool)

        expanded = disk_dilate(empty, 3)

        self.assertFalse(bool(expanded.any()))

    def test_higher_threshold_removes_at_least_as_much_background(self):
        ramp = torch.linspace(1.0, 0.9, 21, dtype=torch.float32)
        image = torch.ones((1, 21, 21, 3), dtype=torch.float32)
        image[..., 1] = ramp[None, :, None]
        image[..., 2] = ramp[None, :, None]
        image[:, 7:14, 7:14] = torch.tensor((0.0, 0.0, 0.0))

        _, narrow_mask, _ = _run(image, threshold=0.03)
        _, wide_mask, _ = _run(image, threshold=0.1)

        self.assertTrue(torch.all(wide_mask <= narrow_mask))

    def test_blur_creates_soft_edge_without_changing_shape(self):
        image = torch.ones((1, 21, 21, 3), dtype=torch.float32)
        image[:, 6:15, 6:15] = 0.0

        rgba, mask, _ = _run(image, blur=1.0)

        self.assertEqual(tuple(rgba.shape), (1, 21, 21, 4))
        self.assertTrue(bool(((mask > 0.0) & (mask < 1.0)).any()))

    def test_blur_is_symmetric_like_original_node(self):
        image = torch.ones((1, 21, 21, 3), dtype=torch.float32)
        image[:, 6:15, 6:15] = 0.0

        _, mask, _ = _run(image, blur=1.0)

        self.assertGreater(mask[0, 10, 5].item(), 0.0)
        self.assertLess(mask[0, 10, 5].item(), 0.5)
        self.assertGreater(mask[0, 10, 6].item(), 0.5)

    def test_fully_transparent_input_is_handled_conservatively(self):
        image = torch.rand((1, 5, 7, 4), dtype=torch.float32)
        image[..., 3] = 0.0

        rgba, mask, _ = _run(image, samples=10)

        self.assertTrue(torch.all(rgba[..., 3] == 0.0))
        self.assertTrue(torch.all(mask == 0.0))
        self.assertTrue(torch.isfinite(rgba).all())

    def test_rgba_transparent_hole_does_not_erode_nearby_subject(self):
        image = torch.ones((1, 25, 25, 4), dtype=torch.float32)
        image[:, 3:22, 3:22, :3] = torch.tensor((0.8, 0.1, 0.1))
        image[0, 12, 12, 3] = 0.0

        rgba, mask, _ = _run(image, expansion=1, blur=1.0)

        self.assertAlmostEqual(mask[0, 12, 12].item(), 0.0, places=6)
        self.assertGreater(mask[0, 12, 13].item(), 0.999)
        self.assertGreater(rgba[0, 12, 13, 3].item(), 0.999)

    def test_grayscale_and_tiny_images_preserve_dtype(self):
        for height, width in ((1, 1), (1, 7), (7, 1)):
            with self.subTest(size=(width, height)):
                image = torch.ones((1, height, width, 1), dtype=torch.float16)
                rgba, mask, _ = _run(image, samples=10, blur=0.5)
                self.assertEqual(tuple(rgba.shape), (1, height, width, 4))
                self.assertEqual(tuple(mask.shape), (1, height, width))
                self.assertEqual(rgba.dtype, torch.float16)
                self.assertEqual(mask.dtype, torch.float16)
                self.assertTrue(torch.isfinite(rgba).all())
                self.assertTrue(torch.isfinite(mask).all())

    def test_rejects_invalid_shape_and_parameters(self):
        with self.assertRaisesRegex(ValueError, "\\[B,H,W,C\\]"):
            _run(torch.zeros((4, 4, 3), dtype=torch.float32))
        with self.assertRaisesRegex(ValueError, "颜色阈值"):
            _run(torch.zeros((1, 4, 4, 3), dtype=torch.float32), threshold=1.1)

if __name__ == "__main__":
    unittest.main()
