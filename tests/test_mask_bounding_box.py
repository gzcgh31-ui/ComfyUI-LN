import importlib.util
import json
from pathlib import Path
import sys
import unittest

import torch


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "nodes" / "mask_bounding_box.py"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tests as _tests  # noqa: E402  （测试引导，见 tests/__init__.py）

_tests.install()

SPEC = importlib.util.spec_from_file_location("ln_mask_bounding_box_tests", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("无法加载遮罩边界框节点测试目标")
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

crop_to_bounding_box = MODULE.crop_to_bounding_box
mask_region = MODULE.mask_region


class MaskBoundingBoxTests(unittest.TestCase):
    def test_tight_crop_keeps_only_non_zero_region(self):
        mask = torch.zeros((1, 16, 20), dtype=torch.float32)
        mask[0, 4:10, 6:13] = 1.0

        cropped_mask, cropped_image, box = crop_to_bounding_box(mask, 0, 0)

        self.assertEqual(box, (6, 4, 7, 6))
        self.assertEqual(tuple(cropped_mask.shape), (1, 6, 7))
        self.assertEqual(tuple(cropped_image.shape), (1, 6, 7, 3))
        self.assertTrue(torch.equal(cropped_mask[0], mask[0, 4:10, 6:13]))
        self.assertTrue(torch.equal(cropped_image[0, ..., 0], cropped_mask[0]))

    def test_mask_region_reports_none_for_empty_mask(self):
        self.assertIsNone(mask_region(torch.zeros((8, 8), dtype=torch.float32), 0))

    def test_padding_is_clamped_to_the_image_bounds(self):
        mask = torch.zeros((1, 10, 10), dtype=torch.float32)
        mask[0, 2:4, 2:4] = 1.0

        _, _, box = crop_to_bounding_box(mask, 100, 0)

        self.assertEqual(box, (0, 0, 10, 10))

    def test_batch_uses_the_union_of_every_mask(self):
        _tests.skip_if_stubbed(self, "需要真实 comfy.utils.common_upscale 才能校验像素对应")
        masks = torch.zeros((2, 12, 12), dtype=torch.float32)
        masks[0, 1:3, 1:3] = 1.0
        masks[1, 8:11, 9:12] = 1.0

        cropped_mask, _, box = crop_to_bounding_box(masks, 0, 0)

        self.assertEqual(box, (1, 1, 11, 10))
        self.assertEqual(tuple(cropped_mask.shape), (2, 10, 11))

    def test_empty_batch_falls_back_to_the_full_frame(self):
        mask = torch.zeros((1, 9, 7), dtype=torch.float32)

        cropped_mask, cropped_image, box = crop_to_bounding_box(mask, 0, 0)

        self.assertEqual(box, (0, 0, 7, 9))
        self.assertEqual(tuple(cropped_mask.shape), (1, 9, 7))
        self.assertEqual(tuple(cropped_image.shape), (1, 9, 7, 3))
        self.assertTrue(torch.all(cropped_mask == 0.0))

    def test_image_is_cropped_to_the_same_region_as_the_mask(self):
        mask = torch.zeros((1, 8, 8), dtype=torch.float32)
        mask[0, 1:4, 2:6] = 1.0
        image = torch.arange(1 * 8 * 8 * 3, dtype=torch.float32).reshape(1, 8, 8, 3)

        _, cropped_image, box = crop_to_bounding_box(mask, 0, 0, image)

        self.assertEqual(box, (2, 1, 4, 3))
        # 节点会先把图像归一化到 0–1（并截断），再按遮罩坐标系裁剪
        expected = MODULE._normalize_image(image)[:, 1:4, 2:6, :]
        self.assertEqual(tuple(cropped_image.shape), tuple(expected.shape))
        self.assertTrue(torch.allclose(cropped_image, expected, atol=1e-3))

    def test_image_is_resized_to_the_mask_size(self):
        mask = torch.zeros((1, 4, 4), dtype=torch.float32)
        mask[0, 1:3, 1:3] = 1.0
        image = torch.ones((1, 8, 8, 3), dtype=torch.float32)

        _, cropped_image, box = crop_to_bounding_box(mask, 0, 0, image)

        self.assertEqual(box, (1, 1, 2, 2))
        self.assertEqual(tuple(cropped_image.shape), (1, 2, 2, 3))

    def test_image_batch_is_aligned_to_the_mask_batch(self):
        masks = torch.zeros((3, 6, 6), dtype=torch.float32)
        masks[:, 2:4, 2:4] = 1.0
        image = torch.zeros((1, 6, 6, 3), dtype=torch.float32)
        image[..., 0] = 0.25

        _, cropped_image, _ = crop_to_bounding_box(masks, 0, 0, image)

        self.assertEqual(tuple(cropped_image.shape), (3, 2, 2, 3))
        # 图像会被归一化到 0–1，红色 0.25 缩放后仍在 0.25 以下且三帧完全一致
        self.assertTrue(torch.allclose(cropped_image, cropped_image[:1].expand(3, -1, -1, -1)))
        self.assertGreater(cropped_image[..., 0].min().item(), 0.24)
        self.assertTrue(torch.all(cropped_image[..., 1:] == 0.0))

    def test_two_dimensional_mask_is_accepted(self):
        mask = torch.zeros((5, 5), dtype=torch.float32)
        mask[3, 4] = 1.0

        cropped_mask, _, box = crop_to_bounding_box(mask, 0, 0)

        self.assertEqual(box, (4, 3, 1, 1))
        self.assertEqual(tuple(cropped_mask.shape), (1, 1, 1))

    def test_rejects_invalid_parameters(self):
        mask = torch.ones((1, 4, 4), dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "边距"):
            crop_to_bounding_box(mask, -1, 0)
        with self.assertRaisesRegex(ValueError, "模糊半径"):
            crop_to_bounding_box(mask, 0, MODULE.MAX_BLUR + 1)

    def test_rejects_invalid_mask_and_image_shapes(self):
        with self.assertRaisesRegex(ValueError, "\\[H,W\\]"):
            crop_to_bounding_box(torch.zeros((1, 2, 3, 4), dtype=torch.float32), 0, 0)
        with self.assertRaises(TypeError):
            crop_to_bounding_box([[1.0]], 0, 0)
        mask = torch.ones((1, 4, 4), dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "\\[B,H,W,C\\]"):
            crop_to_bounding_box(mask, 0, 0, torch.ones((4, 4, 3), dtype=torch.float32))

    def test_image_resize_uses_stretch_alignment_not_center_crop(self):
        calls = []
        original = MODULE.common_upscale

        def fake_upscale(samples, width, height, method, crop):
            calls.append(crop)
            return original(samples, width, height, method, crop)

        mask = torch.zeros((1, 4, 4), dtype=torch.float32)
        mask[0, 1:3, 1:3] = 1.0
        image = torch.ones((1, 8, 4, 3), dtype=torch.float32)
        MODULE.common_upscale = fake_upscale
        try:
            crop_to_bounding_box(mask, 0, 0, image)
        finally:
            MODULE.common_upscale = original
        self.assertEqual(calls, ["disabled"])

    def test_tiny_noise_does_not_expand_the_box(self):
        mask = torch.full((1, 10, 10), 1e-6, dtype=torch.float32)
        mask[0, 4:6, 4:6] = 1.0

        _, _, box = crop_to_bounding_box(mask, 0, 0)

        self.assertEqual(box, (4, 4, 2, 2))

    def test_generated_image_matches_the_blurred_mask(self):
        try:
            import torchvision  # noqa: F401
        except ImportError:
            self.skipTest("未安装 torchvision")

        mask = torch.zeros((1, 32, 32), dtype=torch.float32)
        mask[0, 12:20, 12:20] = 1.0

        cropped_mask, cropped_image, _ = crop_to_bounding_box(mask, 0, 5)

        self.assertTrue(torch.equal(cropped_image[0, ..., 0], cropped_mask[0]))
        self.assertTrue(torch.equal(cropped_image[0, ..., 2], cropped_mask[0]))

    def test_large_blur_on_small_mask_does_not_error(self):
        try:
            import torchvision  # noqa: F401
        except ImportError:
            self.skipTest("未安装 torchvision")

        mask = torch.zeros((1, 16, 16), dtype=torch.float32)
        mask[0, 6:10, 6:10] = 1.0

        cropped_mask, _, box = crop_to_bounding_box(mask, 0, MODULE.MAX_BLUR)

        self.assertEqual(tuple(cropped_mask.shape[1:3]), (box[3], box[2]))

    def test_blur_grows_the_box_and_needs_torchvision(self):
        try:
            import torchvision  # noqa: F401
        except ImportError:
            self.skipTest("未安装 torchvision")

        mask = torch.zeros((1, 32, 32), dtype=torch.float32)
        mask[0, 12:20, 12:20] = 1.0

        _, _, tight = crop_to_bounding_box(mask, 0, 0)
        _, _, blurred = crop_to_bounding_box(mask, 0, 5)

        self.assertEqual(tight, (12, 12, 8, 8))
        self.assertGreater(blurred[2] * blurred[3], tight[2] * tight[3])


class MaskBoundingBoxStructureTests(unittest.TestCase):
    def test_node_is_registered(self):
        node_package = (ROOT / "nodes" / "__init__.py").read_text(encoding="utf-8")
        self.assertIn("from .mask_bounding_box import LNMaskBoundingBox", node_package)
        self.assertIn("LNMaskBoundingBox,", node_package)

    def test_schema_is_localized_and_under_mask_category(self):
        source = MODULE_PATH.read_text(encoding="utf-8")
        self.assertIn('node_id="LNMaskBoundingBox"', source)
        self.assertIn('display_name="LN-遮罩边界框"', source)
        self.assertIn('category="LN/遮罩"', source)
        for label in ("遮罩", "边距", "模糊半径", "图像"):
            self.assertIn(f'display_name="{label}"', source)
        for label in ("X 坐标", "Y 坐标", "宽度", "高度"):
            self.assertIn(f'display_name="{label}"', source)

    def test_port_order_puts_the_image_first(self):
        source = MODULE_PATH.read_text(encoding="utf-8")
        inputs = source.split("inputs=[", 1)[1].split("outputs=[", 1)[0]
        outputs = source.split("outputs=[", 1)[1]
        self.assertLess(inputs.index("io.Image.Input("), inputs.index("io.Mask.Input("))
        self.assertLess(outputs.index("io.Image.Output("), outputs.index("io.Mask.Output("))
        # Nodes 2.0 会把必填槽位排在可选槽位之前，图像必须是必填才能显示在上方
        self.assertNotIn("optional=True", inputs)

    def test_locale_files_follow_the_documented_layout(self):
        for locale in ("zh", "en"):
            with self.subTest(locale=locale):
                path = ROOT / "locales" / locale / "nodeDefs.json"
                self.assertTrue(path.is_file())
                payload = json.loads(path.read_text(encoding="utf-8"))
                node = payload["LNMaskBoundingBox"]
                self.assertIn("display_name", node)
                self.assertIn("description", node)
                for key in ("mask", "padding", "blur", "image"):
                    self.assertIn("name", node["inputs"][key])
                    self.assertIn("tooltip", node["inputs"][key])
                for index in range(6):
                    self.assertIn("name", node["outputs"][str(index)])

    def test_help_page_files_exist(self):
        self.assertTrue((ROOT / "web" / "docs" / "LNMaskBoundingBox.md").is_file())
        self.assertTrue((ROOT / "web" / "docs" / "LNMaskBoundingBox" / "zh.md").is_file())

    def test_text_files_use_github_format(self):
        paths = [
            MODULE_PATH,
            ROOT / "locales" / "zh" / "nodeDefs.json",
            ROOT / "locales" / "en" / "nodeDefs.json",
            ROOT / "web" / "docs" / "LNMaskBoundingBox.md",
            ROOT / "web" / "docs" / "LNMaskBoundingBox" / "zh.md",
        ]
        for path in paths:
            data = path.read_bytes()
            self.assertFalse(data.startswith(b"\xef\xbb\xbf"), path)
            self.assertNotIn(b"\r\n", data, path)
            self.assertTrue(data.endswith(b"\n"), path)


if __name__ == "__main__":
    unittest.main()
