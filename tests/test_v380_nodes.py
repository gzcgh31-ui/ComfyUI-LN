import importlib
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tests as _tests

_tests.install()

PACKAGE = "ln_nodes_v380_tests"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(ROOT / "nodes")]
    sys.modules[PACKAGE] = package

float_value = importlib.import_module(f"{PACKAGE}.float_value")
string_merge = importlib.import_module(f"{PACKAGE}.string_merge")
image_mask_preview = importlib.import_module(f"{PACKAGE}.image_mask_preview")
mask_grow_blur = importlib.import_module(f"{PACKAGE}.mask_grow_blur")
bridge_common = importlib.import_module(f"{PACKAGE}.bridge_common")
preview_bridge = importlib.import_module(f"{PACKAGE}.preview_bridge")


class FloatValueTests(unittest.TestCase):
    def test_snaps_to_001(self):
        self.assertEqual(float_value.resolve_float(0.734), 0.73)
        self.assertEqual(float_value.resolve_float(0.735), 0.74)
        self.assertEqual(float_value.resolve_float(-1.005), -1.0)
        self.assertEqual(float_value.resolve_float(123456.789), 123456.79)

    def test_non_finite_falls_back(self):
        self.assertEqual(float_value.resolve_float(float("nan")), 0.0)
        self.assertEqual(float_value.resolve_float(float("inf")), 0.0)

    def test_execute_and_schema(self):
        result = float_value.LNFloatValue.execute(2.345)
        self.assertEqual(result.args, (2.35,))
        _tests.skip_if_stubbed(self)
        schema = float_value.LNFloatValue.define_schema()
        self.assertEqual(schema.node_id, "LNFloatValue")
        self.assertEqual(schema.category, "LN/工具")
        self.assertEqual([item.id for item in schema.inputs], ["value"])
        self.assertEqual([item.id for item in schema.outputs], ["float_value"])


class StringMergeTests(unittest.TestCase):
    def test_merge_with_separator_skips_empty(self):
        self.assertEqual(string_merge.merge_strings(["a", "", "b", None, "c"], ", "), "a, b, c")
        self.assertEqual(string_merge.merge_strings(["a", "b"]), "ab")
        self.assertEqual(string_merge.merge_strings([]), "")

    def test_execute_autogrow_mapping_and_newline_separator(self):
        result = string_merge.LNStringMerge.execute(
            {"text1": "第一行", "text2": "", "text3": "第二行"}, "\\n"
        )
        self.assertEqual(result.args, ("第一行\n第二行",))

    def test_schema(self):
        _tests.skip_if_stubbed(self)
        schema = string_merge.LNStringMerge.define_schema()
        self.assertEqual(schema.node_id, "LNStringMerge")
        self.assertEqual(schema.category, "LN/文本")
        self.assertEqual([item.id for item in schema.outputs], ["merged_text"])


class ImageMaskPreviewTests(unittest.TestCase):
    def test_composite_color_and_opacity(self):
        image = torch.zeros((1, 4, 4, 3))
        mask = torch.ones((1, 4, 4))
        out = image_mask_preview.compose_image_mask(image, mask, 0.5, "#ff0000")
        self.assertTrue(torch.allclose(out[0, 0, 0], torch.tensor([0.5, 0.0, 0.0])))

    def test_mask_only_and_image_only(self):
        mask = torch.full((2, 3, 5), 0.25)
        out = image_mask_preview.compose_image_mask(None, mask)
        self.assertEqual(out.shape, (2, 3, 5, 3))
        self.assertTrue(torch.allclose(out, torch.full_like(out, 0.25)))
        image = torch.rand((1, 3, 5, 3))
        self.assertTrue(torch.equal(image_mask_preview.compose_image_mask(image, None), image))

    def test_mask_resized_and_batch_broadcast(self):
        image = torch.zeros((3, 8, 8, 3))
        mask = torch.ones((1, 4, 4))
        out = image_mask_preview.compose_image_mask(image, mask, 1.0, "#ffffff")
        self.assertEqual(out.shape, (3, 8, 8, 3))
        self.assertTrue(torch.allclose(out, torch.ones_like(out)))

    def test_neither_input_errors(self):
        with self.assertRaises(ValueError):
            image_mask_preview.compose_image_mask(None, None)

    def test_batch_mismatch_errors(self):
        with self.assertRaises(ValueError):
            image_mask_preview.compose_image_mask(
                torch.zeros((2, 4, 4, 3)), torch.zeros((3, 4, 4))
            )

    def test_execute_returns_composite_and_ui(self):
        result = image_mask_preview.LNImageMaskPreview.execute(
            torch.zeros((1, 2, 2, 3)), torch.ones((1, 2, 2)), 1.0, "#00ff00"
        )
        self.assertEqual(result.args[0].shape, (1, 2, 2, 3))
        self.assertIsNotNone(result.ui)


class MaskGrowBlurTests(unittest.TestCase):
    def _square_mask(self, size=21, half=3):
        mask = torch.zeros((1, size, size))
        center = size // 2
        mask[0, center - half : center + half + 1, center - half : center + half + 1] = 1.0
        return mask

    def test_grow_euclidean_vs_square_corners(self):
        mask = self._square_mask()
        grown_round, _ = mask_grow_blur.grow_mask_blur(mask, expand=4, tapered_corners=True)
        grown_square, _ = mask_grow_blur.grow_mask_blur(mask, expand=4, tapered_corners=False)
        # 方角生长面积大于圆角，且中心行都扩到 ±(3+4)
        self.assertGreater(grown_square.sum(), grown_round.sum())
        self.assertEqual(grown_round[0, 10, 3].item(), 1.0)
        self.assertEqual(grown_round[0, 10, 2].item(), 0.0)

    def test_shrink_and_inverted(self):
        mask = self._square_mask()
        shrunk, inverted = mask_grow_blur.grow_mask_blur(mask, expand=-2)
        self.assertEqual(shrunk.sum().item(), 9.0)  # 7x7 -> 3x3
        self.assertTrue(torch.allclose(inverted, 1.0 - shrunk))

    def test_incremental_expandrate_per_frame(self):
        mask = self._square_mask().repeat(3, 1, 1)
        out, _ = mask_grow_blur.grow_mask_blur(mask, expand=0, incremental_expandrate=2.0)
        sums = [frame.sum().item() for frame in out]
        self.assertLess(sums[0], sums[1])
        self.assertLess(sums[1], sums[2])

    def test_blur_softens_edge(self):
        mask = self._square_mask()
        out, _ = mask_grow_blur.grow_mask_blur(mask, expand=0, blur_radius=2.0)
        self.assertGreater(out[0, 10, 5].item(), 0.0)
        self.assertLess(out[0, 10, 5].item(), 1.0)
        self.assertGreater(out[0, 10, 10].item(), 0.8)

    def test_soft_mask_preserved_and_grown(self):
        mask = torch.full((1, 15, 15), 0.8)
        mask[0, :, :7] = 0.0
        out, _ = mask_grow_blur.grow_mask_blur(mask, expand=2)
        self.assertAlmostEqual(out[0, 7, 12].item(), 0.8, places=5)
        self.assertGreater(out[0, 7, 5].item(), 0.0)

    def test_fill_holes_and_flip(self):
        mask = torch.ones((1, 11, 11))
        mask[0, 4:7, 4:7] = 0.0
        out, _ = mask_grow_blur.grow_mask_blur(mask, fill_holes=True)
        self.assertTrue(torch.all(out == 1.0))
        flipped, _ = mask_grow_blur.grow_mask_blur(mask, flip_input=True)
        self.assertEqual(flipped[0, 0, 0].item(), 0.0)
        self.assertEqual(flipped[0, 5, 5].item(), 1.0)

    def test_lerp_and_decay(self):
        first = self._square_mask()
        second = torch.zeros_like(first)
        batch = torch.cat((first, second), dim=0)
        out, _ = mask_grow_blur.grow_mask_blur(batch, lerp_alpha=0.5)
        self.assertAlmostEqual(out[1].max().item(), 0.5, places=5)
        out2, _ = mask_grow_blur.grow_mask_blur(batch, decay_factor=0.5)
        self.assertGreater(out2[1].sum().item(), 0.0)

    def test_expand_cap_errors(self):
        with self.assertRaises(ValueError):
            mask_grow_blur.grow_mask_blur(self._square_mask(), expand=5000)

    def test_schema(self):
        _tests.skip_if_stubbed(self)
        schema = mask_grow_blur.LNMaskGrowBlur.define_schema()
        self.assertEqual(schema.node_id, "LNMaskGrowBlur")
        self.assertEqual(schema.category, "LN/遮罩")
        self.assertEqual([item.id for item in schema.outputs], ["mask", "mask_inverted"])


class _FakePreviewImage:
    """模拟核心 PreviewImage.save_images：把图写到临时目录并返回文件描述。"""

    def __init__(self, temp_dir):
        self.temp_dir = temp_dir

    def save_images(self, images, filename_prefix="ComfyUI", prompt=None, extra_pnginfo=None):
        folder = os.path.join(self.temp_dir, os.path.dirname(filename_prefix))
        os.makedirs(folder, exist_ok=True)
        items = []
        for index, image in enumerate(images):
            filename = f"{os.path.basename(filename_prefix)}{index:05}_.png"
            array = np.clip(255.0 * image.cpu().numpy(), 0, 255).astype(np.uint8)
            Image.fromarray(array).save(os.path.join(folder, filename))
            items.append(
                {
                    "filename": filename,
                    "subfolder": os.path.dirname(filename_prefix),
                    "type": "temp",
                }
            )
        return {"ui": {"images": items}}


class PreviewBridgeTests(unittest.TestCase):
    def setUp(self):
        bridge_common.preview_bridge_image_id_map.clear()
        bridge_common.preview_bridge_cache.clear()
        bridge_common.preview_bridge_last_mask_cache.clear()
        self.temp_dir = tempfile.mkdtemp(prefix="ln-bridge-test-", dir=ROOT)
        self.addCleanup(lambda: __import__("shutil").rmtree(self.temp_dir, ignore_errors=True))

        fake_folder_paths = types.ModuleType("folder_paths")
        fake_folder_paths.get_temp_directory = lambda: self.temp_dir
        fake_folder_paths.get_input_directory = lambda: self.temp_dir
        fake_folder_paths.get_output_directory = lambda: self.temp_dir
        fake_folder_paths.annotated_filepath = lambda name: (name, None)
        fake_folder_paths.get_save_image_path = (
            lambda prefix, folder, w, h: (
                os.path.join(folder, os.path.dirname(prefix)),
                os.path.basename(prefix),
                0,
                "",
                prefix,
            )
        )
        fake_nodes = types.ModuleType("nodes")
        fake_nodes.PreviewImage = lambda: _FakePreviewImage(self.temp_dir)
        patcher = mock.patch.dict(
            sys.modules, {"folder_paths": fake_folder_paths, "nodes": fake_nodes}
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_first_run_saves_preview_and_empty_mask(self):
        images = torch.rand((1, 16, 16, 3))
        result = preview_bridge.LNPreviewBridge.execute(images, "", unique_id="1")
        pixels, mask = result.args
        self.assertTrue(torch.equal(pixels, images))
        self.assertTrue(torch.all(mask == 0))
        self.assertEqual(len(result.ui["images"]), 1)
        self.assertTrue(
            os.path.isfile(
                os.path.join(
                    self.temp_dir, "PreviewBridge", result.ui["images"][0]["filename"]
                )
            )
        )

    def test_edited_mask_read_back_on_second_run(self):
        images = torch.rand((1, 16, 16, 3))
        first = preview_bridge.LNPreviewBridge.execute(images, "", unique_id="2")
        # 模拟遮罩编辑器保存带 alpha 的图，并登记
        edited = Image.new("RGBA", (16, 16), (255, 0, 0, 0))
        edited_path = os.path.join(self.temp_dir, "edited.png")
        edited.save(edited_path)
        item = {"filename": "edited.png", "subfolder": "", "type": "temp"}
        pb_id = bridge_common.set_previewbridge_image("2", edited_path, item)
        second = preview_bridge.LNPreviewBridge.execute(images, pb_id, unique_id="2")
        _, mask = second.args
        self.assertTrue(torch.all(mask == 1.0))

    def test_block_empty_mask_uses_execution_blocker(self):
        fake_graph = types.ModuleType("comfy_execution.graph")

        class _Blocker:
            def __init__(self, value):
                self.value = value

        fake_graph.ExecutionBlocker = _Blocker
        fake_pkg = types.ModuleType("comfy_execution")
        with mock.patch.dict(
            sys.modules, {"comfy_execution": fake_pkg, "comfy_execution.graph": fake_graph}
        ):
            result = preview_bridge.LNPreviewBridge.execute(
                torch.rand((1, 8, 8, 3)), "", block=True, unique_id="3"
            )
        self.assertIsInstance(result.args[0], _Blocker)
        self.assertIsInstance(result.args[1], _Blocker)

    def test_alpha_as_mask_incoming(self):
        images = torch.ones((1, 8, 8, 4))
        images[..., 3] = 0.25
        result = preview_bridge.LNPreviewBridge.execute(
            images, "", alpha_as_mask=True, unique_id="4"
        )
        _, mask = result.args
        self.assertTrue(torch.allclose(mask, torch.full_like(mask, 0.75)))

    def test_latent_channel_mismatch_errors(self):
        latent = {"samples": torch.zeros((1, 4, 8, 8))}
        with self.assertRaises(ValueError):
            preview_bridge.LNPreviewBridgeLatent.execute(
                latent, "", preview_method="Latent2RGB-FLUX.1", unique_id="5"
            )

    def test_latent_with_vae_preview_and_white_mask(self):
        latent = {"samples": torch.zeros((1, 4, 8, 8))}
        fake_vae = object()
        with mock.patch.object(
            preview_bridge,
            "decode_latent",
            return_value=torch.rand((1, 64, 64, 3)),
        ):
            result = preview_bridge.LNPreviewBridgeLatent.execute(
                latent,
                "",
                preview_method="Latent2RGB-SDXL",
                vae_opt=fake_vae,
                unique_id="6",
            )
        res_latent, mask = result.args
        self.assertIs(res_latent, latent)
        self.assertEqual(mask.shape, (1, 8, 8))
        self.assertTrue(torch.all(mask == 1.0))

    def test_bridge_common_utils(self):
        rgba = bridge_common.tensor_convert_rgba(torch.zeros((1, 4, 4, 3)))
        self.assertEqual(rgba.shape, (1, 4, 4, 4))
        bridge_common.tensor_putalpha(rgba, torch.full((1, 4, 4, 1), 0.5))
        self.assertTrue(torch.all(rgba[..., 3] == 0.5))
        resized = bridge_common.resize_mask(torch.ones((1, 4, 4)), (8, 8))
        self.assertEqual(resized.shape, (1, 8, 8))
        self.assertEqual(bridge_common.empty_pil_tensor().shape, (1, 64, 64, 3))

    def test_schema(self):
        _tests.skip_if_stubbed(self)
        schema = preview_bridge.LNPreviewBridge.define_schema()
        self.assertEqual(schema.node_id, "LNPreviewBridge")
        self.assertEqual(
            [item.id for item in schema.inputs],
            ["images", "image", "block", "restore_mask", "alpha_as_mask"],
        )
        schema = preview_bridge.LNPreviewBridgeLatent.define_schema()
        self.assertEqual(schema.node_id, "LNPreviewBridgeLatent")
        self.assertEqual(
            [item.id for item in schema.inputs],
            ["latent", "image", "preview_method", "vae_opt", "block", "restore_mask"],
        )


if __name__ == "__main__":
    unittest.main()
