import importlib.util
import json
from pathlib import Path
import sys
import unittest

import torch


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "nodes" / "stitcher_bounding_box.py"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tests as _tests  # noqa: E402  （测试引导，见 tests/__init__.py）

_tests.install()

SPEC = importlib.util.spec_from_file_location("ln_stitcher_bounding_box_tests", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("无法加载拼接器到边界框节点测试目标")
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

cropped_to_canvas_box = MODULE.cropped_to_canvas_box


def make_stitcher(x=100, y=64, width=512, height=384):
    """按 Inpaint Crop 的真实结构造一个最小拼接器。"""
    return {
        "downscale_algorithm": "bilinear",
        "upscale_algorithm": "bicubic",
        "blend_pixels": 32,
        "canvas_to_orig_x": [0],
        "canvas_to_orig_y": [0],
        "canvas_to_orig_w": [1024],
        "canvas_to_orig_h": [768],
        "canvas_image": [],
        "cropped_to_canvas_x": [x],
        "cropped_to_canvas_y": [y],
        "cropped_to_canvas_w": [width],
        "cropped_to_canvas_h": [height],
        "cropped_mask_for_blend": [],
        "device_mode": "cpu (compatible)",
    }


def _outputs(node_output):
    """兼容真实 io.NodeOutput 与测试占位输出。"""
    result = getattr(node_output, "result", None)
    if result is None:
        result = getattr(node_output, "args", ())
    return tuple(result)


class StitcherBoundingBoxTests(unittest.TestCase):
    def test_reads_the_cropped_to_canvas_box(self):
        self.assertEqual(cropped_to_canvas_box(make_stitcher()), (100, 64, 512, 384))

    def test_canvas_padding_is_removed_from_coordinates(self):
        stitcher = make_stitcher()
        stitcher["canvas_to_orig_x"] = [20]
        stitcher["canvas_to_orig_y"] = [30]
        self.assertEqual(cropped_to_canvas_box(stitcher), (80, 34, 512, 384))

    def test_uses_the_first_frame_of_a_batch(self):
        stitcher = make_stitcher()
        stitcher["cropped_to_canvas_x"] = [10, 999]
        stitcher["cropped_to_canvas_w"] = [20, 999]

        self.assertEqual(cropped_to_canvas_box(stitcher), (10, 64, 20, 384))

    def test_accepts_scalars_floats_and_tensors(self):
        stitcher = make_stitcher()
        stitcher["cropped_to_canvas_x"] = 12
        stitcher["cropped_to_canvas_y"] = torch.tensor(34.4)
        stitcher["cropped_to_canvas_w"] = 511.6
        stitcher["cropped_to_canvas_h"] = [torch.tensor(200)]

        self.assertEqual(cropped_to_canvas_box(stitcher), (12, 34, 512, 200))

    def test_execute_returns_the_documented_port_order(self):
        result = _outputs(
            MODULE.LNStitcherBoundingBox.execute(make_stitcher(x=7, y=8, width=9, height=10))
        )

        self.assertEqual(result[:4], (7, 8, 9, 10))
        self.assertEqual(result[4], {"x": 7, "y": 8, "width": 9, "height": 10})

    def test_rejects_a_stitcher_without_a_required_key(self):
        stitcher = make_stitcher()
        del stitcher["cropped_to_canvas_h"]

        with self.assertRaisesRegex(ValueError, "cropped_to_canvas_h"):
            cropped_to_canvas_box(stitcher)

    def test_rejects_inputs_that_are_not_a_stitcher(self):
        for value in (None, "stitcher", 3.5, ["cropped_to_canvas_x"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    cropped_to_canvas_box(value)

    def test_rejects_an_empty_batch_list(self):
        stitcher = make_stitcher()
        stitcher["cropped_to_canvas_y"] = []

        with self.assertRaisesRegex(ValueError, "空列表"):
            cropped_to_canvas_box(stitcher)

    def test_rejects_a_non_positive_size(self):
        with self.assertRaisesRegex(ValueError, "宽高"):
            cropped_to_canvas_box(make_stitcher(width=0))
        with self.assertRaisesRegex(ValueError, "宽高"):
            cropped_to_canvas_box(make_stitcher(height=-4))

    def test_rejects_a_tensor_with_several_elements(self):
        stitcher = make_stitcher()
        stitcher["cropped_to_canvas_x"] = torch.tensor([1, 2])

        with self.assertRaisesRegex(ValueError, "单个数值"):
            cropped_to_canvas_box(stitcher)


class StitcherBoundingBoxStructureTests(unittest.TestCase):
    def test_node_is_registered(self):
        node_package = (ROOT / "nodes" / "__init__.py").read_text(encoding="utf-8")
        self.assertIn("from .stitcher_bounding_box import LNStitcherBoundingBox", node_package)
        self.assertIn("LNStitcherBoundingBox,", node_package)

    def test_schema_is_localized_and_under_the_mask_category(self):
        source = MODULE_PATH.read_text(encoding="utf-8")
        self.assertIn('node_id="LNStitcherBoundingBox"', source)
        self.assertIn('display_name="LN-拼接器到边界框"', source)
        self.assertIn('category="LN/遮罩"', source)
        self.assertIn('io.Custom("STITCHER")', source)
        self.assertIn("io.BoundingBox.Output", source)
        for label in ("拼接器", "X 坐标", "Y 坐标", "宽度", "高度", "边界框"):
            self.assertIn(f'display_name="{label}"', source)

    def test_schema_declares_one_stitcher_input_and_five_outputs(self):
        _tests.skip_if_stubbed(self)
        schema = MODULE.LNStitcherBoundingBox.GET_SCHEMA()

        self.assertEqual(schema.node_id, "LNStitcherBoundingBox")
        self.assertEqual(schema.category, "LN/遮罩")
        self.assertEqual([item.id for item in schema.inputs], ["stitcher"])
        self.assertEqual([item.io_type for item in schema.inputs], ["STITCHER"])
        self.assertFalse(schema.inputs[0].optional)
        self.assertEqual(
            [item.io_type for item in schema.outputs],
            ["INT", "INT", "INT", "INT", "BOUNDING_BOX"],
        )
        self.assertEqual(
            [item.display_name for item in schema.outputs],
            ["X 坐标", "Y 坐标", "宽度", "高度", "边界框"],
        )

    def test_locale_files_cover_the_node(self):
        for locale in ("zh", "en"):
            with self.subTest(locale=locale):
                path = ROOT / "locales" / locale / "nodeDefs.json"
                payload = json.loads(path.read_text(encoding="utf-8"))
                node = payload["LNStitcherBoundingBox"]
                self.assertIn("display_name", node)
                self.assertIn("description", node)
                self.assertIn("tooltip", node["inputs"]["stitcher"])
                for index in range(5):
                    self.assertIn("name", node["outputs"][str(index)])

    def test_help_page_files_exist(self):
        self.assertTrue((ROOT / "web" / "docs" / "LNStitcherBoundingBox.md").is_file())
        self.assertTrue((ROOT / "web" / "docs" / "LNStitcherBoundingBox" / "zh.md").is_file())

    def test_text_files_use_github_format(self):
        paths = [
            MODULE_PATH,
            ROOT / "tests" / "test_stitcher_bounding_box.py",
            ROOT / "locales" / "zh" / "nodeDefs.json",
            ROOT / "locales" / "en" / "nodeDefs.json",
            ROOT / "web" / "docs" / "LNStitcherBoundingBox.md",
            ROOT / "web" / "docs" / "LNStitcherBoundingBox" / "zh.md",
        ]
        for path in paths:
            data = path.read_bytes()
            self.assertFalse(data.startswith(b"\xef\xbb\xbf"), path)
            self.assertNotIn(b"\r\n", data, path)
            self.assertTrue(data.endswith(b"\n"), path)


if __name__ == "__main__":
    unittest.main()
