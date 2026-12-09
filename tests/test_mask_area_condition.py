import importlib.util
from pathlib import Path
import sys
import unittest

import torch


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "nodes" / "mask_area_condition.py"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tests as _tests  # noqa: E402  （测试引导，见 tests/__init__.py）

_tests.install()

SPEC = importlib.util.spec_from_file_location("ln_mask_area_condition_tests", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("无法加载遮罩面积条件节点测试目标")
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

_normalize_image = MODULE._normalize_image
_normalize_masks = MODULE._normalize_masks
_validate_thresholds = MODULE._validate_thresholds
LNMaskAreaCondition = MODULE.LNMaskAreaCondition


class _Output:
    """把 io.NodeOutput 的纯参数形式包一层，便于按端口序号取值。"""

    def __init__(self, args):
        self.args = tuple(args)

    def __getitem__(self, index):
        return self.args[index]


def _run(mask, min_percent=10.0, max_percent=100.0, whole_batch=False, image=None):
    """直接调用 execute，返回值按输出端口顺序包成 _Output。"""
    result = LNMaskAreaCondition.execute(
        mask=mask,
        min_percent=min_percent,
        max_percent=max_percent,
        whole_batch=whole_batch,
        image=image,
    )
    return _Output(getattr(result, "args", result))


class MaskAreaConditionTests(unittest.TestCase):
    def test_half_covered_frame_reports_fifty_percent(self):
        mask = torch.zeros((1, 10, 10), dtype=torch.float32)
        mask[0, :5, :] = 1.0

        out = _run(mask, min_percent=10.0, max_percent=60.0)

        self.assertEqual(out[0], [50.0])
        self.assertEqual(out[1], [50])
        self.assertEqual(out[2], [False])
        self.assertEqual(out[3], [True])
        self.assertEqual(out[4], [False])
        self.assertEqual(out[5], [False])

    def test_single_frame_summary_carries_the_numbers(self):
        mask = torch.zeros((1, 8, 8), dtype=torch.float32)
        mask[0, 0, :4] = 1.0

        out = _run(mask, min_percent=10.0)

        summary = out[6]
        self.assertIsInstance(summary, str)
        self.assertIn("6.25%", summary)
        self.assertIn("4/64", summary)
        self.assertIn("低于下限 True", summary)
        self.assertIn("区间内 False", summary)
        self.assertIn("高于上限 False", summary)
        self.assertIn("遮罩为空 False", summary)

    def test_single_frame_summary_flags_the_range_when_inside(self):
        mask = torch.zeros((1, 10, 10), dtype=torch.float32)
        mask[0, :5, :] = 1.0

        out = _run(mask, min_percent=10.0, max_percent=60.0)

        self.assertIn("低于下限 False", out[6])
        self.assertIn("区间内 True", out[6])
        self.assertIn("高于上限 False", out[6])

    def test_area_below_the_minimum_flags_below_min(self):
        mask = torch.zeros((1, 20, 20), dtype=torch.float32)
        mask[0, 0:2, 0:2] = 1.0

        out = _run(mask, min_percent=2.0, max_percent=90.0)

        self.assertAlmostEqual(out[0][0], 1.0)
        self.assertEqual(out[2], [True])
        self.assertEqual(out[3], [False])

    def test_area_above_the_maximum_flags_above_max(self):
        mask = torch.ones((1, 10, 10), dtype=torch.float32)

        out = _run(mask, min_percent=1.0, max_percent=50.0)

        self.assertEqual(out[0], [100.0])
        self.assertEqual(out[4], [True])
        self.assertEqual(out[3], [False])

    def test_threshold_bounds_are_inclusive(self):
        mask = torch.zeros((1, 10, 10), dtype=torch.float32)
        mask[0, :2, :] = 1.0

        out = _run(mask, min_percent=20.0, max_percent=20.0)

        self.assertEqual(out[0], [20.0])
        self.assertEqual(out[2], [False])
        self.assertEqual(out[3], [True])
        self.assertEqual(out[4], [False])

    def test_empty_mask_stays_empty_and_below_any_positive_minimum(self):
        mask = torch.zeros((1, 6, 9), dtype=torch.float32)

        out = _run(mask, min_percent=0.5)

        self.assertEqual(out[0], [0.0])
        self.assertEqual(out[1], [0])
        self.assertEqual(out[5], [True])
        self.assertEqual(out[2], [True])

    def test_empty_mask_reaches_the_range_when_the_minimum_is_zero(self):
        mask = torch.zeros((1, 6, 9), dtype=torch.float32)

        out = _run(mask, min_percent=0.0, max_percent=100.0)

        self.assertEqual(out[5], [True])
        self.assertEqual(out[2], [False])
        self.assertEqual(out[3], [True])

    def test_soft_mask_values_still_count_as_masked(self):
        mask = torch.zeros((1, 10, 10), dtype=torch.float32)
        mask[0, 0:5, :] = 0.25

        out = _run(mask, min_percent=10.0)

        self.assertEqual(out[1], [50])
        self.assertEqual(out[0], [50.0])

    def test_two_dimensional_mask_is_accepted(self):
        mask = torch.ones((4, 4), dtype=torch.float32)

        out = _run(mask)

        self.assertEqual(out[0], [100.0])
        self.assertEqual(tuple(out[7].shape), (1, 4, 4))

    def test_list_of_tensors_is_concatenated_in_batch_order(self):
        first = torch.zeros((1, 4, 4), dtype=torch.float32)
        first[0, 0, :] = 1.0
        second = torch.zeros((1, 4, 4), dtype=torch.float32)
        second[0, :2, :] = 1.0

        out = _run([first, second])

        self.assertEqual(tuple(out[7].shape), (2, 4, 4))
        self.assertEqual([round(value, 4) for value in out[0]], [25.0, 50.0])

    def test_batch_reports_one_value_per_frame(self):
        masks = torch.zeros((3, 10, 10), dtype=torch.float32)
        masks[0, 0, :] = 1.0
        masks[1, :5, :] = 1.0
        masks[2, :, :] = 1.0

        out = _run(masks, min_percent=20.0, max_percent=60.0)

        self.assertEqual(out[0], [10.0, 50.0, 100.0])
        self.assertEqual(out[1], [10, 50, 100])
        # 布尔端口与面积一样逐图输出，与 percents 等长
        self.assertEqual(out[2], [True, False, False])
        self.assertEqual(out[3], [False, True, False])
        self.assertEqual(out[4], [False, False, True])
        self.assertEqual(out[5], [False, False, False])
        self.assertIn("逐图面积", out[6])

    def test_per_frame_booleans_follow_each_frame_not_the_first(self):
        masks = torch.zeros((2, 10, 10), dtype=torch.float32)
        masks[1, :, :] = 1.0

        out = _run(masks, min_percent=10.0, max_percent=60.0)

        self.assertEqual(out[0], [0.0, 100.0])
        self.assertEqual(out[2], [True, False])
        self.assertEqual(out[3], [False, False])
        self.assertEqual(out[4], [False, True])
        self.assertEqual(out[5], [True, False])

    def test_generated_image_is_clamped_but_mask_passes_through(self):
        mask = torch.full((1, 4, 4), 2.0, dtype=torch.float32)

        out = _run(mask)

        self.assertEqual(float(out[8].max()), 1.0)
        self.assertEqual(float(out[7].max()), 2.0)

    def test_whole_batch_merges_every_frame(self):
        masks = torch.zeros((2, 10, 10), dtype=torch.float32)
        masks[0, :3, :] = 1.0
        masks[1, :3, :] = 1.0

        per_frame = _run(masks, min_percent=40.0, whole_batch=False)
        merged = _run(masks, min_percent=40.0, whole_batch=True)

        self.assertEqual(per_frame[0], [30.0, 30.0])
        self.assertEqual(per_frame[2], [True, True])
        self.assertEqual(merged[0], [30.0])
        self.assertEqual(merged[1], [60])
        self.assertEqual(merged[2], [True])
        self.assertIn("整批统计 2 图", merged[6])

    def test_whole_batch_summary_reports_merged_totals(self):
        masks = torch.ones((4, 5, 5), dtype=torch.float32)

        out = _run(masks, whole_batch=True)

        self.assertEqual(out[0], [100.0])
        self.assertEqual(out[1], [100])
        self.assertIn("100/100", out[6])

    def test_mask_is_passed_through_unchanged(self):
        mask = torch.rand((2, 7, 9), dtype=torch.float32)

        out = _run(mask)

        self.assertEqual(tuple(out[7].shape), (2, 7, 9))
        self.assertTrue(torch.equal(out[7], mask))

    def test_image_is_used_as_denominator_and_passed_through(self):
        mask = torch.zeros((1, 4, 4), dtype=torch.float32)
        mask[0, :2, :] = 1.0
        image = torch.full((1, 4, 4, 3), 0.5, dtype=torch.float32)

        out = _run(mask, image=image)

        self.assertEqual(out[0], [50.0])
        self.assertTrue(torch.equal(out[8], image))

    def test_image_is_generated_from_the_mask_when_missing(self):
        mask = torch.zeros((1, 4, 4), dtype=torch.float32)
        mask[0, 1:3, 1:3] = 1.0

        out = _run(mask)

        image = out[8]
        self.assertEqual(tuple(image.shape), (1, 4, 4, 3))
        self.assertTrue(torch.equal(image[0, ..., 0], mask[0]))
        self.assertTrue(torch.equal(image[0, ..., 2], mask[0]))

    def test_image_size_mismatch_is_rejected(self):
        mask = torch.ones((1, 4, 4), dtype=torch.float32)
        image = torch.ones((1, 8, 8, 3), dtype=torch.float32)

        with self.assertRaisesRegex(ValueError, "不一致"):
            _run(mask, image=image)

    def test_image_batch_mismatch_is_rejected(self):
        mask = torch.ones((2, 4, 4), dtype=torch.float32)
        image = torch.ones((1, 4, 4, 3), dtype=torch.float32)

        with self.assertRaisesRegex(ValueError, "批次数量"):
            _run(mask, image=image)

    def test_image_batch_matching_the_mask_is_accepted(self):
        mask = torch.zeros((2, 4, 4), dtype=torch.float32)
        mask[:, :2, :] = 1.0
        image = torch.ones((2, 4, 4, 3), dtype=torch.float32)

        out = _run(mask, image=image)

        self.assertEqual(out[0], [50.0, 50.0])
        self.assertEqual(tuple(out[8].shape), (2, 4, 4, 3))

    def test_widget_values_may_arrive_wrapped_in_single_item_lists(self):
        mask = torch.zeros((1, 10, 10), dtype=torch.float32)
        mask[0, :5, :] = 1.0

        out = _run(mask, min_percent=[40.0], max_percent=[60.0], whole_batch=[True])

        self.assertEqual(out[0], [50.0])
        self.assertEqual(out[3], [True])

    def test_rejects_invalid_thresholds(self):
        with self.assertRaisesRegex(ValueError, "面积下限"):
            _validate_thresholds(-1.0, 100.0)
        with self.assertRaisesRegex(ValueError, "面积上限"):
            _validate_thresholds(0.0, 101.0)
        with self.assertRaisesRegex(ValueError, "不能小于"):
            _validate_thresholds(60.0, 40.0)

    def test_rejects_invalid_mask_inputs(self):
        with self.assertRaises(TypeError):
            _normalize_masks([[1.0]])
        with self.assertRaises(ValueError):
            _normalize_masks([])
        with self.assertRaisesRegex(ValueError, "\\[H,W\\]"):
            _normalize_masks(torch.zeros((1, 2, 3, 4), dtype=torch.float32))
        with self.assertRaisesRegex(ValueError, "宽高必须一致"):
            _normalize_masks([torch.ones((4, 4)), torch.ones((5, 5))])

    def test_rejects_invalid_image_inputs(self):
        with self.assertRaises(TypeError):
            _normalize_image("not an image")
        with self.assertRaisesRegex(ValueError, "\\[B,H,W,C\\]"):
            _normalize_image(torch.ones((4, 4, 3), dtype=torch.float32))
        with self.assertRaisesRegex(ValueError, "宽高必须大于 0"):
            _normalize_image(torch.ones((1, 0, 4, 3), dtype=torch.float32))


class MaskAreaConditionStructureTests(unittest.TestCase):
    def test_node_is_registered(self):
        node_package = (ROOT / "nodes" / "__init__.py").read_text(encoding="utf-8")
        self.assertIn("from .mask_area_condition import LNMaskAreaCondition", node_package)
        self.assertIn("LNMaskAreaCondition,", node_package)

    def test_schema_is_localized_and_under_mask_category(self):
        source = MODULE_PATH.read_text(encoding="utf-8")
        self.assertIn('node_id="LNMaskAreaCondition"', source)
        self.assertIn('display_name="LN-遮罩面积条件"', source)
        self.assertIn('category="LN/遮罩"', source)
        for label in ("遮罩", "面积下限", "面积上限", "整批统计", "图像"):
            self.assertIn(f'display_name="{label}"', source)
        for label in (
            "面积百分比",
            "非零像素",
            "低于下限",
            "区间内",
            "高于上限",
            "遮罩为空",
            "统计结果",
        ):
            self.assertIn(f'display_name="{label}"', source)

    def test_outputs_keep_the_documented_order(self):
        source = MODULE_PATH.read_text(encoding="utf-8")
        outputs = source.split("outputs=[", 1)[1]
        markers = [
            'io.Float.Output(',
            'io.Int.Output(',
            '"below_min"',
            '"in_range"',
            '"above_max"',
            '"is_empty"',
            'io.String.Output(',
            'io.Mask.Output(',
            'io.Image.Output(',
        ]
        positions = [outputs.index(marker) for marker in markers]
        self.assertEqual(positions, sorted(positions))

    def test_int_output_uses_a_snake_case_id(self):
        source = MODULE_PATH.read_text(encoding="utf-8")
        self.assertIn('"pixel_count"', source)

    def test_metric_and_boolean_ports_are_list_outputs(self):
        source = MODULE_PATH.read_text(encoding="utf-8")
        outputs = source.split("outputs=[", 1)[1]
        # 面积、像素与四个布尔判断都是列表输出，逐图统计时与 percents 等长
        self.assertEqual(outputs.count("is_output_list=True"), 6)
        self.assertLess(outputs.index("is_output_list=True"), outputs.index('"below_min"'))

    def test_text_files_use_github_format(self):
        paths = [
            MODULE_PATH,
            ROOT / "locales" / "zh" / "nodeDefs.json",
            ROOT / "locales" / "en" / "nodeDefs.json",
            ROOT / "web" / "docs" / "LNMaskAreaCondition.md",
            ROOT / "web" / "docs" / "LNMaskAreaCondition" / "zh.md",
        ]
        for path in paths:
            data = path.read_bytes()
            self.assertFalse(data.startswith(b"\xef\xbb\xbf"), path)
            self.assertNotIn(b"\r\n", data, path)
            self.assertTrue(data.endswith(b"\n"), path)

    def test_locale_files_document_every_port(self):
        for locale in ("zh", "en"):
            with self.subTest(locale=locale):
                path = ROOT / "locales" / locale / "nodeDefs.json"
                payload = __import__("json").loads(path.read_text(encoding="utf-8"))
                node = payload["LNMaskAreaCondition"]
                self.assertIn("display_name", node)
                self.assertIn("description", node)
                for key in ("mask", "min_percent", "max_percent", "whole_batch", "image"):
                    self.assertIn("name", node["inputs"][key])
                    self.assertIn("tooltip", node["inputs"][key])
                for index in range(9):
                    self.assertIn("name", node["outputs"][str(index)])
                    self.assertIn("tooltip", node["outputs"][str(index)])

    def test_help_page_files_exist(self):
        self.assertTrue((ROOT / "web" / "docs" / "LNMaskAreaCondition.md").is_file())
        self.assertTrue((ROOT / "web" / "docs" / "LNMaskAreaCondition" / "zh.md").is_file())


if __name__ == "__main__":
    unittest.main()
