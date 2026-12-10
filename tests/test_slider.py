import importlib.util
import sys
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "nodes" / "slider.py"

_ROOT = MODULE_PATH.parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import tests as _tests

_tests.install()

SPEC = importlib.util.spec_from_file_location("ln_slider_tests", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("无法加载滑条节点测试目标")
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

resolve_slider = MODULE.resolve_slider
LNSlider = MODULE.LNSlider


class ResolveSliderTests(unittest.TestCase):
    def test_snaps_to_005(self):
        self.assertEqual(resolve_slider(0, 2, 0.70), 0.7)
        self.assertEqual(resolve_slider(0, 2, 0.72), 0.7)
        self.assertEqual(resolve_slider(0, 2, 0.73), 0.75)
        self.assertEqual(resolve_slider(0, 2, 0.02), 0.0)
        self.assertEqual(resolve_slider(0, 2, 0.03), 0.05)

    def test_value_clamped_to_range(self):
        self.assertEqual(resolve_slider(0, 1, 5.0), 1.0)
        self.assertEqual(resolve_slider(0, 1, -3.0), 0.0)
        self.assertEqual(resolve_slider(10, 20, 99), 20.0)

    def test_reversed_bounds_are_swapped(self):
        self.assertEqual(resolve_slider(2, 0, 0.5), 0.5)
        self.assertEqual(resolve_slider(100, 0, 30), 30.0)

    def test_snap_does_not_exceed_bound(self):
        # 0.99 吸附到 1.00 会越过上限 0.99，以边界为准。
        self.assertEqual(resolve_slider(0, 0.99, 0.99), 0.99)

    def test_equal_bounds_pin_value(self):
        self.assertEqual(resolve_slider(0.5, 0.5, 0.9), 0.5)

    def test_non_finite_inputs_fall_back(self):
        self.assertEqual(resolve_slider(float("nan"), float("inf"), float("nan")), 0.0)

    def test_negative_range(self):
        self.assertEqual(resolve_slider(-1, 1, -0.33), -0.35)
        self.assertEqual(resolve_slider(-10, 10, -3.6), -3.6)


class SliderNodeTests(unittest.TestCase):
    def test_schema_shape(self):
        _tests.skip_if_stubbed(self)
        schema = LNSlider.define_schema()
        self.assertEqual(schema.node_id, "LNSlider")
        self.assertEqual(schema.display_name, "LN-滑条")
        self.assertEqual(schema.category, "LN/工具")
        self.assertEqual([item.id for item in schema.inputs], ["min_value", "max_value", "value"])
        self.assertEqual([item.id for item in schema.outputs], ["float_value"])

    def test_execute_outputs(self):
        result = LNSlider.execute(0.0, 2.0, 0.7)
        self.assertEqual(result.args, (0.7,))
        result = LNSlider.execute(0.0, 100.0, 42.63)
        self.assertEqual(result.args, (42.65,))


if __name__ == "__main__":
    unittest.main()
