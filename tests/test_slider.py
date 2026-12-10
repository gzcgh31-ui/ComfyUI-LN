import importlib.util
import sys
from pathlib import Path
import unittest


MODULE_PATH = Path(__file__).resolve().parents[1] / "nodes" / "slider.py"

_ROOT = MODULE_PATH.parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import tests as _tests  # noqa: E402  （测试引导，见 tests/__init__.py）

_tests.install()

SPEC = importlib.util.spec_from_file_location("ln_slider_tests", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("无法加载滑杆节点测试目标")
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

resolve_slider = MODULE.resolve_slider
LNSlider = MODULE.LNSlider


class ResolveSliderTests(unittest.TestCase):
    def test_int_mode_rounds_and_mirrors_float(self):
        self.assertEqual(resolve_slider("整数", 0, 100, 42.4), (42, 42.0))
        self.assertEqual(resolve_slider("整数", 0, 100, 42.6), (43, 43.0))

    def test_float_mode_snaps_to_005(self):
        self.assertEqual(resolve_slider("浮点", 0, 2, 0.70), (1, 0.7))
        self.assertEqual(resolve_slider("浮点", 0, 2, 0.72), (1, 0.7))
        self.assertEqual(resolve_slider("浮点", 0, 2, 0.73), (1, 0.75))
        self.assertEqual(resolve_slider("浮点", 0, 2, 0.02), (0, 0.0))
        self.assertEqual(resolve_slider("浮点", 0, 2, 0.03), (0, 0.05))

    def test_value_clamped_to_range(self):
        self.assertEqual(resolve_slider("浮点", 0, 1, 5.0), (1, 1.0))
        self.assertEqual(resolve_slider("浮点", 0, 1, -3.0), (0, 0.0))
        self.assertEqual(resolve_slider("整数", 10, 20, 99), (20, 20.0))

    def test_reversed_bounds_are_swapped(self):
        self.assertEqual(resolve_slider("浮点", 2, 0, 0.5), (0, 0.5))  # round(0.5)=0（银行家舍入）
        self.assertEqual(resolve_slider("整数", 100, 0, 30), (30, 30.0))

    def test_snap_does_not_exceed_bound(self):
        # 0.99 吸附到 1.00 会越过上限 0.99，以边界为准。
        int_value, float_value = resolve_slider("浮点", 0, 0.99, 0.99)
        self.assertEqual(float_value, 0.99)
        self.assertEqual(int_value, 1)

    def test_equal_bounds_pin_value(self):
        self.assertEqual(resolve_slider("浮点", 0.5, 0.5, 0.9), (0, 0.5))

    def test_non_finite_inputs_fall_back(self):
        self.assertEqual(resolve_slider("浮点", float("nan"), float("inf"), float("nan")), (0, 0.0))

    def test_negative_range(self):
        self.assertEqual(resolve_slider("浮点", -1, 1, -0.33), (0, -0.35))
        self.assertEqual(resolve_slider("整数", -10, 10, -3.6), (-4, -4.0))


class SliderNodeTests(unittest.TestCase):
    def test_schema_shape(self):
        _tests.skip_if_stubbed(self)
        schema = LNSlider.define_schema()
        self.assertEqual(schema.node_id, "LNSlider")
        self.assertEqual(schema.category, "LN/工具")
        self.assertEqual([item.id for item in schema.inputs], ["value_type", "min_value", "max_value", "value"])
        self.assertEqual([item.id for item in schema.outputs], ["int_value", "float_value"])

    def test_execute_outputs(self):
        result = LNSlider.execute("浮点", 0.0, 2.0, 0.7)
        self.assertEqual(result.args, (1, 0.7))
        result = LNSlider.execute("整数", 0.0, 100.0, 42.6)
        self.assertEqual(result.args, (43, 43.0))


if __name__ == "__main__":
    unittest.main()
