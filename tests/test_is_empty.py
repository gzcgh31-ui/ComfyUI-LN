import importlib.util
import sys
from pathlib import Path
import unittest


MODULE_PATH = Path(__file__).resolve().parents[1] / "nodes" / "is_empty.py"

_ROOT = MODULE_PATH.parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import tests as _tests  # noqa: E402  （测试引导，见 tests/__init__.py）

_tests.install()

SPEC = importlib.util.spec_from_file_location("ln_is_empty_tests", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("无法加载判空节点测试目标")
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

class IsEmptyTests(unittest.TestCase):
    def test_is_empty_logic(self):
        self.assertTrue(MODULE._is_empty(None))
        self.assertTrue(MODULE._is_empty(""))
        self.assertTrue(MODULE._is_empty(b""))
        self.assertTrue(MODULE._is_empty([]))
        self.assertTrue(MODULE._is_empty(()))
        self.assertTrue(MODULE._is_empty({}))
        self.assertTrue(MODULE._is_empty(set()))
        self.assertFalse(MODULE._is_empty("x"))
        self.assertFalse(MODULE._is_empty([0]))
        self.assertFalse(MODULE._is_empty({"a": 1}))
        self.assertFalse(MODULE._is_empty(0))
        self.assertFalse(MODULE._is_empty(0.0))
        self.assertFalse(MODULE._is_empty(False))
        self.assertFalse(MODULE._is_empty(True))
        # 纯空白字符串视为非空（与 tooltip 说明一致）。
        self.assertFalse(MODULE._is_empty("   "))

    def test_len_raising_non_type_error_is_treated_as_non_empty(self):
        class BrokenLen:
            def __len__(self):
                raise ValueError("boom")

        self.assertFalse(MODULE._is_empty(BrokenLen()))
        self.assertFalse(MODULE.LNIsEmpty.execute(BrokenLen())[0])

    def test_schema_is_well_formed(self):
        _tests.skip_if_stubbed(self)
        schema = MODULE.LNIsEmpty.define_schema()
        self.assertEqual(schema.node_id, "LNIsEmpty")
        self.assertEqual(schema.display_name, "LN-是否为空")
        self.assertEqual(schema.category, "LN/工具")
        self.assertEqual(len(schema.inputs), 1)
        self.assertEqual(len(schema.outputs), 1)

    def test_input_is_optional_wildcard(self):
        _tests.skip_if_stubbed(self)
        inp = MODULE.LNIsEmpty.define_schema().inputs[0]
        self.assertEqual(inp.id, "value")
        self.assertTrue(inp.optional, "输入必须标记为 optional 才能未连接也执行")

    def test_optional_input_maps_to_v1_optional_dict(self):
        _tests.skip_if_stubbed(self)
        v1 = MODULE.LNIsEmpty.INPUT_TYPES()
        self.assertIn("value", v1["optional"], "未连接的输入必须落到 V1 的 optional 字典")
        self.assertNotIn("value", v1["required"])

    def test_execute_unconnected_returns_true(self):
        self.assertTrue(MODULE.LNIsEmpty.execute(None)[0])

    def test_execute_empty_content_returns_true(self):
        self.assertTrue(MODULE.LNIsEmpty.execute("")[0])
        self.assertTrue(MODULE.LNIsEmpty.execute([])[0])

    def test_execute_non_empty_returns_false(self):
        self.assertFalse(MODULE.LNIsEmpty.execute("hello")[0])
        self.assertFalse(MODULE.LNIsEmpty.execute([1])[0])


if __name__ == "__main__":
    unittest.main()
