import importlib.util
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import patch


MODULE_PATH = Path(__file__).resolve().parents[1] / "nodes" / "random_seed.py"

_ROOT = MODULE_PATH.parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import tests as _tests  # noqa: E402  （测试引导，见 tests/__init__.py）

_tests.install()

SPEC = importlib.util.spec_from_file_location("ln_random_seed_tests", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("无法加载随机种节点测试目标")
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class RandomSeedTests(unittest.TestCase):
    def test_fixed_seed_is_returned_unchanged(self):
        self.assertEqual(MODULE.resolve_server_seed(123456), 123456)

    def test_random_generator_uses_frontend_range(self):
        global_state = random.getstate()
        generated = [MODULE.new_random_seed() for _ in range(20)]

        self.assertTrue(all(0 <= value <= MODULE.MAX_SEED for value in generated))
        self.assertEqual(random.getstate(), global_state)

    def test_negative_fixed_seed_is_mapped_into_range(self):
        self.assertEqual(
            MODULE.resolve_server_seed(-5),
            (-5) % (MODULE.MAX_SEED + 1),
        )
        self.assertEqual(MODULE.resolve_server_seed(-4), MODULE.MAX_SEED - 3)
        self.assertGreaterEqual(MODULE.resolve_server_seed(-100), 0)

    def test_find_workflow_node_prefers_top_level_nodes(self):
        subgraph_node = {"id": 7, "widgets_values": [-1]}
        top_node = {"id": 7, "widgets_values": [-1]}
        workflow = {
            "definitions": {"subgraphs": [{"nodes": [subgraph_node]}]},
            "nodes": [top_node],
        }

        found = MODULE._find_workflow_node(workflow, "7")

        self.assertIs(found, top_node)

    def test_metadata_not_replaced_when_current_value_is_not_special(self):
        import contextlib
        import io as stdlib_io

        prompt = {"7": {"inputs": {"seed": -1}}}
        extra_pnginfo = {
            "workflow": {
                "nodes": [
                    {"id": 7, "type": "LNRandomSeed", "widgets_values": [555]},
                ],
            },
        }

        stdout = stdlib_io.StringIO()
        with (
            patch.object(MODULE, "new_random_seed", return_value=987654321),
            contextlib.redirect_stdout(stdout),
        ):
            actual = MODULE.resolve_server_seed(
                -1,
                prompt=prompt,
                extra_pnginfo=extra_pnginfo,
                unique_id="7",
            )

        self.assertEqual(actual, 987654321)
        self.assertEqual(
            extra_pnginfo["workflow"]["nodes"][0]["widgets_values"],
            [555],
            "当前值不是特殊值时不应改写工作流元数据",
        )
        self.assertIn("警告", stdout.getvalue())

    def test_special_seed_is_randomized_and_saved_to_metadata(self):
        prompt = {"7": {"inputs": {"seed": -1}}}
        extra_pnginfo = {
            "workflow": {
                "nodes": [
                    {"id": 7, "type": "LNRandomSeed", "widgets_values": [-1]},
                ],
            },
        }

        with patch.object(MODULE, "new_random_seed", return_value=987654321):
            actual = MODULE.resolve_server_seed(
                -1,
                prompt=prompt,
                extra_pnginfo=extra_pnginfo,
                unique_id="7",
            )

        self.assertEqual(actual, 987654321)
        self.assertEqual(prompt["7"]["inputs"]["seed"], 987654321)
        self.assertEqual(
            extra_pnginfo["workflow"]["nodes"][0]["widgets_values"],
            [987654321],
        )

    def test_increment_and_decrement_on_server(self):
        MODULE._last_server_seed = None
        with patch.object(MODULE, "new_random_seed", return_value=2468):
            # 没有上次记录时先随机生成作为起点，之后按上次值增减。
            self.assertEqual(MODULE.resolve_server_seed(-2), 2468)
            self.assertEqual(MODULE.resolve_server_seed(-2), 2469)
            self.assertEqual(MODULE.resolve_server_seed(-3), 2468)

    def test_fingerprint_is_stable_only_for_fixed_seed(self):
        self.assertEqual(MODULE.LNRandomSeed.fingerprint_inputs(42), 42)
        with patch.object(MODULE, "new_random_seed", return_value=1357):
            self.assertEqual(MODULE.LNRandomSeed.fingerprint_inputs(-1), 1357)
            self.assertEqual(MODULE.LNRandomSeed.fingerprint_inputs(-2), 1357)
            self.assertEqual(MODULE.LNRandomSeed.fingerprint_inputs(-3), 1357)


if __name__ == "__main__":
    unittest.main()
