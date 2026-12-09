import base64
from io import BytesIO
import importlib
import sys
from pathlib import Path
import types
import unittest

import torch
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tests as _tests  # noqa: E402  （测试引导，见 tests/__init__.py）

_tests.install()

_latest = sys.modules.get("comfy_api.latest")
if _latest is not None and not hasattr(_latest, "Input"):
    _latest.Input = object()

PACKAGE = "ln_gpt_image_tests_pkg"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(ROOT)]
    sys.modules[PACKAGE] = package
    nodes_package = types.ModuleType(f"{PACKAGE}.nodes")
    nodes_package.__path__ = [str(ROOT / "nodes")]
    sys.modules[f"{PACKAGE}.nodes"] = nodes_package

gpt_image = importlib.import_module(f"{PACKAGE}.nodes.gpt_image")


def _png_b64(image: Image.Image) -> str:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class FlattenImagesTests(unittest.TestCase):
    def test_reference_images_sorted_by_numeric_suffix(self):
        def tensor(value):
            return torch.full((1, 2, 2, 3), float(value))

        flat = gpt_image._flatten_images(
            {"参考图_10": tensor(10), "参考图_2": tensor(2), "参考图_1": tensor(1)}
        )
        self.assertEqual([float(item[0, 0, 0, 0]) for item in flat], [1.0, 2.0, 10.0])


class ResponseToOutputsTests(unittest.IsolatedAsyncioTestCase):
    async def test_data_url_and_wrapped_base64_accepted(self):
        encoded = _png_b64(Image.new("RGB", (4, 4), (255, 0, 0)))
        wrapped = "\n".join(encoded[i : i + 8] for i in range(0, len(encoded), 8))
        payload = {"data": [{"b64_json": f"data:image/png;base64,{wrapped}"}]}
        output = await gpt_image._response_to_outputs(
            payload, api_base="http://127.0.0.1:8317", requested_size="4x4"
        )
        self.assertEqual(tuple(output.shape), (1, 4, 4, 3))
        self.assertAlmostEqual(float(output[0, 0, 0, 0]), 1.0, places=3)

    async def test_opaque_output_composites_alpha_over_white(self):
        payload = {
            "data": [{"b64_json": _png_b64(Image.new("RGBA", (2, 2), (255, 0, 0, 0)))}]
        }
        output = await gpt_image._response_to_outputs(
            payload,
            api_base="http://127.0.0.1:8317",
            requested_size="2x2",
            requested_background="opaque",
        )
        self.assertEqual(tuple(output.shape), (1, 2, 2, 3))
        self.assertTrue(bool(torch.allclose(output, torch.ones_like(output), atol=0.01)))

    async def test_transparent_output_keeps_alpha(self):
        payload = {
            "data": [{"b64_json": _png_b64(Image.new("RGBA", (2, 2), (0, 255, 0, 128)))}]
        }
        output = await gpt_image._response_to_outputs(
            payload,
            api_base="http://127.0.0.1:8317",
            requested_size="2x2",
            requested_background="transparent",
        )
        self.assertEqual(tuple(output.shape), (1, 2, 2, 4))
        self.assertAlmostEqual(float(output[0, 0, 0, 3]), 128 / 255, places=2)

    async def test_mismatched_aspect_letterboxes_without_cropping(self):
        image = Image.new("RGB", (8, 4), (255, 0, 0))
        for x in range(4, 8):
            for y in range(4):
                image.putpixel((x, y), (0, 0, 255))
        payload = {"data": [{"b64_json": _png_b64(image)}]}
        output = await gpt_image._response_to_outputs(
            payload, api_base="http://127.0.0.1:8317", requested_size="16x16"
        )
        self.assertEqual(tuple(output.shape), (1, 16, 16, 3))
        # 边缘复制填充：顶部填充行应延续第一行颜色，而不是黑边或裁剪。
        self.assertGreater(float(output[0, 0, 0, 0]), 0.9)
        self.assertGreater(float(output[0, 0, 15, 2]), 0.9)
        self.assertGreater(float(output[0, 15, 0, 0]), 0.9)


class ExecuteRequestTests(unittest.IsolatedAsyncioTestCase):
    async def test_edits_request_omits_moderation(self):
        captured = {}

        async def fake_batch(**kwargs):
            captured.update(kwargs)
            return {"data": [{"b64_json": _png_b64(Image.new("RGB", (4, 4)))}]}

        original = gpt_image.request_image_batch
        gpt_image.request_image_batch = fake_batch
        try:
            await gpt_image.LNGPTImage2.execute(
                prompt="test",
                api_base="http://127.0.0.1:8317",
                auth_token="",
                client_spoof="自动",
                model="gpt-image-2",
                size="自动",
                custom_width=1024,
                custom_height=1024,
                background="自动",
                quality="低",
                images={"参考图_1": torch.zeros(1, 4, 4, 3)},
                n=1,
                seed=0,
            )
        finally:
            gpt_image.request_image_batch = original
        self.assertEqual(captured["endpoint"], "/images/edits")
        self.assertNotIn("moderation", captured["form_fields"])

    async def test_generations_request_keeps_moderation(self):
        captured = {}

        async def fake_batch(**kwargs):
            captured.update(kwargs)
            return {"data": [{"b64_json": _png_b64(Image.new("RGB", (4, 4)))}]}

        original = gpt_image.request_image_batch
        gpt_image.request_image_batch = fake_batch
        try:
            await gpt_image.LNGPTImage2.execute(
                prompt="test",
                api_base="http://127.0.0.1:8317",
                auth_token="",
                client_spoof="自动",
                model="gpt-image-2",
                size="自动",
                custom_width=1024,
                custom_height=1024,
                background="自动",
                quality="低",
                images=None,
                n=1,
                seed=0,
            )
        finally:
            gpt_image.request_image_batch = original
        self.assertEqual(captured["endpoint"], "/images/generations")
        self.assertEqual(captured["json_payload"]["moderation"], "low")


if __name__ == "__main__":
    unittest.main()
