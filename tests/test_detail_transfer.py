import importlib
import math
import sys
import types
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tests as _tests

_tests.install()

PACKAGE = "ln_nodes_detail_transfer_tests"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(ROOT / "nodes")]
    sys.modules[PACKAGE] = package

detail_transfer = importlib.import_module(f"{PACKAGE}.detail_transfer")


def _const(value, h=8, w=8, c=3, b=1):
    return torch.full((b, h, w, c), float(value))


class GaussianBlurTests(unittest.TestCase):
    def test_kernel_equivalence_hand_computed(self):
        # sigma=1 -> kernel_size=7；手算一维核做可分离卷积对比
        torch.manual_seed(0)
        x = torch.rand(1, 3, 9, 11)
        sigma = 1.0
        coords = list(range(-3, 4))
        weights = [math.exp(-(i**2) / (2 * sigma * sigma)) for i in coords]
        total = sum(weights)
        kernel = torch.tensor([w / total for w in weights], dtype=torch.float32)
        padded = F.pad(x, (3, 3, 3, 3), mode="reflect")
        expected = F.conv2d(padded, kernel.view(1, 1, 1, -1).expand(3, 1, 1, -1).contiguous(), groups=3)
        expected = F.conv2d(expected, kernel.view(1, 1, -1, 1).expand(3, 1, -1, 1).contiguous(), groups=3)
        actual = detail_transfer.gaussian_blur(x, sigma)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))

    def test_constant_image_unchanged_and_small_sigma_identity(self):
        x = _const(0.4).permute(0, 3, 1, 2)
        self.assertTrue(torch.allclose(detail_transfer.gaussian_blur(x, 2.0), x, atol=1e-6))
        torch.manual_seed(1)
        y = torch.rand(1, 3, 5, 5)
        # sigma<1 时 kernel_size=1，与原版 torchvision 行为一致（不模糊）
        self.assertTrue(torch.equal(detail_transfer.gaussian_blur(y, 0.5), y))

    def test_large_sigma_small_image_no_crash(self):
        x = torch.rand(1, 3, 4, 4)
        out = detail_transfer.gaussian_blur(x, 50.0)
        self.assertEqual(out.shape, x.shape)
        self.assertTrue(torch.isfinite(out).all())


class BlendModeTests(unittest.TestCase):
    """常数图：blurred=原值，逐个模式与手算公式对比。"""

    def _run(self, mode, target_v, source_v, blend=1.0):
        out = detail_transfer.detail_transfer(
            _const(target_v), _const(source_v), mode=mode, blur_sigma=1.0, blend_factor=blend
        )
        return out[0, 0, 0, 0].item()

    def test_all_modes_hand_computed(self):
        t, s = 0.6, 0.3  # blurred_target=t, blurred_source=s
        expected = {
            "相加": (s - s) + t,
            "正片叠底": s * t,
            "滤色": 1 - (1 - s) * (1 - t),
            "叠加": 1 - 2 * (1 - s) * (1 - t),  # t>=0.5
            "柔光": (1 - 2 * t) * s**2 + 2 * t * s,
            "强光": 2 * s * t,  # s<0.5
            "颜色减淡": t / (1 - s),
            "颜色加深": 1 - (1 - t) / s,
            "差值": abs(t - s),
            "排除": 0.5 - 2 * (t - 0.5) * (s - 0.5),
            "划分": (s / s) * t,
        }
        for mode, value in expected.items():
            with self.subTest(mode=mode):
                self.assertAlmostEqual(self._run(mode, t, s), min(max(value, 0.0), 1.0), places=5)

    def test_overlay_and_hard_light_other_branch(self):
        # t<0.5 走叠加的 2*s*t；s>=0.5 走强光的 1-2*(1-s)*(1-t)
        self.assertAlmostEqual(self._run("叠加", 0.4, 0.3), 2 * 0.3 * 0.4, places=5)
        self.assertAlmostEqual(self._run("强光", 0.6, 0.7), 1 - 2 * 0.3 * 0.4, places=5)

    def test_division_by_zero_no_nan(self):
        for mode, t, s in [("颜色减淡", 0.5, 1.0), ("颜色加深", 0.5, 0.0), ("划分", 0.5, 0.0)]:
            with self.subTest(mode=mode):
                out = detail_transfer.detail_transfer(_const(t), _const(s), mode=mode)
                self.assertTrue(torch.isfinite(out).all())


class DetailTransferTests(unittest.TestCase):
    def test_add_transfers_texture_keeps_target_tone(self):
        # target 平滑渐变（低频），source 平坦底+棋盘纹理（高频）
        h = w = 64
        grad = torch.linspace(0.3, 0.7, w).view(1, 1, w, 1).expand(1, h, w, 3).contiguous()
        checker = ((torch.arange(h).view(h, 1) + torch.arange(w).view(1, w)) % 2).float()
        source = (0.5 + (checker - 0.5) * 0.4).view(1, h, w, 1).expand(1, h, w, 3).contiguous()
        out = detail_transfer.detail_transfer(grad, source, mode="相加", blur_sigma=1.0)
        # 纹理出现：相邻像素差明显大于 target 本身
        self.assertGreater((out[0, :, 1:, 0] - out[0, :, :-1, 0]).abs().mean().item(), 0.1)
        # 整体明暗跟随 target 渐变：右半平均比左半亮
        self.assertGreater(out[0, :, w // 2 :, 0].mean().item(), out[0, :, : w // 2, 0].mean().item() + 0.1)

    def test_blend_factor_zero_and_negative(self):
        target, source = _const(0.6), _const(0.3)
        out0 = detail_transfer.detail_transfer(target, source, mode="正片叠底", blend_factor=0.0)
        self.assertTrue(torch.allclose(out0, target, atol=1e-6))
        # 负数：lerp(target, merged, -1) = 2*target - merged = 1.02，clamp 到 1
        out_neg = detail_transfer.detail_transfer(target, source, mode="正片叠底", blend_factor=-1.0)
        self.assertAlmostEqual(out_neg[0, 0, 0, 0].item(), 1.0, places=5)
        out_neg2 = detail_transfer.detail_transfer(_const(0.4), source, mode="正片叠底", blend_factor=-1.0)
        self.assertAlmostEqual(out_neg2[0, 0, 0, 0].item(), 2 * 0.4 - 0.3 * 0.4, places=5)

    def test_mask_limits_area_and_resizes(self):
        target, source = _const(0.6, 16, 16), _const(0.3, 16, 16)
        mask = torch.zeros(1, 4, 4)
        mask[:, :, :2] = 1.0  # 小遮罩左半为 1，插值到 16x16
        out = detail_transfer.detail_transfer(target, source, mode="正片叠底", mask=mask)
        self.assertAlmostEqual(out[0, 8, 0, 0].item(), 0.18, places=4)  # 遮罩内已迁移
        self.assertAlmostEqual(out[0, 8, 15, 0].item(), 0.6, places=4)  # 遮罩外保留 target

    def test_target_resized_to_source_size(self):
        target = _const(0.6, 8, 8)
        source = _const(0.3, 16, 24)
        out = detail_transfer.detail_transfer(target, source, mode="相加")
        self.assertEqual(out.shape, (1, 16, 24, 3))

    def test_batch_broadcast_and_mismatch_error(self):
        target = _const(0.6, b=1)
        source = torch.stack([_const(0.3)[0], _const(0.5)[0]])
        out = detail_transfer.detail_transfer(target, source, mode="正片叠底")
        self.assertEqual(out.shape[0], 2)
        self.assertAlmostEqual(out[1, 0, 0, 0].item(), 0.3, places=5)
        with self.assertRaises(ValueError):
            detail_transfer.detail_transfer(_const(0.6, b=2), _const(0.3, b=3))

    def test_alpha_preserved_and_grayscale(self):
        target = torch.cat([_const(0.6), _const(0.25, c=1)], dim=-1)
        source = _const(0.3)
        out = detail_transfer.detail_transfer(target, source, mode="正片叠底")
        self.assertEqual(out.shape[-1], 4)
        self.assertTrue(torch.allclose(out[..., 3], torch.full_like(out[..., 3], 0.25)))
        gray = detail_transfer.detail_transfer(_const(0.6, c=1), _const(0.3, c=1), mode="正片叠底")
        self.assertEqual(gray.shape[-1], 1)
        self.assertAlmostEqual(gray[0, 0, 0, 0].item(), 0.18, places=5)

    def test_schema(self):
        _tests.skip_if_stubbed(self)
        schema = detail_transfer.LNDetailTransfer.define_schema()
        self.assertEqual(schema.node_id, "LNDetailTransfer")
        self.assertEqual(schema.category, "LN/图像")
        self.assertEqual(
            [item.id for item in schema.inputs],
            ["target", "source", "mode", "blur_sigma", "blend_factor", "mask"],
        )
        self.assertEqual([item.id for item in schema.outputs], ["image"])


if __name__ == "__main__":
    unittest.main()
