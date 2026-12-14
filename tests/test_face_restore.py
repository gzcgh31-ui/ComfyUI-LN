import importlib
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tests as _tests

_tests.install()

PACKAGE = "ln_nodes_face_restore_tests"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(ROOT / "nodes")]
    sys.modules[PACKAGE] = package

face_restore = importlib.import_module(f"{PACKAGE}.face_restore")
face_rectify = importlib.import_module(f"{PACKAGE}.face_rectify")

restore_frame = face_restore.restore_frame
LNFaceRestore = face_restore.LNFaceRestore


def _smooth_image(height=120, width=160):
    """平滑渐变图：往返旋转两次重采样后中心区域应接近原图。"""
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    image = np.stack(
        [
            x / width,
            y / height,
            0.5 + 0.5 * np.sin(x / width * np.pi) * np.cos(y / height * np.pi),
        ],
        axis=-1,
    )
    return image.astype(np.float32)


def _rectify_simulated(image, angle, edge_mode):
    """模拟矫正节点的几何操作（图像中心）：先 rot90 再细角度旋转。"""
    total = (float(angle) + 180.0) % 360.0 - 180.0
    signed_quarter = int(round(total / 90.0))
    fine = total - signed_quarter * 90.0
    oriented = np.rot90(image, signed_quarter % 4) if signed_quarter else image
    oriented = np.ascontiguousarray(oriented)
    if abs(fine) < 1e-6:
        return oriented.astype(np.float32)
    height, width = oriented.shape[:2]
    center = ((width - 1) / 2.0, (height - 1) / 2.0)
    return face_rectify._warp_rotate(oriented, fine, center, edge_mode)


class RestoreFrameTests(unittest.TestCase):
    def test_choices_match_rectify(self):
        self.assertEqual(face_restore.CENTER_CHOICES, face_rectify.CENTER_CHOICES)
        self.assertEqual(face_restore.EDGE_CHOICES, face_rectify.EDGE_CHOICES)
        self.assertEqual(face_restore.SELECT_CHOICES, face_rectify.SELECT_CHOICES)

    def test_angle_zero_passthrough(self):
        image = _smooth_image()
        result = restore_frame(
            image, 0.0, center_mode="图像中心", edge_mode="内接裁剪", select_mode="最大人脸"
        )
        self.assertIs(result, image)

    def test_roundtrip_expand_then_inscribed(self):
        image = _smooth_image()
        for angle in (12.0, -25.5, 40.0):
            rectified = _rectify_simulated(image, angle, "扩展画布")
            restored = restore_frame(
                rectified, angle,
                center_mode="图像中心", edge_mode="内接裁剪", select_mode="最大人脸",
            )
            # 尺寸接近原图（内接裁剪按扩展画布算，大角度时略有出入），
            # 内容居中对齐。
            self.assertLessEqual(abs(restored.shape[0] - image.shape[0]), image.shape[0] * 0.1, angle)
            self.assertLessEqual(abs(restored.shape[1] - image.shape[1]), image.shape[1] * 0.1, angle)
            h = min(restored.shape[0], image.shape[0]) - 20
            w = min(restored.shape[1], image.shape[1]) - 20
            back = restored[
                (restored.shape[0] - h) // 2:(restored.shape[0] - h) // 2 + h,
                (restored.shape[1] - w) // 2:(restored.shape[1] - w) // 2 + w,
            ]
            orig = image[
                (image.shape[0] - h) // 2:(image.shape[0] - h) // 2 + h,
                (image.shape[1] - w) // 2:(image.shape[1] - w) // 2 + w,
            ]
            self.assertLess(np.abs(back - orig).mean(), 0.01, angle)

    def test_roundtrip_edge_replicate_center_region(self):
        image = _smooth_image()
        rectified = _rectify_simulated(image, 15.0, "边缘复制")
        restored = restore_frame(
            rectified, 15.0,
            center_mode="图像中心", edge_mode="边缘复制", select_mode="最大人脸",
        )
        self.assertEqual(restored.shape, image.shape)
        diff = np.abs(restored[30:-30, 30:-30] - image[30:-30, 30:-30])
        self.assertLess(diff.mean(), 0.01)

    def test_quarter_turn_restore(self):
        image = _smooth_image()
        for angle in (90.0, -90.0, 180.0, 97.0):
            rectified = _rectify_simulated(image, angle, "扩展画布")
            restored = restore_frame(
                rectified, angle,
                center_mode="图像中心", edge_mode="内接裁剪", select_mode="最大人脸",
            )
            self.assertLessEqual(abs(restored.shape[0] - image.shape[0]), 2, angle)
            self.assertLessEqual(abs(restored.shape[1] - image.shape[1]), 2, angle)
            h = min(restored.shape[0], image.shape[0]) - 20
            w = min(restored.shape[1], image.shape[1]) - 20
            diff = np.abs(restored[10:10 + h, 10:10 + w] - image[10:10 + h, 10:10 + w])
            self.assertLess(diff.mean(), 0.01, angle)

    def test_face_center_falls_back_when_no_face(self):
        image = _smooth_image()
        rectified = _rectify_simulated(image, 10.0, "边缘复制")
        with mock.patch.object(face_restore, "detect_landmarks", return_value=None):
            restored = restore_frame(
                rectified, 10.0,
                center_mode="人脸中心", edge_mode="边缘复制", select_mode="最大人脸",
            )
        diff = np.abs(restored[30:-30, 30:-30] - image[30:-30, 30:-30])
        self.assertLess(diff.mean(), 0.01)

    def test_face_center_uses_eye_midpoint(self):
        image = _smooth_image()
        face = types.SimpleNamespace(left_eye=(60.0, 50.0), right_eye=(100.0, 50.0))
        with mock.patch.object(face_restore, "detect_landmarks", return_value=face) as detect:
            restored = restore_frame(
                image, 10.0,
                center_mode="人脸中心", edge_mode="边缘复制", select_mode="最靠中心",
            )
        detect.assert_called_once()
        self.assertEqual(detect.call_args[0][1], "最靠中心")
        self.assertEqual(restored.shape, image.shape)


class ExecuteTests(unittest.TestCase):
    def _batch(self, count=3):
        frames = [_smooth_image() * (0.5 + 0.2 * i) for i in range(count)]
        return torch.from_numpy(np.stack(frames, axis=0))

    def test_angle_zero_returns_same_tensor(self):
        batch = self._batch(2)
        result = LNFaceRestore.execute(
            [batch], [0.0, 0.0], ["图像中心"], ["内接裁剪"], ["最大人脸"]
        )
        self.assertIs(result[0], batch)

    def test_batch_angle_list_per_frame(self):
        batch = self._batch(3)
        # is_input_list 模式：image 列表里一个批次张量，angle 列表逐帧对应，
        # 控件值也是列表。
        result = LNFaceRestore.execute(
            [batch], [0.0, 90.0, -90.0], ["图像中心"], ["扩展画布"], ["最大人脸"]
        )[0]
        self.assertEqual(result.shape[0], 3)
        # 第 0 帧角度 0，内容不变（补边对齐后中心区域一致）
        h, w = batch.shape[1], batch.shape[2]
        top = (result.shape[1] - h) // 2
        left = (result.shape[2] - w) // 2
        diff = (result[0, top:top + h, left:left + w] - batch[0]).abs().mean()
        self.assertLess(float(diff), 1e-5)
        # 90° 帧宽高互换后补边，画布至少容纳互换尺寸
        self.assertGreaterEqual(result.shape[1], w)
        self.assertGreaterEqual(result.shape[2], h)

    def test_single_angle_broadcast_and_padded_image_list(self):
        batch = self._batch(2)
        # 引擎对齐列表长度时可能重复填充同一批次张量，应去重而非翻倍帧数。
        result = LNFaceRestore.execute(
            [batch, batch], [10.0], ["图像中心"], ["边缘复制"], ["最大人脸"]
        )[0]
        self.assertEqual(result.shape, batch.shape)

    def test_direct_scalar_call(self):
        batch = self._batch(1)
        result = LNFaceRestore.execute(batch, 10.0, "图像中心", "边缘复制", "最大人脸")[0]
        self.assertEqual(result.shape, batch.shape)

    def test_invalid_choices_raise(self):
        batch = self._batch(1)
        with self.assertRaises(ValueError):
            LNFaceRestore.execute([batch], [0.0], ["不存在"], ["内接裁剪"], ["最大人脸"])
        with self.assertRaises(ValueError):
            LNFaceRestore.execute([batch], [0.0], ["图像中心"], ["不存在"], ["最大人脸"])

    def test_schema_is_input_list(self):
        _tests.skip_if_stubbed(self)
        schema = LNFaceRestore.define_schema()
        self.assertEqual(schema.node_id, "LNFaceRestore")
        self.assertTrue(schema.is_input_list)


if __name__ == "__main__":
    unittest.main()
