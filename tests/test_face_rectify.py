import importlib
import math
import sys
import types
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tests as _tests

_tests.install()

PACKAGE = "ln_nodes_face_rectify_tests"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(ROOT / "nodes")]
    sys.modules[PACKAGE] = package

face_rectify = importlib.import_module(f"{PACKAGE}.face_rectify")
face_common = importlib.import_module(f"{PACKAGE}.face_common")

FaceLandmarks = face_common.FaceLandmarks
rectify_frame = face_rectify.rectify_frame


def _face(left, right, nose, area=3600.0):
    center = ((left[0] + right[0]) / 2.0, (left[1] + right[1]) / 2.0 + 10.0)
    return FaceLandmarks(area=area, center=center, left_eye=left, right_eye=right, nose=nose)


def _rotate_point(point, shape):
    _, width = shape
    x, y = point
    return y, (width - 1) - x


class _FakeDetector:
    """按标记像素判定当前方向、按 HOG 式门限决定是否检出的假检测器。

    原图左上角放一个 77 的标记像素；np.rot90 后标记位置随方向变化，
    据此还原方向 k，再把原图坐标系的关键点映射到当前帧。
    仅当该帧内人脸正立且 |倾角|<=40° 时才「检出」，模拟 dlib 正脸检测器。
    """

    def __init__(self, faces_by_original):
        # faces_by_original: 原图坐标系下的人脸列表 [(left, right, nose, area)]
        self.faces = faces_by_original
        self.calls = []

    def __call__(self, gray_u8, upsample):
        self.calls.append(upsample)
        height, width = gray_u8.shape
        marker_positions = {
            (0, 0): 0,
            (height - 1, 0): 1,
            (height - 1, width - 1): 2,
            (0, width - 1): 3,
        }
        quarter = None
        for (y, x), k in marker_positions.items():
            if gray_u8[y, x] == 77:
                quarter = k
                break
        if quarter is None:
            return []
        # 原图 shape：quarter 为奇数时宽高互换
        orig_shape = (width, height) if quarter % 2 else (height, width)
        result = []
        for left, right, nose, area in self.faces:
            shape = orig_shape
            pts = [left, right, nose]
            for _ in range(quarter):
                pts = [_rotate_point(p, shape) for p in pts]
                shape = (shape[1], shape[0])
            # 按图像左右排序眼睛
            eyes = sorted(pts[:2], key=lambda p: p[0])
            face = _face(eyes[0], eyes[1], pts[2], area)
            roll = face_common.roll_degrees(face)
            if face_common.is_upright(face) and abs(roll) <= 40.0:
                result.append(face)
        return result


def _marked_image(height=200, width=300, channels=3):
    image = np.zeros((height, width, channels), dtype=np.float32)
    image[0, 0] = 77.0 / 255.0
    if channels in (2, 4):
        image[0, 0, -1] = 1.0
    return image


def _draw_dot(image, x, y, value=1.0):
    image[int(round(y)) - 1 : int(round(y)) + 2, int(round(x)) - 1 : int(round(x)) + 2] = value


def _dot_centroids(image):
    mask = image[..., 0] > 0.5
    labels, count = ndimage.label(mask)
    centers = []
    for i in range(1, count + 1):
        ys, xs = np.nonzero(labels == i)
        if len(xs) >= 3:
            centers.append((float(xs.mean()), float(ys.mean())))
    return centers


class FaceRectifyTests(unittest.TestCase):
    def setUp(self):
        self._original_detector = face_common.run_detector
        self._original_mp = face_common.run_mediapipe
        face_common.run_mediapipe = lambda rgb_u8: None

    def tearDown(self):
        face_common.run_detector = self._original_detector
        face_common.run_mediapipe = self._original_mp

    def _install(self, faces):
        fake = _FakeDetector(faces)
        face_common.run_detector = fake
        return fake

    def test_levels_eye_line_and_keeps_face_center(self):
        left, right, nose = (100.0, 80.0), (160.0, 95.0), (130.0, 115.0)
        self._install([(left, right, nose, 3600.0)])
        image = _marked_image()
        for x, y in (left, right, nose):
            _draw_dot(image, x, y)
        result, angle = rectify_frame(
            image, center_mode="人脸中心", edge_mode="边缘复制", select_mode="最大人脸"
        )
        self.assertAlmostEqual(angle, math.degrees(math.atan2(15.0, 60.0)), places=4)
        centers = _dot_centroids(result)
        self.assertEqual(len(centers), 3)
        eyes = sorted(centers, key=lambda c: c[1])[:2]
        self.assertAlmostEqual(eyes[0][1], eyes[1][1], delta=1.0)
        midpoint = ((eyes[0][0] + eyes[1][0]) / 2.0, (eyes[0][1] + eyes[1][1]) / 2.0)
        self.assertAlmostEqual(midpoint[0], 130.0, delta=1.5)
        self.assertAlmostEqual(midpoint[1], 87.5, delta=1.5)

    def test_sideways_photo_is_uprighted(self):
        # 原图坐标系（300 高 x 200 宽）里人脸横置：眼睛竖排
        left, right, nose = (119.0, 100.0), (119.0, 160.0), (84.0, 130.0)
        self._install([(left, right, nose, 3600.0)])
        image = _marked_image(height=300, width=200)
        result, angle = rectify_frame(
            image, center_mode="人脸中心", edge_mode="边缘复制", select_mode="最大人脸"
        )
        self.assertEqual(result.shape[:2], (200, 300))
        self.assertAlmostEqual(angle, 90.0, delta=1e-6)

    def test_no_face_passthrough_is_exact(self):
        self._install([])
        image = _marked_image(channels=4)
        image[..., 3] = 0.7
        image[10:20, 10:20, 0] = 0.3
        result, angle = rectify_frame(
            image, center_mode="人脸中心", edge_mode="内接裁剪", select_mode="最大人脸"
        )
        self.assertTrue(np.array_equal(result, image))
        self.assertEqual(angle, 0.0)

    def test_inscribed_rect_is_inside_rotated_polygon(self):
        half_a, half_b = face_rectify._inscribed_half_extents(149.5, 99.5, 10.0)
        theta = math.radians(10.0)
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        self.assertLessEqual(half_a * cos_t + half_b * sin_t, 149.5 + 1e-9)
        self.assertLessEqual(half_a * sin_t + half_b * cos_t, 99.5 + 1e-9)
        # 再放大任一边都会越界（面积最大性）
        self.assertTrue(
            (half_a + 1) * cos_t + half_b * sin_t > 149.5
            or (half_a + 1) * sin_t + half_b * cos_t > 99.5
        )
        self.assertTrue(
            half_a * cos_t + (half_b + 1) * sin_t > 149.5
            or half_a * sin_t + (half_b + 1) * cos_t > 99.5
        )

    def test_inscribed_crop_removes_replicate_smear(self):
        left, right, nose = (100.0, 80.0), (160.0, 95.0), (130.0, 115.0)
        self._install([(left, right, nose, 3600.0)])
        image = _marked_image()
        image[..., 0] = np.linspace(0.0, 1.0, 300, dtype=np.float32)[None, :]
        image[0, 0, 0] = 77.0 / 255.0
        result, _ = rectify_frame(
            image, center_mode="图像中心", edge_mode="内接裁剪", select_mode="最大人脸"
        )
        self.assertLess(result.shape[1], 300)
        self.assertLess(result.shape[0], 200)

    def test_expand_canvas_grows(self):
        left, right, nose = (100.0, 80.0), (160.0, 95.0), (130.0, 115.0)
        self._install([(left, right, nose, 3600.0)])
        result, _ = rectify_frame(
            _marked_image(), center_mode="图像中心", edge_mode="扩展画布", select_mode="最大人脸"
        )
        self.assertGreater(result.shape[1], 300)
        self.assertGreater(result.shape[0], 200)

    def test_alpha_is_preserved_without_color_bleed(self):
        left, right, nose = (100.0, 80.0), (160.0, 95.0), (130.0, 115.0)
        self._install([(left, right, nose, 3600.0)])
        image = _marked_image(channels=4)
        image[:, :150, 0] = 1.0  # 左半红色但全透明
        image[:, 150:, 3] = 1.0
        image[:, 150:, 2] = 1.0  # 右半蓝色不透明
        image[0, 0] = [77.0 / 255.0, 77.0 / 255.0, 77.0 / 255.0, 1.0]
        result, _ = rectify_frame(
            image, center_mode="人脸中心", edge_mode="边缘复制", select_mode="最大人脸"
        )
        transparent = result[..., 3] < 0.05
        self.assertTrue(bool(transparent.any()))
        # 左半透明区的红色（1.0）不得渗入；0.35 上限容忍标记像素自身的灰色（77/255）
        self.assertLess(float(result[..., 0][transparent].max()), 0.35)

    def test_select_nearest_center(self):
        big_far = ((20.0, 20.0), (60.0, 30.0), (40.0, 45.0), 9000.0)
        small_center = ((130.0, 90.0), (170.0, 90.0), (150.0, 115.0), 1000.0)
        self._install([big_far, small_center])
        _, angle = rectify_frame(
            _marked_image(), center_mode="人脸中心", edge_mode="边缘复制", select_mode="最靠中心"
        )
        self.assertAlmostEqual(angle, 0.0, delta=1e-6)
        _, angle_big = rectify_frame(
            _marked_image(), center_mode="人脸中心", edge_mode="边缘复制", select_mode="最大人脸"
        )
        self.assertAlmostEqual(angle_big, math.degrees(math.atan2(10.0, 40.0)), places=4)

    def test_batch_normalizes_sizes_and_reports_angles(self):
        left, right, nose = (100.0, 80.0), (160.0, 95.0), (130.0, 115.0)
        self._install([(left, right, nose, 3600.0)])
        image = torch.from_numpy(np.stack([_marked_image(), _marked_image()]))
        output = face_rectify.LNFaceRectify.execute(
            image, enable_fix=True, center_mode="人脸中心", edge_mode="内接裁剪", select_mode="最大人脸"
        )
        result, angles = output.args[0], output.args[1]
        self.assertEqual(result.shape[0], 2)
        self.assertEqual(len(angles), 2)
        self.assertAlmostEqual(angles[0], math.degrees(math.atan2(15.0, 60.0)), places=4)

    def test_enable_off_returns_input_unchanged(self):
        image = torch.full((1, 10, 10, 4), 1.5)
        output = face_rectify.LNFaceRectify.execute(image, enable_fix=False)
        self.assertTrue(torch.equal(output.args[0], image))
        self.assertEqual(output.args[1], [0.0])

    def test_missing_dlib_raises_clear_error(self):
        original_cache = face_common._detector_cache
        original_module = sys.modules.get("dlib")
        face_common._detector_cache = None
        sys.modules["dlib"] = None
        try:
            with self.assertRaisesRegex(RuntimeError, "pip install dlib-bin"):
                face_common.load_detector()
        finally:
            face_common._detector_cache = original_cache
            if original_module is None:
                sys.modules.pop("dlib", None)
            else:
                sys.modules["dlib"] = original_module

    def test_download_model_writes_decompressed_file(self):
        import bz2
        import tempfile
        from unittest import mock

        payload = bz2.compress(b"\x00" * 1_000_001)

        class _Response:
            def read(self):
                return payload

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "models" / "shape_predictor_5_face_landmarks.dat"
            with mock.patch.object(face_common.urllib.request, "urlopen", return_value=_Response()):
                result = face_common.download_model(destination)
            self.assertEqual(result, destination)
            self.assertEqual(destination.stat().st_size, 1_000_001)

    def test_download_model_failure_raises_clear_error(self):
        import tempfile
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "shape_predictor_5_face_landmarks.dat"
            with mock.patch.object(
                face_common.urllib.request, "urlopen", side_effect=OSError("no network")
            ):
                with self.assertRaisesRegex(RuntimeError, "下载失败"):
                    face_common.download_model(destination)
            self.assertFalse(destination.exists())

    def test_real_detector_loads_and_finds_nothing_on_blank(self):
        try:
            import dlib  # noqa: F401
        except ImportError:
            self.skipTest("dlib not installed")
        faces = face_common.run_detector(np.zeros((64, 64), dtype=np.uint8), 0)
        self.assertEqual(faces, [])


if __name__ == "__main__":
    unittest.main()
