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


def _ellipse_contour(center, rx, ry, roll_degrees=0.0):
    theta = math.radians(roll_degrees)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    points = []
    count = len(face_common.MP_OVAL_INDICES)
    for i in range(count):
        angle = -math.pi / 2.0 + 2.0 * math.pi * i / count
        x = rx * math.cos(angle)
        y = ry * math.sin(angle)
        points.append(
            (center[0] + x * cos_t - y * sin_t, center[1] + x * sin_t + y * cos_t)
        )
    return tuple(points)


def _mp_face(center, rx, ry, roll_degrees=0.0):
    contour = _ellipse_contour(center, rx, ry, roll_degrees)
    theta = math.radians(roll_degrees)
    cos_t, sin_t = math.cos(theta), math.sin(theta)

    def place(dx, dy):
        return (
            center[0] + dx * cos_t - dy * sin_t,
            center[1] + dx * sin_t + dy * cos_t,
        )

    face = FaceLandmarks(
        area=face_common.polygon_area(contour),
        center=center,
        left_eye=place(-0.35 * rx, -0.15 * ry),
        right_eye=place(0.35 * rx, -0.15 * ry),
        nose=place(0.0, 0.1 * ry),
        box=(
            min(p[0] for p in contour),
            min(p[1] for p in contour),
            max(p[0] for p in contour),
            max(p[1] for p in contour),
        ),
        contour=contour,
        mouth_left=place(-0.25 * rx, 0.45 * ry),
        mouth_right=place(0.25 * rx, 0.45 * ry),
        chin=place(0.0, ry),
        source="mediapipe",
    )
    return face._replace(roll=face_common._roll_from_points(face))


def _rotate_point(point, shape):
    _, width = shape
    x, y = point
    return y, (width - 1) - x


class _FakeMP:
    """按标记像素判定方向的假 MediaPipe。

    faces: 原图坐标系人脸规格 [(center, rx, ry, roll)]。
    仅当该帧内人脸正立且 |倾角|<=40° 时才「检出」，模拟 FaceLandmarker。
    """

    def __init__(self, faces):
        self.faces = faces

    def __call__(self, rgb_u8):
        height, width = rgb_u8.shape[:2]
        marker_positions = {
            (0, 0): 0,
            (height - 1, 0): 1,
            (height - 1, width - 1): 2,
            (0, width - 1): 3,
        }
        quarter = None
        for (y, x), k in marker_positions.items():
            if rgb_u8[y, x, 0] > 50:
                quarter = k
                break
        if quarter is None:
            return []
        orig_shape = (width, height) if quarter % 2 else (height, width)
        result = []
        for center, rx, ry, roll in self.faces:
            oriented_roll = roll - 90.0 * quarter
            if abs(oriented_roll) > 40.0:
                continue
            shape = orig_shape
            oriented_center = center
            for _ in range(quarter):
                oriented_center = _rotate_point(oriented_center, shape)
                shape = (shape[1], shape[0])
            oriented_rx, oriented_ry = (ry, rx) if quarter % 2 else (rx, ry)
            result.append(
                _mp_face(oriented_center, oriented_rx, oriented_ry, oriented_roll)
            )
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


TILT = math.degrees(math.atan2(15.0, 60.0))


class FaceRectifyTests(unittest.TestCase):
    def setUp(self):
        self._original_mp = face_common.run_mediapipe
        self._original_load = face_common.load_mediapipe
        face_common.load_mediapipe = lambda: object()

    def tearDown(self):
        face_common.run_mediapipe = self._original_mp
        face_common.load_mediapipe = self._original_load

    def _install(self, faces):
        face_common.run_mediapipe = _FakeMP(faces)

    def test_levels_eye_line_and_keeps_face_center(self):
        spec = ((130.0, 100.0), 88.0, 60.0, TILT)
        self._install([spec])
        face = _mp_face(*spec)
        image = _marked_image()
        for point in (face.left_eye, face.right_eye, face.nose):
            _draw_dot(image, point[0], point[1])
        result, angle = rectify_frame(
            image, center_mode="人脸中心", edge_mode="边缘复制", select_mode="最大人脸"
        )
        self.assertAlmostEqual(angle, TILT, delta=0.5)
        centers = _dot_centroids(result)
        self.assertEqual(len(centers), 3)
        eyes = sorted(centers, key=lambda c: c[1])[:2]
        self.assertAlmostEqual(eyes[0][1], eyes[1][1], delta=1.0)
        midpoint = ((eyes[0][0] + eyes[1][0]) / 2.0, (eyes[0][1] + eyes[1][1]) / 2.0)
        expected_mid = (
            (face.left_eye[0] + face.right_eye[0]) / 2.0,
            (face.left_eye[1] + face.right_eye[1]) / 2.0,
        )
        self.assertAlmostEqual(midpoint[0], expected_mid[0], delta=1.5)
        self.assertAlmostEqual(midpoint[1], expected_mid[1], delta=1.5)

    def test_sideways_photo_is_uprighted(self):
        self._install([((100.0, 150.0), 40.0, 50.0, 90.0)])
        image = _marked_image(height=300, width=200)
        result, angle = rectify_frame(
            image, center_mode="人脸中心", edge_mode="边缘复制", select_mode="最大人脸"
        )
        self.assertEqual(result.shape[:2], (200, 300))
        self.assertAlmostEqual(angle, 90.0, delta=0.5)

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
        self.assertTrue(
            (half_a + 1) * cos_t + half_b * sin_t > 149.5
            or (half_a + 1) * sin_t + half_b * cos_t > 99.5
        )
        self.assertTrue(
            half_a * cos_t + (half_b + 1) * sin_t > 149.5
            or half_a * sin_t + (half_b + 1) * cos_t > 99.5
        )

    def test_inscribed_crop_removes_replicate_smear(self):
        self._install([((130.0, 100.0), 88.0, 60.0, TILT)])
        image = _marked_image()
        image[..., 0] = np.linspace(0.0, 1.0, 300, dtype=np.float32)[None, :]
        image[0, 0, 0] = 77.0 / 255.0
        result, _ = rectify_frame(
            image, center_mode="图像中心", edge_mode="内接裁剪", select_mode="最大人脸"
        )
        self.assertLess(result.shape[1], 300)
        self.assertLess(result.shape[0], 200)

    def test_expand_canvas_grows(self):
        self._install([((130.0, 100.0), 88.0, 60.0, TILT)])
        result, _ = rectify_frame(
            _marked_image(), center_mode="图像中心", edge_mode="扩展画布", select_mode="最大人脸"
        )
        self.assertGreater(result.shape[1], 300)
        self.assertGreater(result.shape[0], 200)

    def test_alpha_is_preserved_without_color_bleed(self):
        self._install([((130.0, 100.0), 88.0, 60.0, TILT)])
        image = _marked_image(channels=4)
        image[:, :150, 0] = 1.0
        image[:, 150:, 3] = 1.0
        image[:, 150:, 2] = 1.0
        image[0, 0] = [77.0 / 255.0, 77.0 / 255.0, 77.0 / 255.0, 1.0]
        result, _ = rectify_frame(
            image, center_mode="人脸中心", edge_mode="边缘复制", select_mode="最大人脸"
        )
        transparent = result[..., 3] < 0.05
        self.assertTrue(bool(transparent.any()))
        self.assertLess(float(result[..., 0][transparent].max()), 0.35)

    def test_select_nearest_center(self):
        big_far = ((40.0, 35.0), 70.0, 80.0, TILT)
        small_center = ((150.0, 100.0), 30.0, 35.0, 0.0)
        self._install([big_far, small_center])
        _, angle = rectify_frame(
            _marked_image(), center_mode="人脸中心", edge_mode="边缘复制", select_mode="最靠中心"
        )
        self.assertAlmostEqual(angle, 0.0, delta=0.5)
        _, angle_big = rectify_frame(
            _marked_image(), center_mode="人脸中心", edge_mode="边缘复制", select_mode="最大人脸"
        )
        self.assertAlmostEqual(angle_big, TILT, delta=0.5)

    def test_batch_normalizes_sizes_and_reports_angles(self):
        self._install([((130.0, 100.0), 88.0, 60.0, TILT)])
        image = torch.from_numpy(np.stack([_marked_image(), _marked_image()]))
        output = face_rectify.LNFaceRectify.execute(
            image, enable_fix=True, center_mode="人脸中心", edge_mode="内接裁剪", select_mode="最大人脸"
        )
        result, angles = output.args[0], output.args[1]
        self.assertEqual(result.shape[0], 2)
        self.assertEqual(len(angles), 2)
        self.assertAlmostEqual(angles[0], TILT, delta=0.5)

    def test_enable_off_returns_input_unchanged(self):
        image = torch.full((1, 10, 10, 4), 1.5)
        output = face_rectify.LNFaceRectify.execute(image, enable_fix=False)
        self.assertTrue(torch.equal(output.args[0], image))
        self.assertEqual(output.args[1], [0.0])

    def test_missing_mediapipe_raises_clear_error(self):
        face_common.load_mediapipe = lambda: None
        with self.assertRaisesRegex(RuntimeError, "pip install mediapipe"):
            face_common.detect_landmarks(np.zeros((64, 64, 3), dtype=np.float32), "最大人脸")

    def test_download_mp_model_writes_file(self):
        import tempfile
        from unittest import mock

        payload = b"\x00" * 1_000_001
        import hashlib

        payload_sha = hashlib.sha256(payload).hexdigest()

        class _Response:
            def read(self):
                return payload

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "models" / "face_landmarker.task"
            with mock.patch.object(face_common.urllib.request, "urlopen", return_value=_Response()), \
                    mock.patch.object(face_common, "MP_MODEL_SHA256", payload_sha):
                result = face_common.download_mp_model(destination)
            self.assertEqual(result, destination)
            self.assertEqual(destination.stat().st_size, 1_000_001)

    def test_download_mp_model_failure_raises_clear_error(self):
        import tempfile
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "face_landmarker.task"
            with mock.patch.object(
                face_common.urllib.request, "urlopen", side_effect=OSError("no network")
            ):
                with self.assertRaisesRegex(RuntimeError, "下载失败"):
                    face_common.download_mp_model(destination)
            self.assertFalse(destination.exists())

    def test_real_mediapipe_finds_nothing_on_blank(self):
        face_common.load_mediapipe = self._original_load
        if face_common.load_mediapipe() is None:
            self.skipTest("MediaPipe unavailable in this environment")
        faces = face_common.run_mediapipe(np.zeros((64, 64, 3), dtype=np.uint8))
        self.assertEqual(faces, [])


if __name__ == "__main__":
    unittest.main()
