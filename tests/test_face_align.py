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

PACKAGE = "ln_nodes_face_align_tests"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(ROOT / "nodes")]
    sys.modules[PACKAGE] = package

face_align = importlib.import_module(f"{PACKAGE}.face_align")
face_common = importlib.import_module(f"{PACKAGE}.face_common")

FaceLandmarks = face_common.FaceLandmarks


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


def _template_face(center, scale, roll_degrees=0.0, nose_dx=0.0):
    """按 ArcFace 模板比例构造人脸（五点与模板同比例，拟合应近乎精确）。"""
    theta = math.radians(roll_degrees)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    template = np.array(face_align.TEMPLATE_POINTS) * 112.0
    origin = np.array([56.0, 72.0])
    points = []
    for point in template:
        dx, dy = (point - origin) * scale
        points.append(
            (center[0] + dx * cos_t - dy * sin_t, center[1] + dx * sin_t + dy * cos_t)
        )
    points[2] = (points[2][0] + nose_dx, points[2][1])
    contour = _ellipse_contour(center, 38.0 * scale, 48.0 * scale, roll_degrees)
    face = FaceLandmarks(
        area=face_common.polygon_area(contour),
        center=center,
        left_eye=points[0],
        right_eye=points[1],
        nose=points[2],
        box=(
            min(p[0] for p in contour),
            min(p[1] for p in contour),
            max(p[0] for p in contour),
            max(p[1] for p in contour),
        ),
        contour=contour,
        mouth_left=points[3],
        mouth_right=points[4],
        chin=(center[0], center[1] + 48.0 * scale),
        source="mediapipe",
    )
    return face._replace(roll=face_common._roll_from_points(face))


def _rotate_point(point, shape):
    _, width = shape
    x, y = point
    return y, (width - 1) - x


class _FakeMP:
    """按原图尺寸区分目标/参考、按标记像素判定方向的假 MediaPipe。

    faces_by_shape: {(H, W): [(center, rx, ry, roll), ...]}，原图坐标系。
    仅当该帧内人脸正立且 |倾角|<=40° 时才「检出」，模拟 FaceLandmarker。
    """

    def __init__(self, faces_by_shape):
        self.faces_by_shape = faces_by_shape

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
        for center, rx, ry, roll in self.faces_by_shape.get(orig_shape, []):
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


def _marked_image(height, width, channels=3):
    image = np.zeros((height, width, channels), dtype=np.float32)
    image[0, 0] = 77.0 / 255.0
    if channels in (2, 4):
        image[0, 0, -1] = 1.0
    return image


def _draw_dot(image, x, y):
    image[int(round(y)) - 1 : int(round(y)) + 2, int(round(x)) - 1 : int(round(x)) + 2] = 1.0


def _dot_centroids(image):
    mask = image[..., 0] > 0.5
    labels, count = ndimage.label(mask)
    centers = []
    for i in range(1, count + 1):
        ys, xs = np.nonzero(labels == i)
        if len(xs) >= 3:
            centers.append((float(xs.mean()), float(ys.mean())))
    return centers


def _five_dots(image, face):
    for point in (
        face.left_eye,
        face.right_eye,
        face.nose,
        face.mouth_left,
        face.mouth_right,
    ):
        _draw_dot(image, point[0], point[1])


class SimilarityTransformTests(unittest.TestCase):
    def test_recovers_known_transform(self):
        src = np.array([[100.0, 80.0], [160.0, 95.0], [130.0, 115.0]])
        theta = math.radians(20.0)
        rotation = np.array([[math.cos(theta), math.sin(theta)], [-math.sin(theta), math.cos(theta)]])
        dst = src @ (1.5 * rotation).T + np.array([30.0, -12.0])
        matrix, offset, scale, angle = face_align.similarity_transform(src, dst)
        np.testing.assert_allclose(src @ matrix.T + offset, dst, atol=1e-8)
        self.assertAlmostEqual(scale, 1.5, places=8)
        self.assertAlmostEqual(angle, 20.0, places=6)

    def test_never_reflects(self):
        src = np.array([[0.0, 0.0], [10.0, 0.0], [5.0, 8.0]])
        dst = src * np.array([-1.0, 1.0])  # 镜像目标
        matrix, _, _, _ = face_align.similarity_transform(src, dst)
        self.assertGreater(float(np.linalg.det(matrix)), 0.0)


class FaceAlignTests(unittest.TestCase):
    def setUp(self):
        self._original_mp = face_common.run_mediapipe
        self._original_load = face_common.load_mediapipe
        face_common.load_mediapipe = lambda: object()

    def tearDown(self):
        face_common.run_mediapipe = self._original_mp
        face_common.load_mediapipe = self._original_load

    def _install(self, faces_by_shape):
        face_common.run_mediapipe = _FakeMP(faces_by_shape)

    def test_aligns_to_reference_face(self):
        # 目标脸倾角 10°、轮廓半径 (40,50)；参考脸倾角 -5°、半径 (48,60)
        # （面积比 1.44 → 缩放 1.2），中心 (120,110)
        self._install(
            {
                (200, 300): [((150.0, 100.0), 40.0, 50.0, 10.0)],
                (240, 240): [((120.0, 110.0), 48.0, 60.0, -5.0)],
            }
        )
        target = _marked_image(200, 300)
        _draw_dot(target, 150.0, 100.0)
        target_face = _mp_face((150.0, 100.0), 40.0, 50.0, 10.0)
        _draw_dot(target, target_face.left_eye[0], target_face.left_eye[1])
        _draw_dot(target, target_face.right_eye[0], target_face.right_eye[1])
        reference = _marked_image(240, 240)
        output = face_align.LNFaceAlign.execute(
            torch.from_numpy(target[None]),
            reference_image=torch.from_numpy(reference[None]),
        )
        result = output.args[0][0].numpy()
        self.assertEqual(result.shape[:2], (240, 240))
        self.assertAlmostEqual(output.args[1][0], 1.2, delta=0.02)
        self.assertAlmostEqual(output.args[2][0], 15.0, delta=1.0)
        centers = _dot_centroids(result)
        self.assertEqual(len(centers), 3)
        nearest = min(centers, key=lambda c: (c[0] - 120.0) ** 2 + (c[1] - 110.0) ** 2)
        self.assertAlmostEqual(nearest[0], 120.0, delta=2.0)
        self.assertAlmostEqual(nearest[1], 110.0, delta=2.0)
        eyes = sorted([c for c in centers if c is not nearest], key=lambda c: c[0])
        eye_roll = math.degrees(math.atan2(eyes[1][1] - eyes[0][1], eyes[1][0] - eyes[0][0]))
        self.assertAlmostEqual(eye_roll, -5.0, delta=1.5)

    def test_template_mode_places_eyes_on_template(self):
        target_face = _template_face((130.0, 100.0), 1.6, roll_degrees=12.0)
        face_common.run_mediapipe = lambda rgb_u8: [target_face]
        target = _marked_image(200, 300)
        _five_dots(target, target_face)
        output = face_align.LNFaceAlign.execute(torch.from_numpy(target[None]), align_size=256)
        result = output.args[0][0].numpy()
        self.assertEqual(result.shape[:2], (256, 256))
        centers = _dot_centroids(result)
        self.assertEqual(len(centers), 5)
        src_points = face_align._five_points(target_face)
        template_dst = np.array(
            [(x * 255, y * 255) for x, y in face_align.TEMPLATE_POINTS], dtype=np.float64
        )
        matrix, offset, _, _ = face_align.similarity_transform(
            src_points, template_dst, weights=np.array(face_align.TEMPLATE_WEIGHTS)
        )
        expected = src_points @ matrix.T + offset
        for point in expected:
            nearest = min(centers, key=lambda c: (c[0] - point[0]) ** 2 + (c[1] - point[1]) ** 2)
            self.assertAlmostEqual(nearest[0], point[0], delta=1.5)
            self.assertAlmostEqual(nearest[1], point[1], delta=1.5)
        eyes = sorted(sorted(centers, key=lambda c: c[1])[:2], key=lambda c: c[0])
        self.assertAlmostEqual(eyes[0][1], eyes[1][1], delta=1.5)
        for eye, template_eye in zip(eyes, template_dst[:2]):
            self.assertAlmostEqual(eye[0], template_eye[0], delta=3.0)
            self.assertAlmostEqual(eye[1], template_eye[1], delta=3.0)

    def test_asymmetric_nose_does_not_tilt_eyes(self):
        # 鼻尖偏离中线 8px（正常解剖差异）：鼻尖权重最低，眼线应基本水平且眼位准确
        target_face = _template_face((150.0, 150.0), 2.0, roll_degrees=0.0, nose_dx=8.0)
        face_common.run_mediapipe = lambda rgb_u8: [target_face]
        target = _marked_image(300, 300)
        _five_dots(target, target_face)
        output = face_align.LNFaceAlign.execute(torch.from_numpy(target[None]), align_size=512)
        result = output.args[0][0].numpy()
        centers = _dot_centroids(result)
        self.assertEqual(len(centers), 5)
        eyes = sorted(sorted(centers, key=lambda c: c[1])[:2], key=lambda c: c[0])
        self.assertAlmostEqual(eyes[0][1], eyes[1][1], delta=2.0)
        template_dst = np.array(
            [(x * 511, y * 511) for x, y in face_align.TEMPLATE_POINTS[:2]], dtype=np.float64
        )
        for eye, template_eye in zip(eyes, template_dst):
            self.assertAlmostEqual(eye[0], template_eye[0], delta=3.0)
            self.assertAlmostEqual(eye[1], template_eye[1], delta=3.0)

    def test_sideways_target_face_aligns(self):
        self._install({(300, 200): [((100.0, 150.0), 40.0, 50.0, 90.0)]})
        target_face = _mp_face((100.0, 150.0), 40.0, 50.0, 90.0)
        target = _marked_image(300, 200)
        _five_dots(target, target_face)
        output = face_align.LNFaceAlign.execute(torch.from_numpy(target[None]), align_size=256)
        result = output.args[0][0].numpy()
        centers = _dot_centroids(result)
        self.assertEqual(len(centers), 5)
        eyes = sorted(centers, key=lambda c: c[1])[:2]
        self.assertAlmostEqual(eyes[0][1], eyes[1][1], delta=1.5)
        self.assertAlmostEqual(abs(output.args[2][0]), 90.0, delta=1.5)

    def test_no_face_target_fits_canvas_without_transform(self):
        self._install({})
        target = _marked_image(200, 300)
        output = face_align.LNFaceAlign.execute(torch.from_numpy(target[None]), align_size=128)
        self.assertEqual(tuple(output.args[0].shape), (1, 128, 128, 3))
        self.assertEqual(output.args[1], [1.0])
        self.assertEqual(output.args[2], [0.0])

    def test_reference_without_face_raises(self):
        self._install({(200, 300): [((150.0, 100.0), 40.0, 50.0, 0.0)]})
        with self.assertRaisesRegex(ValueError, "参考图像中未检测到人脸"):
            face_align.LNFaceAlign.execute(
                torch.from_numpy(_marked_image(200, 300)[None]),
                reference_image=torch.from_numpy(_marked_image(240, 240)[None]),
            )

    def test_custom_fill_color_fills_exposed_area(self):
        self._install({(200, 300): [((150.0, 100.0), 90.0, 110.0, 10.0)]})
        output = face_align.LNFaceAlign.execute(
            torch.from_numpy(_marked_image(200, 300)[None]),
            align_size=256,
            fill_mode="自定义颜色",
            fill_color="#FF0000",
        )
        result = output.args[0][0].numpy()
        corner = result[0, 0]
        self.assertAlmostEqual(float(corner[0]), 1.0, delta=0.02)
        self.assertAlmostEqual(float(corner[1]), 0.0, delta=0.02)

    def test_invalid_fill_color_raises(self):
        self._install({})
        with self.assertRaisesRegex(ValueError, "#RRGGBB"):
            face_align.LNFaceAlign.execute(
                torch.from_numpy(_marked_image(64, 64)[None]),
                fill_mode="自定义颜色",
                fill_color="red",
            )

    def test_batch_outputs_are_uniform(self):
        self._install({(200, 300): [((150.0, 100.0), 40.0, 50.0, 0.0)]})
        batch = torch.from_numpy(np.stack([_marked_image(200, 300), _marked_image(200, 300)]))
        output = face_align.LNFaceAlign.execute(batch, align_size=200)
        self.assertEqual(tuple(output.args[0].shape), (2, 200, 200, 3))
        self.assertEqual(len(output.args[1]), 2)
        self.assertEqual(len(output.args[2]), 2)


class OrientationSearchTests(unittest.TestCase):
    def setUp(self):
        self._original_mp = face_common.run_mediapipe
        self._original_load = face_common.load_mediapipe
        face_common.load_mediapipe = lambda: object()

    def tearDown(self):
        face_common.run_mediapipe = self._original_mp
        face_common.load_mediapipe = self._original_load

    def test_sideways_face_maps_back_to_original(self):
        face_common.run_mediapipe = _FakeMP({(300, 200): [((100.0, 150.0), 40.0, 50.0, 90.0)]})
        image = _marked_image(300, 200)
        face = face_common.detect_landmarks(image, "最大人脸")
        self.assertIsNotNone(face)
        self.assertAlmostEqual(face.center[0], 100.0, delta=2.0)
        self.assertAlmostEqual(face.center[1], 150.0, delta=2.0)
        self.assertAlmostEqual(face_common.roll_degrees(face), 90.0, delta=2.0)
        self.assertIsNotNone(face.contour)

    def test_upscale_retry_finds_small_face(self):
        def fake_mp(rgb_u8):
            height, width = rgb_u8.shape[:2]
            if max(height, width) >= 400:  # 只在放大后的帧上检出
                return [_mp_face((200.0, 200.0), 60.0, 75.0, 0.0)]
            return []

        face_common.run_mediapipe = fake_mp
        image = np.zeros((200, 200, 3), dtype=np.float32)
        face = face_common.detect_landmarks(image, "最大人脸")
        self.assertIsNotNone(face)
        self.assertAlmostEqual(face.center[0], 100.0, delta=2.0)
        self.assertAlmostEqual(face.center[1], 100.0, delta=2.0)


class WarpAntiAliasTests(unittest.TestCase):
    def test_downscale_warp_is_antialiased(self):
        size = 512
        yy, xx = np.mgrid[0:size, 0:size]
        image = (((xx // 8) + (yy // 8)) % 2).astype(np.float32)
        image = np.repeat(image[..., None], 3, axis=-1)
        theta = math.radians(10.0)
        rotation = np.array(
            [[math.cos(theta), math.sin(theta)], [-math.sin(theta), math.cos(theta)]]
        )
        matrix = 0.25 * rotation
        offset = np.array([64.0, 64.0]) - matrix @ np.array([256.0, 256.0])
        result = face_common.warp_affine(image, matrix, offset, 128, 128)
        k = 16
        big_matrix = k * matrix
        big_offset = k * offset + (k - 1) / 2.0
        inverse = np.linalg.inv(big_matrix)
        swap = np.array([[0.0, 1.0], [1.0, 0.0]])
        matrix_yx = swap @ inverse @ swap
        offset_xy = -inverse @ big_offset
        offset_yx = np.array([offset_xy[1], offset_xy[0]])
        big = ndimage.affine_transform(
            image[..., 0],
            matrix_yx,
            offset=offset_yx,
            output_shape=(128 * k, 128 * k),
            order=3,
            mode="nearest",
        )
        truth = big.reshape(128, k, 128, k).mean(axis=(1, 3))
        mae = float(np.abs(result[..., 0] - truth).mean())
        self.assertLess(mae, 0.02)

    def test_identity_warp_preserves_smooth_image(self):
        yy, xx = np.mgrid[0:64, 0:80]
        base = 0.5 + 0.4 * np.sin(xx / 9.0) * np.cos(yy / 7.0)
        image = np.repeat(base[..., None].astype(np.float32), 3, axis=-1)
        result = face_common.warp_affine(image, np.eye(2), np.zeros(2), 64, 80)
        np.testing.assert_allclose(result[2:-2, 2:-2], image[2:-2, 2:-2], atol=1e-3)


if __name__ == "__main__":
    unittest.main()
