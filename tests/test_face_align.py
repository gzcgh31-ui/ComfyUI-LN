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


def _face(left, right, nose, area=3600.0):
    center = ((left[0] + right[0]) / 2.0, (left[1] + right[1]) / 2.0 + 10.0)
    return FaceLandmarks(area=area, center=center, left_eye=left, right_eye=right, nose=nose)


def _rotate_point(point, shape):
    _, width = shape
    x, y = point
    return y, (width - 1) - x


class _FakeDetector:
    """按原图尺寸区分目标/参考、按标记像素判定方向的假检测器。

    faces_by_shape: {(H, W): [(left, right, nose, area), ...]}，坐标为原图坐标系。
    仅当该帧内人脸正立且 |倾角|<=40° 时才「检出」，模拟 dlib 正脸检测器。
    """

    def __init__(self, faces_by_shape):
        self.faces_by_shape = faces_by_shape

    def __call__(self, gray_u8, upsample):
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
        orig_shape = (width, height) if quarter % 2 else (height, width)
        result = []
        for left, right, nose, area in self.faces_by_shape.get(orig_shape, []):
            shape = orig_shape
            pts = [left, right, nose]
            for _ in range(quarter):
                pts = [_rotate_point(p, shape) for p in pts]
                shape = (shape[1], shape[0])
            eyes = sorted(pts[:2], key=lambda p: p[0])
            face = _face(eyes[0], eyes[1], pts[2], area)
            if face_common.is_upright(face) and abs(face_common.roll_degrees(face)) <= 40.0:
                result.append(face)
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
        self._original_detector = face_common.run_detector

    def tearDown(self):
        face_common.run_detector = self._original_detector

    def _install(self, faces_by_shape):
        face_common.run_detector = _FakeDetector(faces_by_shape)

    def test_aligns_to_reference_face(self):
        target_face = ((100.0, 80.0), (160.0, 95.0), (130.0, 115.0), 3600.0)
        # 参考脸 = 目标脸经缩放 1.2、旋转 15° 并平移到 (120,110) 附近后的位置（240x240 画布内）
        theta = math.radians(15.0)
        rotation = np.array([[math.cos(theta), math.sin(theta)], [-math.sin(theta), math.cos(theta)]])
        src = np.array([target_face[0], target_face[1], target_face[2]])
        matrix_true = 1.2 * rotation
        offset_true = np.array([120.0, 110.0]) - matrix_true @ src.mean(axis=0)
        dst = src @ matrix_true.T + offset_true
        ref_face = (tuple(dst[0]), tuple(dst[1]), tuple(dst[2]), 5184.0)
        self._install({(200, 300): [target_face], (240, 240): [ref_face]})

        target = _marked_image(200, 300)
        for x, y in src:
            _draw_dot(target, x, y)
        reference = _marked_image(240, 240)
        output = face_align.LNFaceAlign.execute(
            torch.from_numpy(target[None]),
            reference_image=torch.from_numpy(reference[None]),
        )
        result = output.args[0][0].numpy()
        self.assertEqual(result.shape[:2], (240, 240))
        self.assertAlmostEqual(output.args[1][0], 1.2, places=5)
        self.assertAlmostEqual(output.args[2][0], 15.0, places=4)
        centers = _dot_centroids(result)
        self.assertEqual(len(centers), 3)
        for expected in dst:
            nearest = min(centers, key=lambda c: (c[0] - expected[0]) ** 2 + (c[1] - expected[1]) ** 2)
            self.assertAlmostEqual(nearest[0], expected[0], delta=1.5)
            self.assertAlmostEqual(nearest[1], expected[1], delta=1.5)

    def test_template_mode_places_eyes_on_template(self):
        target_face = ((100.0, 80.0), (160.0, 95.0), (130.0, 115.0), 3600.0)
        self._install({(200, 300): [target_face]})
        target = _marked_image(200, 300)
        for x, y in target_face[:3]:
            _draw_dot(target, x, y)
        output = face_align.LNFaceAlign.execute(torch.from_numpy(target[None]), align_size=256)
        result = output.args[0][0].numpy()
        self.assertEqual(result.shape[:2], (256, 256))
        centers = _dot_centroids(result)
        self.assertEqual(len(centers), 3)
        # 三点最小二乘相似变换：源/目标三角形不完全相似时关键点不会逐点精确落位，
        # 用同一变换的期望落点校验 warp 正确性；双眼中点应接近模板双眼中点。
        src_points = np.array([target_face[0], target_face[1], target_face[2]])
        template_dst = np.array(
            [(x * 255, y * 255) for x, y in face_align.TEMPLATE_POINTS], dtype=np.float64
        )
        matrix, offset, _, _ = face_align.similarity_transform(src_points, template_dst)
        expected = src_points @ matrix.T + offset
        for point in expected:
            nearest = min(centers, key=lambda c: (c[0] - point[0]) ** 2 + (c[1] - point[1]) ** 2)
            self.assertAlmostEqual(nearest[0], point[0], delta=1.5)
            self.assertAlmostEqual(nearest[1], point[1], delta=1.5)
        eye_mid_expected = template_dst[:2].mean(axis=0)
        eyes = sorted(centers, key=lambda c: c[1])[:2]
        eye_mid = ((eyes[0][0] + eyes[1][0]) / 2.0, (eyes[0][1] + eyes[1][1]) / 2.0)
        self.assertAlmostEqual(eye_mid[0], eye_mid_expected[0], delta=3.0)
        # 鼻尖参与最小二乘会把双眼中点略微拉向模板鼻位，容差放宽到 4px
        self.assertAlmostEqual(eye_mid[1], eye_mid_expected[1], delta=4.0)

    def test_sideways_target_face_aligns(self):
        sideways = ((119.0, 100.0), (119.0, 160.0), (84.0, 130.0), 3600.0)
        self._install({(300, 200): [sideways]})
        target = _marked_image(300, 200)
        for x, y in sideways[:3]:
            _draw_dot(target, x, y)
        output = face_align.LNFaceAlign.execute(torch.from_numpy(target[None]), align_size=256)
        result = output.args[0][0].numpy()
        centers = _dot_centroids(result)
        self.assertEqual(len(centers), 3)
        eyes = sorted(centers, key=lambda c: c[1])[:2]
        self.assertAlmostEqual(eyes[0][1], eyes[1][1], delta=1.0)
        self.assertAlmostEqual(abs(output.args[2][0]), 90.0, delta=1.0)

    def test_no_face_target_fits_canvas_without_transform(self):
        self._install({})
        target = _marked_image(200, 300)
        output = face_align.LNFaceAlign.execute(torch.from_numpy(target[None]), align_size=128)
        self.assertEqual(tuple(output.args[0].shape), (1, 128, 128, 3))
        self.assertEqual(output.args[1], [1.0])
        self.assertEqual(output.args[2], [0.0])

    def test_reference_without_face_raises(self):
        target_face = ((100.0, 80.0), (160.0, 95.0), (130.0, 115.0), 3600.0)
        self._install({(200, 300): [target_face]})
        with self.assertRaisesRegex(ValueError, "参考图像中未检测到人脸"):
            face_align.LNFaceAlign.execute(
                torch.from_numpy(_marked_image(200, 300)[None]),
                reference_image=torch.from_numpy(_marked_image(240, 240)[None]),
            )

    def test_custom_fill_color_fills_exposed_area(self):
        target_face = ((100.0, 80.0), (160.0, 95.0), (130.0, 115.0), 3600.0)
        self._install({(200, 300): [target_face]})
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
        target_face = ((100.0, 80.0), (160.0, 95.0), (130.0, 115.0), 3600.0)
        self._install({(200, 300): [target_face]})
        batch = torch.from_numpy(np.stack([_marked_image(200, 300), _marked_image(200, 300)]))
        output = face_align.LNFaceAlign.execute(batch, align_size=200)
        self.assertEqual(tuple(output.args[0].shape), (2, 200, 200, 3))
        self.assertEqual(len(output.args[1]), 2)
        self.assertEqual(len(output.args[2]), 2)


if __name__ == "__main__":
    unittest.main()
