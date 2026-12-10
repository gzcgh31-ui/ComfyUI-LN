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
        self._original_mp = face_common.run_mediapipe
        face_common.run_mediapipe = lambda rgb_u8: None

    def tearDown(self):
        face_common.run_detector = self._original_detector
        face_common.run_mediapipe = self._original_mp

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
        # 加权拟合（双眼权重更高）：用同一加权变换的期望落点校验 warp 正确性，
        # 并断言双眼基本落在模板眼位、眼线基本水平。
        src_points = np.array([target_face[0], target_face[1], target_face[2]])
        template_dst = np.array(
            [(x * 255, y * 255) for x, y in face_align.TEMPLATE_POINTS[:3]], dtype=np.float64
        )
        matrix, offset, _, _ = face_align.similarity_transform(
            src_points, template_dst, weights=np.array(face_align.POINT_WEIGHTS)
        )
        expected = src_points @ matrix.T + offset
        for point in expected:
            nearest = min(centers, key=lambda c: (c[0] - point[0]) ** 2 + (c[1] - point[1]) ** 2)
            self.assertAlmostEqual(nearest[0], point[0], delta=1.5)
            self.assertAlmostEqual(nearest[1], point[1], delta=1.5)
        eyes = sorted(centers, key=lambda c: c[1])[:2]
        eyes = sorted(eyes, key=lambda c: c[0])
        self.assertAlmostEqual(eyes[0][1], eyes[1][1], delta=1.5)
        for eye, template_eye in zip(eyes, template_dst[:2]):
            self.assertAlmostEqual(eye[0], template_eye[0], delta=3.0)
            self.assertAlmostEqual(eye[1], template_eye[1], delta=3.0)

    def test_asymmetric_nose_does_not_tilt_eyes(self):
        # 鼻尖偏离双眼中线 8px（正常解剖差异）：等权拟合会把眼线带歪约 6px，
        # 双眼加权后应基本水平且眼位准确。
        target_face = ((100.0, 100.0), (200.0, 100.0), (158.0, 160.0), 10000.0)
        self._install({(300, 300): [target_face]})
        target = _marked_image(300, 300)
        for x, y in target_face[:3]:
            _draw_dot(target, x, y)
        output = face_align.LNFaceAlign.execute(torch.from_numpy(target[None]), align_size=512)
        result = output.args[0][0].numpy()
        centers = _dot_centroids(result)
        self.assertEqual(len(centers), 3)
        eyes = sorted(sorted(centers, key=lambda c: c[1])[:2], key=lambda c: c[0])
        self.assertAlmostEqual(eyes[0][1], eyes[1][1], delta=2.0)
        template_dst = np.array(
            [(x * 511, y * 511) for x, y in face_align.TEMPLATE_POINTS[:3]], dtype=np.float64
        )
        for eye, template_eye in zip(eyes, template_dst[:2]):
            self.assertAlmostEqual(eye[0], template_eye[0], delta=3.0)
            self.assertAlmostEqual(eye[1], template_eye[1], delta=3.0)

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


class WarpAntiAliasTests(unittest.TestCase):
    def test_downscale_warp_is_antialiased(self):
        # 8px 棋盘格缩小 4 倍并旋转：点采样会产生严重锯齿（MAE 约 0.16），
        # 抗锯齿重采样应接近 16 倍超采样真值。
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
        # 真值：独立实现的 16 倍超采样 + 区域平均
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


class RefineLandmarksTests(unittest.TestCase):
    def setUp(self):
        self._original_detector = face_common.run_detector
        self._original_mp = face_common.run_mediapipe
        face_common.run_mediapipe = lambda rgb_u8: None

    def tearDown(self):
        face_common.run_detector = self._original_detector
        face_common.run_mediapipe = self._original_mp

    def test_refine_maps_crop_landmarks_back(self):
        gray = np.zeros((400, 400), dtype=np.uint8)
        face = FaceLandmarks(
            area=10000.0,
            center=(200.0, 200.0),
            left_eye=(160.0, 180.0),
            right_eye=(240.0, 180.0),
            nose=(200.0, 220.0),
            box=(150.0, 150.0, 250.0, 250.0),
        )

        def fake_run_detector(crop, upsample):
            # 裁剪区 220x220 放大到 384（scale=384/220），在裁剪坐标系返回修正后的关键点
            scale = 384.0 / 220.0
            origin = 200.0 - 110.0  # x0 = y0 = 90
            def to_crop(p):
                return ((p[0] - origin) * scale, (p[1] - origin) * scale)

            return [
                FaceLandmarks(
                    area=10000.0 * scale * scale,
                    center=to_crop((202.0, 201.0)),
                    left_eye=to_crop((162.0, 181.0)),
                    right_eye=to_crop((242.0, 181.0)),
                    nose=to_crop((202.0, 221.0)),
                    box=(60.0 * scale, 60.0 * scale, 160.0 * scale, 160.0 * scale),
                )
            ]

        face_common.run_detector = fake_run_detector
        refined = face_common._refine_landmarks(gray, face)
        self.assertAlmostEqual(refined.left_eye[0], 162.0, delta=0.6)
        self.assertAlmostEqual(refined.right_eye[0], 242.0, delta=0.6)
        self.assertAlmostEqual(refined.nose[1], 221.0, delta=0.6)

    def test_refine_falls_back_when_crop_has_no_face(self):
        gray = np.zeros((400, 400), dtype=np.uint8)
        face = _face((160.0, 180.0), (240.0, 180.0), (200.0, 220.0), area=10000.0)
        face_common.run_detector = lambda crop, upsample: []
        self.assertIs(face_common._refine_landmarks(gray, face), face)


if __name__ == "__main__":
    unittest.main()
