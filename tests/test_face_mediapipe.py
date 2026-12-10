import importlib
import math
import sys
import types
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tests as _tests

_tests.install()

PACKAGE = "ln_nodes_face_mediapipe_tests"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(ROOT / "nodes")]
    sys.modules[PACKAGE] = package

face_align = importlib.import_module(f"{PACKAGE}.face_align")
face_common = importlib.import_module(f"{PACKAGE}.face_common")

FaceLandmarks = face_common.FaceLandmarks


def _ellipse_contour(center, rx, ry, roll_degrees=0.0):
    """生成与 MP_OVAL_INDICES 顺序一致的椭圆轮廓点（像素坐标）。"""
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
    """构造带轮廓的 MediaPipe 风格人脸（眼/鼻/嘴按椭圆比例放置）。"""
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


class MpLandmarkExtractionTests(unittest.TestCase):
    def test_extracts_eyes_contour_and_roll(self):
        width = height = 400
        face = _mp_face((200.0, 200.0), 80.0, 100.0, roll_degrees=12.0)
        landmarks = [(0.5, 0.5)] * 478

        def norm(point):
            return (point[0] / (width - 1), point[1] / (height - 1))

        for index, point in zip(face_common.MP_OVAL_INDICES, face.contour):
            landmarks[index] = norm(point)
        landmarks[468] = norm(face.left_eye)
        landmarks[473] = norm(face.right_eye)
        landmarks[1] = norm(face.nose)
        landmarks[61] = norm(face.mouth_left)
        landmarks[291] = norm(face.mouth_right)
        landmarks[152] = norm(face.chin)

        faces = face_common._faces_from_mp_landmarks([landmarks], width, height)
        self.assertEqual(len(faces), 1)
        extracted = faces[0]
        self.assertEqual(extracted.source, "mediapipe")
        self.assertAlmostEqual(extracted.left_eye[0], face.left_eye[0], delta=1.0)
        self.assertAlmostEqual(extracted.right_eye[1], face.right_eye[1], delta=1.0)
        self.assertAlmostEqual(extracted.area, face.area, delta=face.area * 0.02)
        self.assertAlmostEqual(face_common.roll_degrees(extracted), 12.0, delta=1.5)

    def test_short_landmark_list_is_skipped(self):
        faces = face_common._faces_from_mp_landmarks([[(0.5, 0.5)] * 100], 100, 100)
        self.assertEqual(faces, [])


class ContourTransformTests(unittest.TestCase):
    def test_maps_center_area_and_roll_to_reference(self):
        target = _mp_face((100.0, 110.0), 40.0, 50.0, roll_degrees=10.0)
        reference = _mp_face((220.0, 180.0), 80.0, 100.0, roll_degrees=-6.0)
        matrix, offset, scale, angle = face_align.contour_transform(target, reference)
        self.assertAlmostEqual(scale, 2.0, delta=0.05)
        self.assertAlmostEqual(angle, 16.0, delta=1.0)

        def apply(point):
            p = matrix @ np.array(point) + offset
            return (float(p[0]), float(p[1]))

        mapped_center = apply(target.center)
        self.assertAlmostEqual(mapped_center[0], reference.center[0], delta=1.0)
        self.assertAlmostEqual(mapped_center[1], reference.center[1], delta=1.0)
        mapped_contour = [apply(p) for p in target.contour]
        self.assertAlmostEqual(
            face_common.polygon_area(mapped_contour), reference.area, delta=reference.area * 0.02
        )
        mapped_face = target._replace(
            left_eye=apply(target.left_eye),
            right_eye=apply(target.right_eye),
            mouth_left=apply(target.mouth_left),
            mouth_right=apply(target.mouth_right),
            contour=tuple(mapped_contour),
        )
        self.assertAlmostEqual(
            face_common._roll_from_points(mapped_face),
            face_common.roll_degrees(reference),
            delta=1.0,
        )


class AlignFrameContourTests(unittest.TestCase):
    def setUp(self):
        self._original_detect = face_align.detect_landmarks

    def tearDown(self):
        face_align.detect_landmarks = self._original_detect

    def test_reference_contour_align_moves_face_center(self):
        target = _mp_face((80.0, 80.0), 30.0, 40.0, roll_degrees=8.0)
        reference = _mp_face((160.0, 120.0), 45.0, 60.0, roll_degrees=0.0)
        face_align.detect_landmarks = lambda image, mode: target
        image = np.zeros((200, 240, 3), dtype=np.float32)
        image[78:83, 78:83] = 1.0  # 目标脸中心亮点
        result, scale, _angle = face_align.align_frame(
            image,
            {"kind": "reference", "face": reference},
            200,
            240,
            select_mode="最大人脸",
            fill_mode="边缘复制",
            fill_color=(0.0, 0.0, 0.0),
        )
        self.assertAlmostEqual(scale, 1.5, delta=0.05)
        peak = np.unravel_index(np.argmax(result[..., 0]), result.shape[:2])
        self.assertAlmostEqual(peak[1], 160, delta=3)
        self.assertAlmostEqual(peak[0], 120, delta=3)

    def test_template_five_point_places_mouth(self):
        target = _mp_face((100.0, 100.0), 50.0, 65.0, roll_degrees=0.0)
        face_align.detect_landmarks = lambda image, mode: target
        image = np.zeros((220, 220, 3), dtype=np.float32)
        for point in (
            target.left_eye,
            target.right_eye,
            target.nose,
            target.mouth_left,
            target.mouth_right,
        ):
            x, y = round(point[0]), round(point[1])
            image[y - 1 : y + 2, x - 1 : x + 2] = 1.0
        result, _, _ = face_align.align_frame(
            image,
            {"kind": "template"},
            256,
            256,
            select_mode="最大人脸",
            fill_mode="边缘复制",
            fill_color=(0.0, 0.0, 0.0),
        )
        # 模板嘴角位置（256 输出）：左嘴角约 (95, 211)
        region = result[200:222, 84:106, 0]
        self.assertGreater(float(region.max()), 0.5)


class MapBackTests(unittest.TestCase):
    def test_quarter_rotation_maps_points_and_roll(self):
        face = _mp_face((60.0, 50.0), 30.0, 40.0, roll_degrees=5.0)
        mapped = face_common._map_face_back(face, 1, (200, 160))
        expected_eye = face_common.rotate_point_cw(face.left_eye, (160, 200))
        candidates = [mapped.left_eye, mapped.right_eye]
        self.assertTrue(
            any(
                abs(p[0] - expected_eye[0]) < 1e-6 and abs(p[1] - expected_eye[1]) < 1e-6
                for p in candidates
            )
        )
        self.assertAlmostEqual(face_common.roll_degrees(mapped), 95.0, delta=2.0)
        self.assertEqual(len(mapped.contour), len(face.contour))


class UnavailableTests(unittest.TestCase):
    def test_mediapipe_unavailable_raises_clear_error(self):
        original_load = face_common.load_mediapipe
        face_common.load_mediapipe = lambda: None
        try:
            with self.assertRaisesRegex(RuntimeError, "pip install mediapipe"):
                face_common.detect_landmarks(
                    np.zeros((100, 100, 3), dtype=np.float32), "最大人脸"
                )
        finally:
            face_common.load_mediapipe = original_load


class RealMediaPipeSmokeTests(unittest.TestCase):
    def test_blank_image_returns_no_faces(self):
        if face_common.load_mediapipe() is None:
            self.skipTest("MediaPipe unavailable in this environment")
        faces = face_common.run_mediapipe(np.zeros((128, 128, 3), dtype=np.uint8))
        self.assertEqual(faces, [])



class FallbackWarningTests(unittest.TestCase):
    def test_load_failure_warns_once(self):
        import contextlib
        import io as _io

        saved = (face_common._mp_cache, face_common._mp_unavailable, face_common._mp_warned)
        face_common._mp_cache = None
        face_common._mp_unavailable = False
        face_common._mp_warned = False
        original_module = sys.modules.get("mediapipe", "missing")
        sys.modules["mediapipe"] = None  # 使 import mediapipe 抛 ImportError
        buffer = _io.StringIO()
        try:
            with contextlib.redirect_stdout(buffer):
                result = face_common.load_mediapipe()
                face_common.load_mediapipe()
        finally:
            if original_module == "missing":
                sys.modules.pop("mediapipe", None)
            else:
                sys.modules["mediapipe"] = original_module
            face_common._mp_cache, face_common._mp_unavailable, face_common._mp_warned = saved
        self.assertIsNone(result)
        output = buffer.getvalue()
        self.assertEqual(output.count("人脸节点无法运行"), 1)
        self.assertIn("pip install mediapipe", output)

if __name__ == "__main__":
    unittest.main()
