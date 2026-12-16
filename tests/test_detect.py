import importlib
import os
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tests as _tests

_tests.install()

PACKAGE = "ln_nodes_detect_tests"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(ROOT / "nodes")]
    sys.modules[PACKAGE] = package

detect_common = importlib.import_module(f"{PACKAGE}.detect_common")
detector_loader = importlib.import_module(f"{PACKAGE}.detector_loader")
sam_loader = importlib.import_module(f"{PACKAGE}.sam_loader")
simple_seg = importlib.import_module(f"{PACKAGE}.simple_seg_detector")

SEG = detect_common.SEG


class _FakeBox:
    def __init__(self, cls_id, conf):
        self.cls = torch.tensor(float(cls_id))
        self.conf = torch.tensor(float(conf))


class _FakeBoxes:
    def __init__(self, xyxy, classes, confs):
        self.xyxy = torch.tensor(xyxy, dtype=torch.float32).reshape(-1, 4)
        self._boxes = [_FakeBox(c, f) for c, f in zip(classes, confs)]

    def __len__(self):
        return len(self._boxes)

    def __getitem__(self, index):
        return self._boxes[index]


class _FakeYoloModel:
    """Mimics ultralytics YOLO predict output for fixed detections."""

    def __init__(self, detections, mask_shape=None):
        # detections: list of (xyxy, cls_id, conf, mask_or_None)
        self.detections = detections
        self.mask_shape = mask_shape
        self.names = {0: "face", 1: "hand"}

    def __call__(self, image, conf=0.25, device="", verbose=False, **kwargs):
        kept = [d for d in self.detections if d[2] >= conf]
        xyxy = [d[0] for d in kept]
        boxes = _FakeBoxes(xyxy, [d[1] for d in kept], [d[2] for d in kept])
        masks = None
        if kept and kept[0][3] is not None:
            data = torch.stack([torch.from_numpy(np.asarray(d[3], dtype=np.float32)) for d in kept])
            masks = SimpleNamespace(data=data)
        return [SimpleNamespace(boxes=boxes, names=self.names, masks=masks)]


def _image(h=120, w=160):
    return torch.rand(1, h, w, 3)


def _rect_mask(h, w, x1, y1, x2, y2):
    mask = np.zeros((h, w), dtype=np.float32)
    mask[y1:y2, x1:x2] = 1.0
    return mask


class CropRegionTests(unittest.TestCase):
    def test_centered_expansion(self):
        region = detect_common.make_crop_region(400, 400, [100, 100, 200, 200], 3.0)
        self.assertEqual(region, [0, 0, 300, 300])

    def test_edge_clamp_keeps_size(self):
        region = detect_common.make_crop_region(400, 400, [0, 0, 50, 50], 4.0)
        self.assertEqual(region, [0, 0, 200, 200])
        region = detect_common.make_crop_region(400, 400, [350, 350, 400, 400], 4.0)
        self.assertEqual(region, [200, 200, 400, 400])

    def test_factor_one(self):
        region = detect_common.make_crop_region(400, 300, [10, 20, 110, 120], 1.0)
        self.assertEqual(region, [10, 20, 110, 120])


class DilateTests(unittest.TestCase):
    def test_square_kernel_growth(self):
        mask = np.zeros((21, 21), dtype=np.float32)
        mask[10, 10] = 1.0
        out = detect_common.dilate_mask_np(mask, 3)
        self.assertEqual(out.sum(), 9)
        self.assertEqual(out[9:12, 9:12].sum(), 9)

    def test_erosion(self):
        mask = np.zeros((21, 21), dtype=np.float32)
        mask[9:12, 9:12] = 1.0
        out = detect_common.dilate_mask_np(mask, -3)
        self.assertEqual(out.sum(), 1)
        self.assertEqual(out[10, 10], 1.0)

    def test_zero_is_identity(self):
        mask = np.random.rand(8, 8).astype(np.float32)
        np.testing.assert_array_equal(detect_common.dilate_mask_np(mask, 0), mask)


class BBoxDetectorTests(unittest.TestCase):
    def setUp(self):
        self.model = _FakeYoloModel(
            [
                ([20, 30, 80, 90], 0, 0.9, None),
                ([100, 10, 110, 20], 1, 0.8, None),  # 10x10: dropped at drop_size=10
                ([120, 60, 150, 100], 1, 0.4, None),  # below threshold 0.5
            ]
        )
        self.detector = detect_common.LNBBoxDetector(self.model)

    def test_detect_builds_segs(self):
        image = _image()
        segs = self.detector.detect(image, 0.5, 0, 2.0, 10)
        self.assertEqual(segs[0], (120, 160))
        self.assertEqual(len(segs[1]), 1)
        seg = segs[1][0]
        self.assertEqual(seg.label, "face")
        self.assertAlmostEqual(seg.confidence, 0.9, places=5)
        # bbox 60x60, factor 2 -> 120x120 region centered on (50, 60)
        self.assertEqual(seg.crop_region, [0, 0, 120, 120])
        self.assertEqual(seg.cropped_image.shape, (1, 120, 120, 3))
        self.assertEqual(seg.cropped_mask.shape, (120, 120))
        # rectangle masks include both endpoints (61x61), like Impact's cv2.rectangle
        self.assertEqual(seg.cropped_mask[30:91, 20:81].sum(), 61 * 61)
        self.assertEqual(seg.cropped_mask.sum(), 61 * 61)
        self.assertIsNone(seg.control_net_wrapper)

    def test_drop_size_is_strict(self):
        segs = self.detector.detect(_image(), 0.5, 0, 1.0, 9)
        self.assertEqual(len(segs[1]), 2)

    def test_detect_combined(self):
        mask = self.detector.detect_combined(_image(), 0.5, 0)
        self.assertIsNotNone(mask)
        self.assertEqual(mask.shape, (120, 160))
        self.assertEqual(mask[30:91, 20:81].sum().item(), 61 * 61)

    def test_detect_combined_empty_is_none(self):
        mask = self.detector.detect_combined(_image(), 0.99, 0)
        self.assertIsNone(mask)

    def test_detailer_hook_post_detection(self):
        class Hook:
            def post_detection(self, segs):
                return segs[0], segs[1][:0]

        segs = self.detector.detect(_image(), 0.5, 0, 1.0, 10, detailer_hook=Hook())
        self.assertEqual(segs[1], [])


class SegmDetectorTests(unittest.TestCase):
    def test_segm_mask_mapping(self):
        h, w = 120, 160
        mask = _rect_mask(h, w, 30, 40, 70, 80)
        model = _FakeYoloModel([([25, 35, 75, 85], 0, 0.9, mask)])
        detector = detect_common.LNSegmDetector(model)
        segs = detector.detect(_image(h, w), 0.5, 0, 1.0, 10)
        self.assertEqual(len(segs[1]), 1)
        seg = segs[1][0]
        self.assertEqual(seg.crop_region, [25, 35, 75, 85])
        # mask inside crop: rows 5..45, cols 5..45
        self.assertAlmostEqual(float(seg.cropped_mask.sum()), 40 * 40, delta=2)

    def test_letterboxed_masks_rescaled(self):
        # masks at 192x192 for a 160x120 (WxH) image: gap removal + resize
        mask = np.zeros((192, 192), dtype=np.float32)
        mask[80:112, 80:112] = 1.0
        model = _FakeYoloModel([([60, 40, 100, 80], 0, 0.9, mask)])
        detector = detect_common.LNSegmDetector(model)
        combined = detector.detect_combined(_image(120, 160), 0.5, 0)
        self.assertEqual(combined.shape, (120, 160))
        self.assertGreater(combined.sum().item(), 100)


class SamPredictTests(unittest.TestCase):
    def test_threshold_selection_and_fallback(self):
        masks = [np.zeros((4, 4), bool), np.ones((4, 4), bool), np.zeros((4, 4), bool)]
        masks[0][0, 0] = True

        class Predictor:
            def predict(self, point_coords=None, point_labels=None, box=None):
                self.args = (point_coords, point_labels, box)
                return masks, np.array([0.95, 0.5, 0.99]), None

        predictor = Predictor()
        selected = detect_common.sam_predict(predictor, [(1, 2)], [1], [0, 0, 3, 3], 0.93)
        self.assertEqual(len(selected), 2)
        self.assertEqual(predictor.args[2].shape, (1, 4))
        selected = detect_common.sam_predict(predictor, [(1, 2)], [1], None, 0.999)
        self.assertEqual(len(selected), 1)
        self.assertIs(selected[0], masks[2])  # max-score fallback (0.99)


class _FakeSamWrapper:
    def __init__(self):
        self.calls = []

    def prepare_device(self):
        pass

    def release_device(self):
        pass

    def predict(self, image, points, plabs, bbox, threshold):
        self.calls.append((points, plabs, bbox, threshold))
        h, w = image.shape[:2]
        mask = np.zeros((h, w), dtype=bool)
        if bbox is not None:
            x1, y1, x2, y2 = (int(v) for v in bbox)
            mask[y1:y2, x1:x2] = True
        else:
            for x, y in points:
                mask[int(y) - 2 : int(y) + 3, int(x) - 2 : int(x) + 3] = True
        return [mask]


def _fake_sam():
    sam = SimpleNamespace()
    sam.sam_wrapper = _FakeSamWrapper()
    return sam


def _make_segs():
    image = _image()
    seg = SEG(
        image[:, 0:120, 0:120, :],
        _rect_mask(120, 120, 20, 30, 80, 90),
        0.9,
        [0, 0, 120, 120],
        [20, 30, 80, 90],
        "face",
        None,
    )
    return (120, 160), [seg]


class MakeSamMaskTests(unittest.TestCase):
    def test_center_hint_and_bbox_expansion(self):
        sam = _fake_sam()
        mask = detect_common.make_sam_mask(sam, _make_segs(), _image(), "center-1", 0, 0.5, 5, 0.7, "False")
        points, plabs, bbox, threshold = sam.sam_wrapper.calls[0]
        self.assertEqual(points, [(50.0, 60.0)])
        self.assertEqual(plabs, [1])
        self.assertEqual(bbox, [15, 25, 85, 95])
        self.assertEqual(mask.shape, (1, 120, 160))
        self.assertEqual(mask[0, 25:95, 15:85].sum().item(), 70 * 70)

    def test_mask_points_single_call(self):
        sam = _fake_sam()
        segs = _make_segs()
        segs[1].append(SEG(None, np.zeros((10, 10), np.float32), 0.8, [0, 0, 10, 10], [120, 10, 150, 40], "hand", None))
        detect_common.make_sam_mask(sam, segs, _image(), "mask-points", 0, 0.5, 0, 0.7, "False")
        self.assertEqual(len(sam.sam_wrapper.calls), 1)
        points, plabs, bbox, _ = sam.sam_wrapper.calls[0]
        self.assertEqual(len(points), 2)
        self.assertIsNone(bbox)

    def test_dilation_applied(self):
        sam = _fake_sam()
        mask = detect_common.make_sam_mask(sam, _make_segs(), _image(), "center-1", 3, 0.5, 0, 0.7, "False")
        # bbox mask 60x60 dilated by 3-kernel -> 62x62
        self.assertEqual(mask.sum().item(), 62 * 62)

    def test_no_segs_zero_mask(self):
        sam = _fake_sam()
        mask = detect_common.make_sam_mask(sam, ((120, 160), []), _image(), "center-1", 0, 0.5, 0, 0.7, "False")
        self.assertEqual(mask.sum().item(), 0)


class SegsPostTests(unittest.TestCase):
    def test_bitwise_and(self):
        segs = _make_segs()
        mask = torch.zeros((1, 120, 160))
        mask[0, 40:80, 30:70] = 1.0
        out = detect_common.segs_bitwise_and_mask(segs, mask)
        seg = out[1][0]
        self.assertEqual(seg.cropped_mask.sum(), 40 * 40)
        self.assertIsNone(seg.control_net_wrapper)

    def test_combined_and_batch(self):
        segs = _make_segs()
        combined = detect_common.segs_to_combined_mask(segs)
        self.assertEqual(combined.shape, (1, 120, 160))
        self.assertEqual(combined.sum().item(), 60 * 60)
        batch = detect_common.segs_to_mask_batch(segs)
        self.assertEqual(batch.shape, (1, 120, 160))
        empty = detect_common.segs_to_mask_batch(((120, 160), []))
        self.assertEqual(empty.shape, (0, 120, 160))
        mask_list = detect_common.segs_to_mask_list(segs)
        self.assertEqual(len(mask_list), 1)
        self.assertEqual(mask_list[0].shape, (1, 120, 160))
        self.assertEqual(detect_common.segs_to_mask_list(((120, 160), [])), [])

    def test_dilate_segs(self):
        out = detect_common.dilate_segs(_make_segs(), 3)
        self.assertEqual(out[1][0].cropped_mask.sum(), 62 * 62)


class SimpleSegDetectorTests(unittest.TestCase):
    def _bbox_detector(self):
        model = _FakeYoloModel([([20, 30, 80, 90], 0, 0.9, None)])
        return detect_common.LNBBoxDetector(model)

    def _run(self, **kwargs):
        defaults = dict(
            bbox_threshold=0.5,
            bbox_dilation=0,
            crop_factor=1.0,
            drop_size=10,
            sub_threshold=0.5,
            sub_dilation=0,
            sub_bbox_expansion=0,
            sam_mask_hint_threshold=0.7,
        )
        defaults.update(kwargs)
        return simple_seg.LNSimpleSegDetector.execute(self._bbox_detector(), _image(), **defaults)

    def test_bbox_only(self):
        segs, combined, batch, mask_list = self._run()
        self.assertEqual(len(segs[1]), 1)
        # crop_factor=1 crops the 61x61 rectangle mask to the 60x60 crop region
        self.assertEqual(combined.sum().item(), 60 * 60)
        self.assertEqual(batch.shape, (1, 120, 160))

    def test_sam_refines(self):
        sam = _fake_sam()
        segs, combined, _, _ = self._run(sam_model_opt=sam)
        self.assertEqual(len(sam.sam_wrapper.calls), 1)
        self.assertEqual(combined.sum().item(), 60 * 60)

    def test_batch_rejected(self):
        with self.assertRaises(ValueError):
            simple_seg.LNSimpleSegDetector.execute(
                self._bbox_detector(),
                torch.rand(2, 120, 160, 3),
                0.5, 0, 1.0, 10, 0.5, 0, 0, 0.7,
            )

    def test_no_segm_placeholder_ignored(self):
        segs, combined, _, _ = self._run(segm_detector_opt=detect_common.LNNoSegmDetector())
        self.assertEqual(combined.sum().item(), 60 * 60)

    def test_segm_same_model_fast_path(self):
        h, w = 120, 160
        mask = _rect_mask(h, w, 30, 40, 70, 80)
        model = _FakeYoloModel([([20, 30, 80, 90], 0, 0.6, mask)])
        bbox_detector = detect_common.LNBBoxDetector(model)
        segm_detector = detect_common.LNSegmDetector(model, bbox_detector)
        # bbox_threshold 0.9 would drop the box; sub_threshold 0.5 keeps it via segm
        segs, combined, _, _ = simple_seg.LNSimpleSegDetector.execute(
            bbox_detector, _image(), 0.9, 0, 1.0, 10, 0.5, 0, 0, 0.7, segm_detector_opt=segm_detector
        )
        self.assertEqual(len(segs[1]), 1)
        self.assertAlmostEqual(combined.sum().item(), 40 * 40, delta=2)

    def test_segm_refine_path(self):
        h, w = 120, 160
        mask = _rect_mask(h, w, 30, 40, 70, 80)
        segm_model = _FakeYoloModel([([20, 30, 80, 90], 0, 0.9, mask)])
        segm_detector = detect_common.LNSegmDetector(segm_model)  # own bbox_detector
        segs, combined, _, _ = self._run(segm_detector_opt=segm_detector)
        self.assertAlmostEqual(combined.sum().item(), 40 * 40, delta=2)


class LoaderTests(unittest.TestCase):
    def test_detector_loader_bbox_and_segm(self):
        fake_model = _FakeYoloModel([])
        with mock.patch.object(detector_loader, "resolve_yolo_model_path", return_value="/tmp/x.pt"), mock.patch.object(
            detector_loader, "load_yolo", return_value=fake_model
        ):
            bbox_detector, segm_detector = detector_loader.LNDetectorLoader.execute("bbox/face_yolov8m.pt")
            self.assertIsInstance(bbox_detector, detect_common.LNBBoxDetector)
            self.assertIsInstance(segm_detector, detect_common.LNNoSegmDetector)
            bbox_detector, segm_detector = detector_loader.LNDetectorLoader.execute("segm/person_yolov8m-seg.pt")
            self.assertIsInstance(segm_detector, detect_common.LNSegmDetector)
            self.assertIs(segm_detector.bbox_detector, bbox_detector)

    def test_sam_vit_kind_and_sam3(self):
        self.assertEqual(detect_common.sam_vit_kind("sam_vit_h_4b8939.pth"), "vit_h")
        self.assertEqual(detect_common.sam_vit_kind("sam_vit_l_0b3195.pth"), "vit_l")
        self.assertEqual(detect_common.sam_vit_kind("sam_vit_b_01ec64.pth"), "vit_b")
        self.assertTrue(detect_common.is_sam3("sam3.pt"))
        self.assertFalse(detect_common.is_sam3("sam_vit_b.pth"))

    def test_sam_loader_sam1_contract(self):
        fake_sam = SimpleNamespace()
        with mock.patch.object(sam_loader, "resolve_sam_model_path", return_value="/tmp/sam_vit_b.pth"), mock.patch.object(
            sam_loader, "load_sam_model", return_value=fake_sam
        ), mock.patch("os.path.getsize", return_value=1000):
            (sam,) = sam_loader.LNSamLoader.execute("sam_vit_b_01ec64.pth", "CPU")
        self.assertIs(sam, fake_sam)
        self.assertIsInstance(sam.sam_wrapper, detect_common.LNSamWrapper)
        self.assertFalse(sam.sam_wrapper.is_auto_mode)

    def test_sam_loader_sam2_lazy(self):
        with mock.patch.object(sam_loader, "resolve_sam_model_path", return_value="/tmp/sam2.1_hiera_tiny.pt"), mock.patch(
            "os.path.getsize", return_value=1000
        ):
            (sam,) = sam_loader.LNSamLoader.execute("sam2.1_hiera_tiny.pt", "AUTO")
        self.assertIsInstance(sam, detect_common.LNSam2Wrapper)
        self.assertIsNone(sam.image_predictor)

    def test_sam_loader_sam3_unavailable(self):
        with self.assertRaises(RuntimeError):
            sam_loader.LNSamLoader.execute("sam3.pt", "AUTO")


class SchemaTests(unittest.TestCase):
    def test_schemas(self):
        _tests.skip_if_stubbed(self)
        for node, node_id, input_ids, output_ids in [
            (detector_loader.LNDetectorLoader, "LNDetectorLoader", ["model_name"], ["bbox_detector", "segm_detector"]),
            (sam_loader.LNSamLoader, "LNSamLoader", ["model_name", "device_mode"], ["sam_model"]),
            (
                simple_seg.LNSimpleSegDetector,
                "LNSimpleSegDetector",
                [
                    "bbox_detector",
                    "image",
                    "bbox_threshold",
                    "bbox_dilation",
                    "crop_factor",
                    "drop_size",
                    "sub_threshold",
                    "sub_dilation",
                    "sub_bbox_expansion",
                    "sam_mask_hint_threshold",
                    "post_dilation",
                    "sam_model_opt",
                    "segm_detector_opt",
                ],
                ["segs", "combined_mask", "mask_batch", "mask_list"],
            ),
        ]:
            schema = node.define_schema()
            self.assertEqual(schema.node_id, node_id)
            self.assertEqual(schema.category, "LN/检测分割")
            self.assertEqual([item.id for item in schema.inputs], input_ids)
            self.assertEqual([item.id for item in schema.outputs], output_ids)


TEST_MODELS = Path(os.environ.get("LN_TEST_MODELS", Path.home() / "workspace" / "tools" / "testmodels"))


class RealModelSmokeTests(unittest.TestCase):
    def test_yolo_real(self):
        path = TEST_MODELS / "yolov8n.pt"
        if not path.exists():
            self.skipTest("yolov8n.pt not available")
        try:
            model = detect_common.load_yolo(str(path))
        except RuntimeError:
            self.skipTest("ultralytics not installed")
        detector = detect_common.LNBBoxDetector(model)
        try:
            segs = detector.detect(_image(), 0.5, 0, 3.0, 10)
        except RuntimeError as exc:
            # test-env torch/torchvision pairing issue (torchvision::nms missing)
            self.skipTest(f"YOLO predict unavailable in this env: {exc}")
        self.assertEqual(segs[0], (120, 160))
        self.assertIsInstance(segs[1], list)

    def test_mobile_sam_real(self):
        path = TEST_MODELS / "mobile_sam.pt"
        if not path.exists():
            self.skipTest("mobile_sam.pt not available")
        try:
            sam = detect_common.load_sam_model("vit_b", str(path))
        except RuntimeError:
            self.skipTest("segment-anything/kornia not installed")
        wrapper = detect_common.LNSamWrapper(sam, is_auto_mode=False)
        try:
            masks = wrapper.predict(detect_common.image_to_u8(_image()), [(80.0, 60.0)], [1], [40, 30, 120, 90], 0.5)
        except Exception as exc:
            self.skipTest(f"SAM predict unavailable in this env: {exc}")
        self.assertGreaterEqual(len(masks), 1)
        self.assertEqual(masks[0].shape, (120, 160))


if __name__ == "__main__":
    unittest.main()
