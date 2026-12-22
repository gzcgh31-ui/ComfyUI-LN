import importlib
import sys
import types
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tests as _tests

_tests.install()

PACKAGE = "ln_nodes_ocr_detect_tests"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(ROOT / "nodes")]
    sys.modules[PACKAGE] = package

ocr_detect = importlib.import_module(f"{PACKAGE}.ocr_detect")
text_redraw = importlib.import_module(f"{PACKAGE}.text_redraw")


class _FakeResult:
    """RapidOCR 3.10 真实返回形状：boxes (N,4,2) ndarray，txts/scores tuple，
    无结果时三者为 None。"""

    def __init__(self, boxes, txts, scores):
        self.boxes = None if boxes is None else np.asarray(boxes, dtype=np.float32)
        self.txts = None if txts is None else tuple(txts)
        self.scores = None if scores is None else tuple(scores)


class _FakeEngine:
    def __init__(self, results):
        self.results = list(results)
        self.calls = 0

    def __call__(self, rgb):
        result = self.results[min(self.calls, len(self.results) - 1)]
        self.calls += 1
        return result


def _box(x1, y1, x2, y2):
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


class OcrDetectTests(unittest.TestCase):
    def test_format_coordinates_and_redraw_parse_compat(self):
        # 900x400 图，框像素坐标 -> 0-1000 相对坐标
        engine = _FakeEngine([
            _FakeResult(
                [_box(90, 40, 450, 120), _box(90, 200, 270, 280)],
                ["你好，世界！", "第二行。"],
                [0.99, 0.95],
            )
        ])
        image = torch.zeros(1, 400, 900, 3)
        ocr_text, mask, annotated, plain = ocr_detect.ocr_detect(image, 0.5, engine=engine)
        self.assertEqual(
            ocr_text,
            "<ref>你好，世界！</ref><box><100><100><500><300></box>\n"
            "<ref>第二行。</ref><box><100><500><300><700></box>",
        )
        # 与 文字重绘 LN解析器互通
        entries = text_redraw.parse_ocr(ocr_text)
        self.assertEqual(entries[0], ("你好，世界！", 100.0, 100.0, 500.0, 300.0))
        self.assertEqual(plain, "你好，世界！\n第二行。")
        self.assertEqual(mask.shape, (1, 400, 900))
        self.assertEqual(annotated.shape, (1, 400, 900, 3))

    def test_reading_order_sorting(self):
        # 乱序输入：第二行在前、同行右块在前
        engine = _FakeEngine([
            _FakeResult(
                [
                    _box(50, 300, 200, 360),   # 第二行
                    _box(300, 50, 500, 110),   # 第一行右
                    _box(50, 55, 280, 115),    # 第一行左
                ],
                ["第二行", "右块", "左块"],
                [0.9, 0.9, 0.9],
            )
        ])
        image = torch.zeros(1, 400, 600, 3)
        _ocr, _mask, _ann, plain = ocr_detect.ocr_detect(image, 0.5, engine=engine)
        self.assertEqual(plain, "左块\n右块\n第二行")

    def test_threshold_filter_and_empty(self):
        engine = _FakeEngine([
            _FakeResult([_box(0, 0, 100, 50), _box(0, 100, 100, 150)],
                        ["保留", "丢弃"], [0.9, 0.3]),
            _FakeResult(None, None, None),
        ])
        image = torch.zeros(2, 200, 200, 3)
        ocr_text, mask, annotated, plain = ocr_detect.ocr_detect(image, 0.5, engine=engine)
        self.assertEqual(plain, "保留")
        self.assertNotIn("丢弃", ocr_text)
        self.assertEqual(mask.shape, (2, 200, 200))
        self.assertEqual(float(mask[1].sum()), 0.0)
        self.assertEqual(annotated.shape, (2, 200, 200, 3))

    def test_mask_polygon_fill(self):
        engine = _FakeEngine([
            _FakeResult([_box(10, 10, 60, 40)], ["字"], [0.99])
        ])
        image = torch.zeros(1, 100, 100, 3)
        _ocr, mask, annotated, _plain = ocr_detect.ocr_detect(image, 0.5, engine=engine)
        self.assertEqual(float(mask[0, 25, 35]), 1.0)   # 框内
        self.assertEqual(float(mask[0, 90, 90]), 0.0)   # 框外
        # 标注图框线为红色
        self.assertGreater(float(annotated[0, 10, 35, 0]), 0.9)

    def test_batch_and_channels(self):
        engine = _FakeEngine([
            _FakeResult([_box(0, 0, 50, 50)], ["甲"], [0.9]),
            _FakeResult([_box(0, 0, 50, 50)], ["乙"], [0.9]),
        ])
        image = torch.zeros(2, 100, 100, 4)  # RGBA
        ocr_text, mask, annotated, plain = ocr_detect.ocr_detect(image, 0.5, engine=engine)
        self.assertEqual(plain, "甲\n\n乙")
        self.assertEqual(mask.shape[0], 2)
        self.assertEqual(annotated.shape, (2, 100, 100, 3))
        gray = torch.zeros(1, 100, 100, 1)
        ocr_detect.ocr_detect(gray, 0.5, engine=_FakeEngine([_FakeResult(None, None, None)]))

    def test_invalid_image(self):
        with self.assertRaises(ValueError):
            ocr_detect.ocr_detect(torch.zeros(100, 100, 3), 0.5, engine=_FakeEngine([]))

    def test_schema(self):
        _tests.skip_if_stubbed(self)
        schema = ocr_detect.LNOcrDetect.define_schema()
        self.assertEqual(schema.node_id, "LNOcrDetect")
        self.assertEqual([i.id for i in schema.inputs], ["image", "threshold"])
        self.assertEqual(
            [o.id for o in schema.outputs],
            ["ocr_text", "mask", "annotated", "plain_text"],
        )


if __name__ == "__main__":
    unittest.main()
