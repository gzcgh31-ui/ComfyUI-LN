"""LN-检测加载器: YOLO detector loader (Impact Subpack behavior)."""

from __future__ import annotations

from comfy_api.latest import io

from .detect_common import (
    LNBBoxDetector,
    LNNoSegmDetector,
    LNSegmDetector,
    load_yolo,
    model_file_signature,
    resolve_yolo_model_path,
    yolo_model_choices,
)

BBoxDetectorType = io.Custom("BBOX_DETECTOR")
SegmDetectorType = io.Custom("SEGM_DETECTOR")


class LNDetectorLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LNDetectorLoader",
            display_name="LN-检测加载器",
            category="LN/检测分割",
            description=(
                "加载 YOLO 检测模型（与 Impact Pack 的 UltralyticsDetectorProvider 相同用法）："
                "模型放在 ComfyUI/models/ultralytics/bbox（检测模型）或 models/ultralytics/segm（分割模型）。"
                "bbox 模型只输出 bbox 检测器；segm 模型同时输出 bbox 与 segm 两个检测器（共用同一模型）。"
                "输出与 Impact Pack 的 BBOX_DETECTOR / SEGM_DETECTOR 类型一致，可接 Impact 的 Detailer 等节点。"
                "文件夹为空时首次运行会自动下载默认模型（人脸/手部/人体）。"
            ),
            search_aliases=["检测加载器", "YOLO", "DetectorLoader", "UltralyticsDetectorProvider"],
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=yolo_model_choices(),
                    display_name="模型",
                    tooltip="YOLO 模型文件：bbox/ 开头的是检测模型（只出框），segm/ 开头的是分割模型（出框加像素级遮罩）。模型文件放在 ComfyUI/models/ultralytics/bbox 与 models/ultralytics/segm，放入新模型后重启 ComfyUI 刷新列表。列表为空时选默认模型会在首次运行时自动下载。",
                ),
            ],
            outputs=[
                BBoxDetectorType.Output("bbox_detector", display_name="bbox检测器"),
                SegmDetectorType.Output("segm_detector", display_name="segm检测器"),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, model_name: str) -> str:
        try:
            return model_file_signature(resolve_yolo_model_path(model_name))
        except Exception:
            return model_name

    @classmethod
    def execute(cls, model_name: str):
        model_path = resolve_yolo_model_path(model_name)
        model = load_yolo(model_path)
        bbox_detector = LNBBoxDetector(model)
        if model_name.startswith("bbox"):
            return io.NodeOutput(bbox_detector, LNNoSegmDetector())
        return io.NodeOutput(bbox_detector, LNSegmDetector(model, bbox_detector))
