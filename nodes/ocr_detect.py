"""OCR检测 LN：用 RapidOCR（PP-OCR 模型，ONNX CPU 推理）识别图中文字。

主输出 OCR文本 为 <ref>文字</ref><box><x1><y1><x2><y2></box> 格式
（0-1000 相对坐标），可直接连 文字重绘 LN；另出文字遮罩、标注图
（画框+序号）和纯文本。模型随 rapidocr 包自带（PP-OCRv6 small），
首次使用无需下载；引擎进程内单例缓存。
"""

from __future__ import annotations

import numpy as np
import torch
from comfy_api.latest import io
from PIL import Image, ImageDraw

_ENGINE = None


def _get_engine():
    """懒加载 RapidOCR 引擎单例；缺依赖时给中文安装说明。"""
    global _ENGINE
    if _ENGINE is not None:
        return _ENGINE
    try:
        from rapidocr import RapidOCR
    except ImportError as error:
        raise RuntimeError(
            "OCR检测 LN 需要 rapidocr 和 onnxruntime 两个包，当前环境没有装。"
            "请用本 ComfyUI 实例的 .venv Python 安装："
            ".venv\\Scripts\\python.exe -m pip install rapidocr onnxruntime"
            "（或重新跑 LN 安装脚本，它会按 requirements 自动安装），装完重启 ComfyUI。"
        ) from error
    try:
        _ENGINE = RapidOCR()
    except Exception as error:  # onnxruntime 缺失/版本不合等
        raise RuntimeError(
            f"RapidOCR 引擎初始化失败：{error}。"
            "多半是 onnxruntime 没装或版本不兼容，请用本实例 .venv 的 Python 执行 "
            "pip install rapidocr onnxruntime 后重启 ComfyUI。"
        ) from error
    return _ENGINE


def _frame_to_uint8(frame: torch.Tensor) -> np.ndarray:
    """[H,W,C] float 0-1 -> [H,W,3] uint8 RGB（灰度展开、Alpha 丢弃）。"""
    arr = frame.detach().cpu().float().clamp(0.0, 1.0).numpy()
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.shape[-1] == 4:
        arr = arr[..., :3]
    return (arr * 255.0 + 0.5).astype(np.uint8)


def normalize_detections(boxes, txts, scores, threshold: float):
    """把 RapidOCR 返回整理成 [(四点框 ndarray(4,2), 文字, 置信度), ...]。

    真实形状（rapidocr 3.10 实测）：boxes 为 (N,4,2) float ndarray，
    txts/scores 为 tuple；无结果时三者均为 None。
    """
    if boxes is None or txts is None:
        return []
    result = []
    for box, text, score in zip(boxes, txts, scores or [1.0] * len(txts)):
        text = str(text).strip()
        if not text or float(score) < threshold:
            continue
        result.append((np.asarray(box, dtype=np.float64).reshape(4, 2), text, float(score)))
    return result


def sort_reading_order(detections):
    """按阅读顺序排序：先上后下、同行先左后右（按纵向重叠聚行）。"""
    items = []
    for box, text, score in detections:
        x1, y1 = box.min(axis=0)
        x2, y2 = box.max(axis=0)
        items.append((box, text, score, x1, y1, x2, y2))
    items.sort(key=lambda it: ((it[4] + it[6]) / 2.0, it[3]))

    lines: list[list] = []
    for item in items:
        cy = (item[4] + item[6]) / 2.0
        height = max(item[6] - item[4], 1.0)
        placed = False
        for line in lines:
            ref = line[0]
            ref_cy = (ref[4] + ref[6]) / 2.0
            ref_h = max(ref[6] - ref[4], 1.0)
            if abs(cy - ref_cy) < 0.5 * max(height, ref_h):
                line.append(item)
                placed = True
                break
        if not placed:
            lines.append([item])

    ordered = []
    for line in lines:
        line.sort(key=lambda it: it[3])
        ordered.extend(line)
    return [(it[0], it[1], it[2]) for it in ordered]


def format_ocr_text(detections, width: int, height: int) -> str:
    """格式化为 文字重绘 LN可直接吃的 <ref>/<box> 文本（0-1000 相对坐标）。"""
    lines = []
    for box, text, _score in detections:
        x1, y1 = box.min(axis=0)
        x2, y2 = box.max(axis=0)
        rx1 = int(round(min(max(x1 / width * 1000.0, 0.0), 1000.0)))
        ry1 = int(round(min(max(y1 / height * 1000.0, 0.0), 1000.0)))
        rx2 = int(round(min(max(x2 / width * 1000.0, 0.0), 1000.0)))
        ry2 = int(round(min(max(y2 / height * 1000.0, 0.0), 1000.0)))
        lines.append(f"<ref>{text}</ref><box><{rx1}><{ry1}><{rx2}><{ry2}></box>")
    return "\n".join(lines)


def _mask_and_annotated(rgb: np.ndarray, detections):
    """生成文字遮罩 [H,W] float 与标注图 [H,W,3] uint8（红框+序号）。"""
    height, width = rgb.shape[:2]
    mask_img = Image.new("L", (width, height), 0)
    mask_draw = ImageDraw.Draw(mask_img)
    annotated = Image.fromarray(rgb)
    draw = ImageDraw.Draw(annotated)
    line_w = max(2, round(min(width, height) / 400))
    for index, (box, _text, _score) in enumerate(detections, 1):
        points = [(float(x), float(y)) for x, y in box]
        mask_draw.polygon(points, fill=255)
        draw.polygon(points, outline=(255, 64, 64), width=line_w)
        label = str(index)
        tx, ty = points[0]
        ty = max(0.0, ty - 14)
        draw.rectangle([tx, ty, tx + 8 * len(label) + 4, ty + 13], fill=(255, 64, 64))
        draw.text((tx + 2, ty + 1), label, fill=(255, 255, 255))
    mask = np.asarray(mask_img, dtype=np.float32) / 255.0
    return mask, np.asarray(annotated)


def ocr_detect(image: torch.Tensor, threshold: float = 0.5, engine=None):
    """逐帧 OCR，返回 (OCR文本, 遮罩, 标注图, 纯文本)。

    批次多帧时 OCR文本/纯文本按帧拼接（帧间空行），遮罩/标注图批次对齐。
    """
    if not isinstance(image, torch.Tensor) or image.ndim != 4:
        raise ValueError("图像输入必须是形状为 [B,H,W,C] 的 IMAGE 张量")
    if image.shape[-1] not in (1, 3, 4):
        raise ValueError(f"图像通道数必须为 1、3 或 4，当前为 {image.shape[-1]}")
    threshold = min(max(float(threshold), 0.0), 1.0)
    if engine is None:
        engine = _get_engine()

    ocr_parts, text_parts, masks, annotated_frames = [], [], [], []
    for frame in image:
        rgb = _frame_to_uint8(frame)
        height, width = rgb.shape[:2]
        result = engine(rgb)
        detections = sort_reading_order(
            normalize_detections(result.boxes, result.txts, result.scores, threshold)
        )
        ocr_parts.append(format_ocr_text(detections, width, height))
        text_parts.append("\n".join(text for _box, text, _s in detections))
        mask, annotated = _mask_and_annotated(rgb, detections)
        masks.append(mask)
        annotated_frames.append(annotated)

    ocr_text = "\n\n".join(part for part in ocr_parts if part)
    plain_text = "\n\n".join(part for part in text_parts if part)
    mask_tensor = torch.from_numpy(np.stack(masks)).float()
    annotated_tensor = torch.from_numpy(np.stack(annotated_frames)).float() / 255.0
    return ocr_text, mask_tensor, annotated_tensor, plain_text


def _save_preview(image: torch.Tensor, cls) -> list[dict]:
    """把标注图保存到临时目录供节点预览（抄已验证的 ImageSaveHelper 路径）。"""
    try:
        from comfy_api.latest import ui as comfy_ui

        results = comfy_ui.ImageSaveHelper.save_images(
            image,
            filename_prefix="LNOcrDetect",
            folder_type=io.FolderType.temp,
            cls=cls,
            compress_level=1,
        )
        return [dict(result) for result in results]
    except (ImportError, AttributeError):
        pass

    import nodes as comfy_nodes

    preview_node = comfy_nodes.PreviewImage()
    return preview_node.save_images(image, "LNOcrDetect")["ui"]["images"]


class LNOcrDetect(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LNOcrDetect",
            display_name="OCR检测 LN",
            category="LN/文本",
            description=(
                "识别图中的文字（中文、英文、标点）并给出位置：OCR文本输出为 "
                "<ref>文字</ref><box>坐标</box> 格式（0-1000 相对坐标），可直接连 "
                "文字重绘 LN；另出文字遮罩、标注图（画框+序号，节点内预览）和纯文本。"
                "引擎为 RapidOCR（PP-OCR 模型，CPU 推理，模型随包自带无需下载）。"
            ),
            search_aliases=["OCR", "文字识别", "文字检测", "RapidOCR", "识别文字"],
            is_output_node=True,
            inputs=[
                io.Image.Input(
                    "image",
                    display_name="图像",
                    tooltip="要识别文字的图。批次逐帧识别，遮罩与标注图批次对齐；多帧时 OCR文本按帧拼接。",
                ),
                io.Float.Input(
                    "threshold",
                    display_name="置信度阈值",
                    default=0.5,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    tooltip="低于此置信度的识别结果丢弃：调高更干净但可能漏字，调低保留更多但可能有错字。默认 0.5；图里小字多时可降到 0.3。",
                ),
            ],
            outputs=[
                io.String.Output("ocr_text", display_name="OCR文本"),
                io.Mask.Output("mask", display_name="文字遮罩"),
                io.Image.Output("annotated", display_name="标注图"),
                io.String.Output("plain_text", display_name="纯文本"),
            ],
        )

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        threshold: float = 0.5,
    ) -> io.NodeOutput:
        ocr_text, mask, annotated, plain_text = ocr_detect(image, threshold)
        return io.NodeOutput(
            ocr_text,
            mask,
            annotated,
            plain_text,
            ui={"images": _save_preview(annotated, cls)},
        )
