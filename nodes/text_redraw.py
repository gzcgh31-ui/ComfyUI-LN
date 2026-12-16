"""LN-文字重绘：按 OCR 的 <ref>文字</ref><box>坐标</box> 把文字画回干净背景图。

坐标为 0-1000 相对值，背景图任意缩放文字都落在原处；字号按框高/框宽
自动适配，颜色可手动选或从原图按框采样，斜向文字可从原图自动估角度。
字体只列插件 fonts/ 文件夹（与 LN-文字添加一致，复用其字体逻辑）。
"""

from __future__ import annotations

import math
import re

import numpy as np
import torch
from comfy_api.latest import io
from PIL import Image, ImageDraw

from .text_adder import _font_names, _load_font, _parse_rgba

COLOR_MODES = ("手动颜色", "原图采样")
ANGLE_MODES = ("自动估角度", "不旋转")

_OCR_RE = re.compile(
    r"<ref>(.*?)</ref>\s*<box>\s*"
    r"<\s*(-?\d+(?:\.\d+)?)\s*>\s*<\s*(-?\d+(?:\.\d+)?)\s*>"
    r"\s*<\s*(-?\d+(?:\.\d+)?)\s*>\s*<\s*(-?\d+(?:\.\d+)?)\s*>\s*</box>",
    re.DOTALL,
)


def parse_ocr(ocr_text: str) -> list[tuple[str, float, float, float, float]]:
    """解析 OCR 结果，返回 [(文字, x1, y1, x2, y2), ...]，坐标为 0-1000 相对值。"""
    entries = []
    for match in _OCR_RE.finditer(str(ocr_text or "")):
        text = match.group(1).strip()
        if not text:
            continue
        x1, y1, x2, y2 = (float(match.group(i)) for i in range(2, 6))
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        entries.append((text, x1, y1, x2, y2))
    if not entries:
        raise ValueError(
            "OCR 文本里没有解析到任何条目，格式应为 "
            "<ref>文字</ref><box><x1><y1><x2><y2></box>（坐标 0-1000 相对值），"
            "多条之间可用逗号或换行分隔"
        )
    return entries


def _box_pixels(entry, width: int, height: int) -> tuple[float, float, float, float]:
    """相对坐标（0-1000）换算成某张图的像素框。"""
    _, x1, y1, x2, y2 = entry
    return (
        x1 / 1000.0 * width,
        y1 / 1000.0 * height,
        x2 / 1000.0 * width,
        y2 / 1000.0 * height,
    )


def _crop_box(image_rgb: np.ndarray, box) -> np.ndarray:
    """按像素框裁出区域（自动收进图像范围），返回 [h,w,3] float 0-1。"""
    height, width = image_rgb.shape[:2]
    x1 = max(0, int(math.floor(box[0])))
    y1 = max(0, int(math.floor(box[1])))
    x2 = min(width, int(math.ceil(box[2])))
    y2 = min(height, int(math.ceil(box[3])))
    if x2 <= x1 or y2 <= y1:
        return np.zeros((0, 0, 3), dtype=np.float32)
    return image_rgb[y1:y2, x1:x2]


def _text_mask(crop: np.ndarray) -> np.ndarray:
    """框内文字像素掩码：与背景中位色距离大的像素视为文字。"""
    if crop.size == 0:
        return np.zeros(crop.shape[:2], dtype=bool)
    pixels = crop.reshape(-1, 3)
    background = np.median(pixels, axis=0)
    distance = np.linalg.norm(pixels - background, axis=1)
    peak = float(distance.max()) if distance.size else 0.0
    if peak < 0.05:
        return np.zeros(crop.shape[:2], dtype=bool)
    return (distance > peak * 0.4).reshape(crop.shape[:2])


def sample_color(image_rgb: np.ndarray, box) -> tuple[int, int, int, int]:
    """从原图框内采样文字颜色：与背景中位色距离最大的那批像素取中位色。

    金字黑底时背景中位色是黑、距离最大的就是金色文字像素；
    抗锯齿边缘像素距离居中会被排除，取到的接近文字实色。
    """
    crop = _crop_box(image_rgb, box)
    if crop.size == 0:
        return (255, 255, 255, 255)
    pixels = crop.reshape(-1, 3)
    background = np.median(pixels, axis=0)
    distance = np.linalg.norm(pixels - background, axis=1)
    if float(distance.max()) < 0.05:
        color = background
    else:
        # 距离超过峰值一半的是文字核心像素（抗锯齿边缘在半值以下），取中位抗噪
        selected = pixels[distance > float(distance.max()) * 0.5]
        color = np.median(selected, axis=0)
    r, g, b = (int(round(float(v) * 255.0)) for v in np.clip(color, 0.0, 1.0))
    return (r, g, b, 255)


def estimate_angle(image_rgb: np.ndarray, box) -> float:
    """从原图框内文字像素估倾斜角（度，屏幕顺时针为正，即右端下沉为正）。

    对文字像素坐标做主成分分析，主轴方向即文字基线方向；
    小于 2° 视为水平返回 0。竖排文字不在估计范围内。
    """
    crop = _crop_box(image_rgb, box)
    mask = _text_mask(crop)
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        return 0.0
    points = np.stack([xs, ys], axis=1).astype(np.float64)
    points -= points.mean(axis=0)
    covariance = points.T @ points / len(points)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    axis = eigenvectors[:, int(np.argmax(eigenvalues))]
    angle = math.degrees(math.atan2(axis[1], axis[0]))
    # 主轴方向无正负，归一化到 (-45, 45]
    while angle > 45.0:
        angle -= 90.0
    while angle <= -45.0:
        angle += 90.0
    if abs(angle) < 2.0:
        return 0.0
    return float(angle)


def _stroke_width(size: int, bold: bool) -> int:
    return max(1, round(size / 24.0)) if bold else 0


def fit_font_size(text: str, box_w: float, box_h: float, font_name, bold: bool) -> int:
    """字号适配：不超过框高，且文字渲染宽度尽量填满框宽。"""
    size = max(4, int(round(box_h)))
    for _ in range(4):
        font = _load_font(font_name, size)
        width = font.getlength(text) + 2 * _stroke_width(size, bold)
        if width <= 0:
            break
        fitted = int(round(size * box_w / width))
        fitted = max(4, min(fitted, max(4, int(round(box_h)))))
        if fitted == size:
            break
        size = fitted
    return size


def _draw_entry(base: Image.Image, text: str, box, font_name, color, bold: bool, angle: float, size_scale: float) -> None:
    """把一段文字画到 RGBA 底图上：左对齐框左、垂直居中；angle 非 0 时旋转绘制。"""
    x1, y1, x2, y2 = box
    box_w, box_h = max(1.0, x2 - x1), max(1.0, y2 - y1)
    size = max(4, int(round(fit_font_size(text, box_w, box_h, font_name, bold) * size_scale)))
    font = _load_font(font_name, size)
    stroke = _stroke_width(size, bold)
    probe = ImageDraw.Draw(base)
    left, top, right, bottom = probe.textbbox((0, 0), text, font=font, stroke_width=stroke)
    text_w, text_h = right - left, bottom - top
    center_x, center_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0

    if abs(angle) < 0.5:
        probe.text(
            (x1 - left, center_y - (top + bottom) / 2.0),
            text,
            font=font,
            fill=color,
            stroke_width=stroke,
            stroke_fill=color,
        )
        return

    pad = stroke + 4
    layer = Image.new("RGBA", (text_w + pad * 2, text_h + pad * 2), (0, 0, 0, 0))
    layer_draw = ImageDraw.Draw(layer)
    layer_draw.text(
        (pad - left, pad - top),
        text,
        font=font,
        fill=color,
        stroke_width=stroke,
        stroke_fill=color,
    )
    # angle 为顺时针倾斜角，PIL rotate 正角度为逆时针，故取负
    rotated = layer.rotate(-angle, resample=Image.BICUBIC, expand=True)
    base.alpha_composite(
        rotated,
        (int(round(center_x - rotated.width / 2.0)), int(round(center_y - rotated.height / 2.0))),
    )


def _frame_to_rgba(frame: np.ndarray) -> Image.Image:
    """[H,W,C] float 0-1（C=1/2/3/4）转 PIL RGBA。"""
    channels = frame.shape[-1]
    if channels == 1:
        rgb = np.repeat(frame, 3, axis=-1)
        alpha = np.ones(frame.shape[:2] + (1,), dtype=np.float32)
    elif channels == 2:
        rgb = np.repeat(frame[..., :1], 3, axis=-1)
        alpha = frame[..., 1:2]
    elif channels == 3:
        rgb = frame
        alpha = np.ones(frame.shape[:2] + (1,), dtype=np.float32)
    else:
        rgb = frame[..., :3]
        alpha = frame[..., 3:4]
    rgba = np.concatenate([rgb, alpha], axis=-1)
    return Image.fromarray(np.round(np.clip(rgba, 0.0, 1.0) * 255.0).astype(np.uint8), "RGBA")


def _rgba_to_frame(image: Image.Image, channels: int) -> np.ndarray:
    rgba = np.asarray(image).astype(np.float32) / 255.0
    if channels == 1:
        return rgba[..., :3].mean(axis=-1, keepdims=True)
    if channels == 2:
        return np.concatenate([rgba[..., :3].mean(axis=-1, keepdims=True), rgba[..., 3:4]], axis=-1)
    if channels == 3:
        return rgba[..., :3]
    return rgba


def _to_rgb_float(image: torch.Tensor) -> np.ndarray:
    """IMAGE 张量第一帧转 [H,W,3] float（透明区按中灰合成，供采样/估角度）。"""
    frame = image.detach().to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0)[0].numpy()
    channels = frame.shape[-1]
    if channels == 1:
        return np.repeat(frame, 3, axis=-1)
    if channels == 2:
        gray = frame[..., 0] * frame[..., 1] + 0.5 * (1.0 - frame[..., 1])
        return np.repeat(gray[..., None], 3, axis=-1)
    if channels == 4:
        alpha = frame[..., 3:4]
        return frame[..., :3] * alpha + 0.5 * (1.0 - alpha)
    return frame[..., :3]


class LNTextRedraw(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        fonts = _font_names()
        return io.Schema(
            node_id="LNTextRedraw",
            display_name="LN-文字重绘",
            category="LN/文本",
            description=(
                "按 OCR 结果把文字画回干净背景图：粘贴 <ref>文字</ref><box><x1><y1><x2><y2></box> 格式"
                "（坐标 0-1000 相对值），字号按框自动适配，背景图任意缩放位置不变；"
                "颜色可手动选或连原图按框采样，斜向文字可从原图自动估角度旋转绘制。"
                "字体只列插件 fonts/ 文件夹中的字体。想要高清文字先把背景图放大再进本节点。"
            ),
            search_aliases=["文字重绘", "OCR重绘", "文字修复", "Text Redraw", "OCR"],
            inputs=[
                io.Image.Input(
                    "image",
                    display_name="背景图",
                    tooltip="没有文字的干净背景图；批次逐帧画同一份 OCR 文字，输出与输入同尺寸、保留透明通道。",
                ),
                io.String.Input(
                    "ocr_text",
                    display_name="OCR文本",
                    multiline=True,
                    default="",
                    tooltip="粘贴 OCR 提取结果，格式 <ref>文字</ref><box><x1><y1><x2><y2></box>，坐标为 0-1000 相对值；多条之间逗号或换行分隔均可。",
                ),
                io.Combo.Input(
                    "font",
                    display_name="字体",
                    options=fonts,
                    default=fonts[0],
                    tooltip="只列出插件 fonts/ 文件夹中的字体；新增字体后重启 ComfyUI 生效。fonts/ 为空时首次使用自动下载默认字体（思源黑体-常规）。原图字体不在文件夹里时只能接近，无法完全一致。",
                ),
                io.Combo.Input(
                    "color_mode",
                    display_name="颜色模式",
                    options=list(COLOR_MODES),
                    default="手动颜色",
                    tooltip="手动颜色：所有文字用下方取色器的颜色；原图采样：连上「原图」后逐框采样每段文字的原颜色（金字黑底这类自动还原）。",
                ),
                io.Color.Input(
                    "color",
                    display_name="文字颜色",
                    default="#ffffff",
                    tooltip="手动颜色模式下所有文字的颜色（取色器）；原图采样模式下不生效。",
                ),
                io.Boolean.Input(
                    "bold",
                    display_name="描边加粗",
                    default=True,
                    label_on="加粗",
                    label_off="不加粗",
                    tooltip="开启后按字号比例描边模拟粗体（原图多为粗体时开）；字体本身已是粗体时关掉。",
                ),
                io.Combo.Input(
                    "angle_mode",
                    display_name="角度模式",
                    options=list(ANGLE_MODES),
                    default="自动估角度",
                    tooltip="自动估角度：连上「原图」后从框内文字像素估倾斜角并旋转绘制（没连原图则不旋转）；不旋转：所有文字水平绘制。",
                ),
                io.Float.Input(
                    "size_scale",
                    display_name="字号微调",
                    default=1.0,
                    min=0.5,
                    max=2.0,
                    step=0.01,
                    tooltip="整体字号倍率：1 为按框自动适配；文字整体偏小调大、偏大调小。",
                ),
                io.Image.Input(
                    "original_image",
                    display_name="原图（可选）",
                    optional=True,
                    tooltip="带文字的原图：原图采样颜色和自动估角度都从它取信息，尺寸与背景图不同也可以（相对坐标换算）。手动颜色+不旋转时可不连。",
                ),
            ],
            outputs=[
                io.Image.Output("image", display_name="重绘图像", tooltip="画上文字后的图像，与背景图同尺寸。"),
            ],
        )

    @classmethod
    def execute(
        cls,
        image,
        ocr_text="",
        font=None,
        color_mode="手动颜色",
        color="#ffffff",
        bold=True,
        angle_mode="自动估角度",
        size_scale=1.0,
        original_image=None,
    ) -> io.NodeOutput:
        if color_mode not in COLOR_MODES:
            raise ValueError(f"颜色模式必须是 {COLOR_MODES} 之一，当前为 {color_mode!r}")
        if angle_mode not in ANGLE_MODES:
            raise ValueError(f"角度模式必须是 {ANGLE_MODES} 之一，当前为 {angle_mode!r}")
        if not isinstance(image, torch.Tensor) or image.ndim != 4:
            raise ValueError("背景图必须是 [B,H,W,C] 的 IMAGE 张量")
        if image.shape[-1] not in (1, 2, 3, 4):
            raise ValueError(f"背景图通道数必须是 1/2/3/4，当前为 {image.shape[-1]}")
        entries = parse_ocr(ocr_text)
        if color_mode == "原图采样" and original_image is None:
            raise ValueError("颜色模式选了「原图采样」但没有连接原图：请把带文字的原图连到「原图（可选）」，或改用手动颜色")

        original_rgb = _to_rgb_float(original_image) if original_image is not None else None
        manual_color = _parse_rgba(color, default=(255, 255, 255, 255))

        # 每段文字的颜色/角度只算一次（与背景帧无关）
        styles = []
        for entry in entries:
            entry_color = manual_color
            angle = 0.0
            if original_rgb is not None:
                orig_box = _box_pixels(entry, original_rgb.shape[1], original_rgb.shape[0])
                if color_mode == "原图采样":
                    entry_color = sample_color(original_rgb, orig_box)
                if angle_mode == "自动估角度":
                    angle = estimate_angle(original_rgb, orig_box)
            styles.append((entry_color, angle))

        frames = image.detach().to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0).numpy()
        channels = frames.shape[-1]
        height, width = frames.shape[1], frames.shape[2]
        results = []
        for frame in frames:
            base = _frame_to_rgba(frame)
            for entry, (entry_color, angle) in zip(entries, styles):
                box = _box_pixels(entry, width, height)
                _draw_entry(base, entry[0], box, font, entry_color, bool(bold), angle, float(size_scale))
            results.append(_rgba_to_frame(base, channels))
        stacked = np.stack(results, axis=0).astype(np.float32)
        return io.NodeOutput(torch.from_numpy(np.ascontiguousarray(stacked)))
