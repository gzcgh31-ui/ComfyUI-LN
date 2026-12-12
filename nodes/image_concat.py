from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

import numpy as np
import torch
from PIL import Image
from comfy_api.latest import io

_LAYOUT_ALIASES = {"横向": "horizontal", "纵向": "vertical", "网格": "grid"}
_CROP_ALIASES = {
    "none": "none",
    "标准裁切": "standard",
    "居左裁切": "left",
    "居中裁切": "center",
    "居右裁切": "right",
}

# 防止超大批次/画布把内存吃满：展平后图片数与画布总像素都有硬上限。
_MAX_IMAGES = 256
_MAX_CANVAS_PIXELS = 64 * 1024 * 1024


def _parse_color(value: str) -> tuple[int, int, int]:
    text = str(value).strip().lstrip("#")
    if "%" in text:
        text = text.split("%", 1)[0]
    if len(text) >= 8:
        text = text[:6]
    if len(text) == 3:
        text = "".join(channel * 2 for channel in text)
    if len(text) != 6:
        raise ValueError("颜色必须使用 #RRGGBB 格式")
    try:
        return tuple(int(text[index : index + 2], 16) for index in (0, 2, 4))
    except ValueError as error:
        raise ValueError("颜色必须使用 #RRGGBB 格式") from error


def _normalized_item(item: torch.Tensor) -> np.ndarray:
    """把单张 [H,W,C] 张量归一化为 0–1 的 float32 数组。

    uint8 张量按 /255 换算，避免被当作 0–1 浮点再乘 255 截断成近全白；
    浮点张量钳制到 0–1；其他 dtype 先转 float32 再钳制。
    """
    item = item.detach().to(device="cpu")
    if item.dtype == torch.uint8:
        array = item.to(torch.float32).numpy() / 255.0
    elif item.is_floating_point():
        array = item.to(torch.float32).numpy()
    else:
        array = item.to(torch.float32).numpy()
    return np.clip(array, 0.0, 1.0)


def _to_rgb_image(array: np.ndarray, background: tuple[int, int, int]) -> Image.Image:
    """把归一化数组转成 RGB PIL 图；带 Alpha 的通道先合成到背景色上。"""
    channels = array.shape[-1]
    if channels == 1:
        rgb = np.repeat(array, 3, axis=-1)
    elif channels in (2, 4):
        # C=2 为灰度+Alpha，C=4 为 RGBA：透明部分显示背景色而不是黑色。
        alpha = array[..., -1:]
        foreground = np.repeat(array[..., :1], 3, axis=-1) if channels == 2 else array[..., :3]
        backdrop = np.asarray(background, dtype=np.float32) / 255.0
        rgb = foreground * alpha + backdrop * (1.0 - alpha)
    elif channels == 3:
        rgb = array
    else:
        raise ValueError(
            f"图片通道数必须为 1、2、3 或 4，当前为 {channels}"
        )
    return Image.fromarray(np.clip(rgb * 255, 0, 255).astype(np.uint8), mode="RGB")


def _tensor_images(
    inputs: Iterable[torch.Tensor],
    background: tuple[int, int, int],
) -> list[Image.Image]:
    batches = list(inputs)
    total = 0
    for batch in batches:
        if not isinstance(batch, torch.Tensor) or batch.ndim != 4:
            raise ValueError("图片输入必须是形状为 [B,H,W,C] 的 IMAGE 张量")
        total += batch.shape[0]
    if total == 0:
        raise ValueError("至少需要输入一张图片")
    if total > _MAX_IMAGES:
        raise ValueError(
            f"拼接图片总数 {total} 超过上限 {_MAX_IMAGES} 张，请减少输入批次"
        )

    images = []
    for batch in batches:
        for item in batch:
            images.append(_to_rgb_image(_normalized_item(item), background))
    return images


def _fit(image, width, height):
    scale = min(width / image.width, height / image.height)
    return image.resize(
        (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
        Image.Resampling.LANCZOS,
    )


def _cover(image, width, height):
    scale = max(width / image.width, height / image.height)
    resized = image.resize(
        (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
        Image.Resampling.LANCZOS,
    )
    left, top = (resized.width - width) // 2, (resized.height - height) // 2
    return resized.crop((left, top, left + width, top + height))


def _crop(image, size, align, vertical):
    extent = image.height if vertical else image.width
    offset = (
        0
        if align == "left"
        else extent - size
        if align == "right"
        else (extent - size) // 2
    )
    return image.crop(
        (0, offset, image.width, offset + size)
        if vertical
        else (offset, 0, offset + size, image.height)
    )


def _new_canvas(width: int, height: int, background: tuple[int, int, int]) -> Image.Image:
    if width * height > _MAX_CANVAS_PIXELS:
        raise ValueError(
            f"拼接画布尺寸 {width}×{height} 超过总像素上限 64MP，"
            "请减少图片数量、缩小图片或减小间距"
        )
    return Image.new("RGB", (width, height), background)


def compose_grid(image_batches, *, layout, crop_mode, columns, spacing, background_color):
    mode, crop = _LAYOUT_ALIASES.get(layout, layout), _CROP_ALIASES.get(crop_mode, crop_mode)
    if mode not in {"horizontal", "vertical", "grid"} or crop not in {
        "none",
        "standard",
        "left",
        "center",
        "right",
    }:
        raise ValueError("不支持的拼接方式或裁切方式")
    if not 0 <= spacing <= 1024 or not 0 <= columns <= 50:
        raise ValueError("间距或网格列数超出范围")
    if crop != "none" and mode == "grid" and columns != 1:
        raise ValueError(
            "裁切拼接只支持双图分割，不支持与网格列数不为 1 的组合；"
            "请把网格列数设为 1，或把裁切方式设为 none"
        )

    background = _parse_color(background_color)
    images = _tensor_images(image_batches, background)
    width, height = images[0].size

    if crop != "none":
        if len(images) != 2:
            raise ValueError("裁切拼接需要正好两张图片")
        first, second = _cover(images[0], width, height), _cover(images[1], width, height)
        first_align, second_align = ("left", "right") if crop == "standard" else (crop, crop)
        vertical = mode == "vertical" or (mode == "grid" and columns == 1)
        if (vertical and height < 2) or (not vertical and width < 2):
            raise ValueError("裁切拼接需要图片在分割方向上的边长至少为 2 像素")
        if vertical:
            top = height // 2
            canvas = _new_canvas(width + spacing * 2, height + spacing * 3, background)
            canvas.paste(_crop(first, top, first_align, True), (spacing, spacing))
            canvas.paste(
                _crop(second, height - top, second_align, True),
                (spacing, spacing * 2 + top),
            )
        else:
            left = width // 2
            canvas = _new_canvas(width + spacing * 3, height + spacing * 2, background)
            canvas.paste(_crop(first, left, first_align, False), (spacing, spacing))
            canvas.paste(
                _crop(second, width - left, second_align, False),
                (spacing * 2 + left, spacing),
            )
    elif mode == "horizontal":
        # 先按目标尺寸估算画布并校验，再逐张缩放，避免大图先放大拷贝后才报错。
        widths = [max(1, round(image.width * height / image.height)) for image in images]
        canvas = _new_canvas(
            sum(widths) + spacing * (len(images) + 1),
            height + spacing * 2,
            background,
        )
        prepared = [
            image.resize((target_width, height), Image.Resampling.LANCZOS)
            for image, target_width in zip(images, widths)
        ]
        x = spacing
        for image in prepared:
            canvas.paste(image, (x, spacing))
            x += image.width + spacing
    elif mode == "vertical":
        heights = [max(1, round(image.height * width / image.width)) for image in images]
        canvas = _new_canvas(
            width + spacing * 2,
            sum(heights) + spacing * (len(images) + 1),
            background,
        )
        prepared = [
            image.resize((width, target_height), Image.Resampling.LANCZOS)
            for image, target_height in zip(images, heights)
        ]
        y = spacing
        for image in prepared:
            canvas.paste(image, (spacing, y))
            y += image.height + spacing
    else:
        grid_columns = min(
            max(1, columns or math.ceil(math.sqrt(len(images)))), len(images)
        )
        rows = math.ceil(len(images) / grid_columns)
        canvas = _new_canvas(
            width * grid_columns + spacing * (grid_columns + 1),
            height * rows + spacing * (rows + 1),
            background,
        )
        prepared = [_fit(image, width, height) for image in images]
        fill = tuple(round(channel * 0.8) for channel in background)
        for index, image in enumerate(prepared):
            row, column = divmod(index, grid_columns)
            cell_x = spacing + column * (width + spacing)
            cell_y = spacing + row * (height + spacing)
            canvas.paste(fill, (cell_x, cell_y, cell_x + width, cell_y + height))
            canvas.paste(
                image,
                (
                    cell_x + (width - image.width) // 2,
                    cell_y + (height - image.height) // 2,
                ),
            )
    return torch.from_numpy((np.asarray(canvas, dtype=np.float32) / 255).copy()).unsqueeze(0)


class LNImageConcat(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        template = io.Autogrow.TemplatePrefix(
            io.Image.Input(
                "image",
                display_name="图片",
                tooltip="要拼接的图片，可连接多张；批次图片会逐张展开拼接。",
            ),
            prefix="image",
            min=1,
            max=50,
        )
        return io.Schema(
            node_id="LNImageConcat",
            display_name="LN-多图拼接",
            category="LN/图像",
            description=(
                "按横向、纵向或网格方式拼接多张图像。首张图片为尺寸基准：横向拼接把其余图片等比缩放至首图高度后横排，"
                "纵向拼接统一为首图宽度后竖排，网格拼接每格为首图尺寸、图片等比缩放居中放入。网格列数填 0 时自动计算"
                "（按图片总数平方根向上取整，尽量接近方形）。"
            ),
            inputs=[
                io.Autogrow.Input(
                    "images",
                    template=template,
                    display_name="图片组",
                    tooltip="要拼接的图片组；带透明通道的图片会先合成到背景颜色上。",
                ),
                io.Combo.Input(
                    "layout",
                    display_name="拼接方式",
                    options=["横向", "纵向", "网格"],
                    default="横向",
                    tooltip="排布方向：「横向」左右并排；「纵向」上下叠放；「网格」按网格列数排成多行多列。",
                ),
                io.Combo.Input(
                    "crop_mode",
                    display_name="裁切方式",
                    options=["none", "标准裁切", "居左裁切", "居中裁切", "居右裁切"],
                    default="none",
                    tooltip=(
                        "双图分割拼接（须正好两张图，第二张图先按首图尺寸等比放大、居中裁剪对齐）："
                        "「none」普通拼接；「标准裁切」取首图左半与次图右半拼成连续分割图（纵向时取上半与下半）；"
                        "「居左/居中/居右裁切」两张图都取对应位置的一半并排（纵向时居左=靠上、居右=靠下）。"
                        "裁切拼接与网格列数不为 1 的组合不兼容。"
                    ),
                ),
                io.Int.Input(
                    "columns",
                    display_name="网格列数",
                    tooltip="仅网格拼接时生效；0 表示自动计算列数。",
                    default=0,
                    min=0,
                    max=50,
                    step=1,
                ),
                io.Int.Input(
                    "spacing",
                    display_name="边距 / 间距",
                    tooltip="图片之间以及图片与画布边缘之间的间隔像素，用背景颜色填充。",
                    default=4,
                    min=0,
                    max=1024,
                    step=1,
                ),
                io.Color.Input(
                    "background_color",
                    display_name="背景颜色",
                    tooltip="边距/间距区域和透明区域合成时使用的填充颜色。",
                    default="#2563EB",
                ),
            ],
            outputs=[io.Image.Output("IMAGE", display_name="图像")],
        )

    @classmethod
    def execute(cls, images: Mapping[str, torch.Tensor], **kwargs):
        return io.NodeOutput(compose_grid(images.values(), **kwargs))
