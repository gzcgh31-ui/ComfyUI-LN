from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from comfy_api.latest import io
from scipy import ndimage

from .mask_crop import (
    MAX_CANVAS_PIXELS,
    MAX_CROP_DIMENSION,
    MAX_EXPAND_PIXELS,
    MAX_FEATHER_PIXELS,
    StitcherType,
    _dilate_mask,
    _normalize_image,
    _normalize_mask,
    _resize_image,
    _resize_mask,
)


# 颜色匹配的容差：只采信轻微偏色的像素，避免把重绘改动本身当成色差
CHANNEL_TOLERANCE = 32.0 / 255.0
LUMA_TOLERANCE = 32.0 / 255.0
MAX_GAIN = 1.25
MIN_GAIN = 0.8
MAX_OFFSET = 0.12
MAX_COLOR_SAMPLE_SIDE = 256


def _to_number(value: Any, key: str) -> int:
    """把外部传入的一个数值转成整数，兼容张量、NumPy 标量与字符串。"""
    if value is None or isinstance(value, bool):
        raise ValueError(f"边界框的 '{key}' 不是有效数值：{value!r}")
    item = getattr(value, "item", None)
    if callable(item):
        try:
            value = item()
        except Exception as error:
            raise ValueError(f"边界框的 '{key}' 不是单个数值：{value!r}") from error
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"边界框的 '{key}' 不是有效数值：{value!r}") from error
    if not math.isfinite(number):
        raise ValueError(f"边界框的 '{key}' 不是有限数值：{value!r}")
    return int(round(number))


def _first_item(value: Any) -> Any:
    """拼接器里的坐标按图批次存成列表，这里取第一项。"""
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) == 0:
            raise ValueError("拼接器的坐标列表为空，请检查「LN-遮罩裁剪」是否正常执行")
        return value[0]
    return value


def read_stitcher_region(stitcher: Any) -> tuple[int, int, int, int]:
    """从拼接器读出裁剪区域在**原图**上的位置。"""
    if not isinstance(stitcher, Mapping):
        raise TypeError(
            "拼接器必须是「LN-遮罩裁剪」或 Inpaint Crop 输出的字典，"
            f"当前收到 {type(stitcher).__name__}"
        )

    # 本插件自己的拼接器直接存原图坐标
    if {"crop_x", "crop_y", "crop_width", "crop_height"} <= set(stitcher):
        region = (
            _to_number(_first_item(stitcher["crop_x"]), "crop_x"),
            _to_number(_first_item(stitcher["crop_y"]), "crop_y"),
            _to_number(_first_item(stitcher["crop_width"]), "crop_width"),
            _to_number(_first_item(stitcher["crop_height"]), "crop_height"),
        )
    else:
        # 第三方拼接器：画布坐标减去「画布到原图」的偏移
        keys = (
            "cropped_to_canvas_x",
            "cropped_to_canvas_y",
            "cropped_to_canvas_w",
            "cropped_to_canvas_h",
        )
        missing = [key for key in keys if key not in stitcher]
        if missing:
            raise ValueError(f"拼接器缺少 {', '.join(missing)}，请连接正确的拼接器输出")
        offset_x = _to_number(_first_item(stitcher.get("canvas_to_orig_x", 0)), "canvas_to_orig_x")
        offset_y = _to_number(_first_item(stitcher.get("canvas_to_orig_y", 0)), "canvas_to_orig_y")
        region = (
            _to_number(_first_item(stitcher[keys[0]]), keys[0]) - offset_x,
            _to_number(_first_item(stitcher[keys[1]]), keys[1]) - offset_y,
            _to_number(_first_item(stitcher[keys[2]]), keys[2]),
            _to_number(_first_item(stitcher[keys[3]]), keys[3]),
        )

    if region[2] <= 0 or region[3] <= 0:
        raise ValueError(f"拼接器的裁剪区域宽高必须大于 0，当前为 {region[2]}x{region[3]}")
    return region


def read_stitcher_mask(stitcher: Any) -> torch.Tensor | None:
    """从拼接器取出混合遮罩，兼容两种键名。

    值为逐帧列表时逐帧规范化后拼成批张量，而不是只取第一帧。
    """
    if not isinstance(stitcher, Mapping):
        return None
    for key in ("crop_mask", "cropped_mask_for_blend"):
        if key not in stitcher:
            continue
        value = stitcher[key]
        if isinstance(value, torch.Tensor):
            return _normalize_mask(value)
        if isinstance(value, (list, tuple)):
            frames = [_normalize_mask(item) for item in value if isinstance(item, torch.Tensor)]
            if not frames:
                continue
            height, width = frames[0].shape[1:3]
            frames = [
                frame if frame.shape[1:3] == (height, width) else _resize_mask(frame, width, height)
                for frame in frames
            ]
            return torch.cat(frames, dim=0)
    return None


def resolve_base_image(stitcher: Any, background_image: torch.Tensor | None) -> torch.Tensor:
    """决定贴回的底图。

    默认用拼接器里随裁剪一起带出来的原图；连接了「背景图像」就用它替换，
    并按原图尺寸缩放，保证贴回坐标仍然成立。
    """
    original = None
    if isinstance(stitcher, Mapping):
        value = stitcher.get("original_image")
        if isinstance(value, torch.Tensor):
            original = _normalize_image(value)

    if background_image is None:
        if original is None:
            raise ValueError(
                "拼接器里没有原图（可能来自 Inpaint Crop），请连接「背景图像」作为底图"
            )
        return original

    background = _normalize_image(background_image)
    if original is not None:
        if background.shape[1:3] != original.shape[1:3]:
            background = _resize_image(background, original.shape[2], original.shape[1])
    elif isinstance(stitcher, Mapping):
        # 拼接器没有原图时，按它记录的画布到原图尺寸缩放背景，
        # 否则贴回坐标会与背景尺寸错位。
        try:
            target_width = _to_number(_first_item(stitcher.get("canvas_to_orig_w")), "canvas_to_orig_w")
            target_height = _to_number(_first_item(stitcher.get("canvas_to_orig_h")), "canvas_to_orig_h")
        except ValueError:
            target_width = target_height = 0
        if target_width > 0 and target_height > 0 and background.shape[1:3] != (target_height, target_width):
            background = _resize_image(background, target_width, target_height)
    return background


def _luma(image: torch.Tensor) -> torch.Tensor:
    """按 Rec.601 权重算亮度，输入 [H,W,C]，输出 [H,W]。"""
    return 0.2989 * image[..., 0] + 0.5870 * image[..., 1] + 0.1140 * image[..., 2]


def _blur2d(plane: torch.Tensor, sigma: float) -> torch.Tensor:
    """对 [H,W] 做固定 sigma 的分离高斯模糊，用来提取局部明暗结构。"""
    radius = max(1, int(math.ceil(sigma * 3.0)))
    coords = torch.arange(-radius, radius + 1, dtype=plane.dtype)
    kernel = torch.exp(-0.5 * (coords / sigma) ** 2)
    kernel = kernel / kernel.sum()
    data = plane[None, None]
    data = F.conv2d(data, kernel.view(1, 1, -1, 1), padding=(radius, 0))
    data = F.conv2d(data, kernel.view(1, 1, 1, -1), padding=(0, radius))
    return data[0, 0]


def _resample_plane(image: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """把 [H,W,C] 缩放到工作尺寸，缩小用面积平均。"""
    if (image.shape[0], image.shape[1]) == (height, width):
        return image
    method = "area" if height <= image.shape[0] and width <= image.shape[1] else "bilinear"
    data = image.permute(2, 0, 1)[None]
    if method == "area":
        data = F.interpolate(data, size=(height, width), mode="area")
    else:
        data = F.interpolate(data, size=(height, width), mode="bilinear", align_corners=False)
    return data[0].permute(1, 2, 0)


def match_color(
    source: torch.Tensor,
    reference: torch.Tensor,
    strength: float,
    sample_mask: torch.Tensor,
) -> torch.Tensor:
    """把重绘结果的整体明度和偏色拉回原图同位置的水平。

    只用未重绘上下文中结构一致的有效像素估计增益与偏移。
    """
    strength = min(max(float(strength), 0.0), 1.0)
    if strength <= 0.0:
        return source
    extra = None
    if source.shape[-1] > 3:
        extra = source[..., 3:]
        source = source[..., :3]
    if reference.shape[-1] > 3:
        reference = reference[..., :3]

    def with_extra(image: torch.Tensor) -> torch.Tensor:
        if extra is None:
            return image
        return torch.cat([image, extra.to(torch.float32)], dim=-1)

    height, width = source.shape[:2]
    scale = min(1.0, MAX_COLOR_SAMPLE_SIDE / max(height, width))
    work_height = max(1, int(round(height * scale)))
    work_width = max(1, int(round(width * scale)))

    work_source = _resample_plane(source, work_height, work_width).to(torch.float64)
    work_reference = _resample_plane(reference, work_height, work_width).to(torch.float64)

    source_luma = _luma(work_source)
    reference_luma = _luma(work_reference)
    source_detail = source_luma - _blur2d(source_luma, 1.5)
    reference_detail = reference_luma - _blur2d(reference_luma, 1.5)
    structure = 1.0 / (1.0 + ((source_detail - reference_detail) / 0.02) ** 2)

    candidate = (work_source - work_reference).abs().amax(dim=-1) <= CHANNEL_TOLERANCE
    candidate &= (source_luma - reference_luma).abs() <= LUMA_TOLERANCE
    candidate &= structure > 0.8
    eligible = _resample_plane(sample_mask[..., None], work_height, work_width)[..., 0] >= 0.999
    candidate &= eligible
    # 腐蚀一圈，避开缩小后混入主体颜色的边界像素
    candidate = -F.max_pool2d(
        (-candidate.to(torch.float64))[None, None], 3, stride=1, padding=1
    )[0, 0] > 0.5

    samples = int(candidate.sum().item())
    minimum = max(16, int(eligible.sum().item() * 0.05))
    if samples < minimum:
        return with_extra(source)

    picked_source = work_source[candidate]
    picked_reference = work_reference[candidate]
    picked_structure = structure[candidate]

    gain = torch.ones(3, dtype=torch.float64)
    offset = (picked_reference - picked_source).median(dim=0).values
    for _ in range(6):
        residual = picked_reference - (picked_source * gain + offset)
        center = residual.median(dim=0).values
        spread = (residual - center).abs().median(dim=0).values * 1.4826
        spread = spread.clamp_min(0.004)
        deviation = ((residual - center) / (4.685 * spread)).abs().amax(dim=1)
        weight = (1.0 - deviation**2).clamp_min(0.0) ** 2 * picked_structure
        total = weight.sum()
        if float(total) < max(16.0, picked_source.shape[0] * 0.1):
            return with_extra(source)
        weight = weight[:, None] / total
        source_mean = (picked_source * weight).sum(dim=0)
        reference_mean = (picked_reference * weight).sum(dim=0)
        variance = ((picked_source - source_mean) ** 2 * weight).sum(dim=0)
        covariance = ((picked_source - source_mean) * (picked_reference - reference_mean) * weight).sum(dim=0)
        # 平坦区域缺少对比度信息，增益回归 1，只用偏移修正，避免放大噪声
        gain = ((covariance + 1e-4) / (variance + 1e-4)).clamp(MIN_GAIN, MAX_GAIN)
        offset = (reference_mean - source_mean * gain).clamp(-MAX_OFFSET, MAX_OFFSET)

    stable = ((picked_reference - (picked_source * gain + offset)).abs().amax(dim=1) < 0.035)
    stable &= picked_structure > 0.5
    if int(stable.sum().item()) < max(minimum, int(picked_source.shape[0] * 0.6)):
        return with_extra(source)

    mixed_gain = (1.0 + (gain - 1.0) * strength).to(torch.float32)
    mixed_offset = (offset * strength).to(torch.float32)
    return with_extra((source * mixed_gain + mixed_offset).clamp(0.0, 1.0))


def _reconcile_channels(
    piece: torch.Tensor,
    base: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """把修复图的通道数对齐到底图，并返回可选的透明权重。

    Qwen 这类编辑模型会输出 RGBA：alpha 就是「这块有没有画」，
    所以丢掉 alpha 只保留颜色，再把它乘进遮罩权重，透明处就保留底图。
    """
    base_channels = base.shape[-1]
    piece_channels = piece.shape[-1]

    def luminance(rgb: torch.Tensor) -> torch.Tensor:
        """把 [B,H,W,3] 颜色换算成单通道亮度（Rec.601）。"""
        return (
            0.299 * rgb[..., 0:1]
            + 0.587 * rgb[..., 1:2]
            + 0.114 * rgb[..., 2:3]
        )

    if piece_channels == 4:
        # 无论底图几通道都提取 alpha 作权重，透明处保留底图
        alpha = piece[..., 3:4]
        if base_channels == 1:
            return luminance(piece[..., :3]), alpha
        if base_channels <= 4:
            return piece[..., :base_channels], alpha
        repeats = (base_channels + 2) // 3
        return piece[..., :3].repeat(1, 1, 1, repeats)[..., :base_channels], alpha

    if piece_channels == base_channels:
        return piece, None

    if piece_channels == 1:
        colors = piece.repeat(1, 1, 1, min(base_channels, 3))
        if base_channels == 4:
            colors = torch.cat([colors, torch.ones_like(piece)], dim=-1)
        return colors, None

    if piece_channels == 3 and base_channels == 4:
        return torch.cat([piece, torch.ones_like(piece[..., :1])], dim=-1), None

    if base_channels == 1 and piece_channels >= 3:
        return luminance(piece[..., :3]), None

    if piece_channels > base_channels:
        return piece[..., :base_channels], None

    repeats = (base_channels + piece_channels - 1) // piece_channels
    return piece.repeat(1, 1, 1, repeats)[..., :base_channels], None


def _feather_region_mask(
    mask: torch.Tensor,
    pixels: int,
    region: tuple[int, int, int, int],
    image_height: int,
    image_width: int,
) -> torch.Tensor:
    if pixels <= 0:
        return mask
    x, y, width, height = region
    left, top = max(0, x), max(0, y)
    right, bottom = min(image_width, x + width), min(image_height, y + height)
    result = mask.clone()
    visible = result[:, top - y : bottom - y, left - x : right - x]
    for index in range(mask.shape[0]):
        support = F.pad(visible[index] > 0, (1, 1, 1, 1), value=True).numpy()
        if left > 0:
            support[:, 0] = False
        if right < image_width:
            support[:, -1] = False
        if top > 0:
            support[0, :] = False
        if bottom < image_height:
            support[-1, :] = False
        if support.all():
            continue
        distance = ndimage.distance_transform_edt(support)[1:-1, 1:-1]
        weights = torch.from_numpy(distance).to(mask.dtype).sub_(1).div_(pixels).clamp_(0, 1)
        visible[index].mul_(weights)
    return result


def stitch(
    inpainted_image: torch.Tensor,
    *,
    stitcher: Any = None,
    background_image: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    expand_pixels: int = 0,
    feather_pixels: int = 0,
    color_match_strength: float = 0.0,
    blend_mode: str = "遮罩",
) -> torch.Tensor:
    """按遮罩或边界框把重绘结果贴回原图。

    原图默认由拼接器带出；连接「背景图像」时用它替换背景。
    """
    if blend_mode not in ("遮罩", "边界框"):
        raise ValueError(f"拼接方式必须是「遮罩」或「边界框」，当前为 {blend_mode!r}")

    repairs = _normalize_image(inpainted_image)

    if stitcher is None:
        raise ValueError("请连接「拼接器」，它提供原图与裁剪区域位置")

    if isinstance(stitcher, Mapping) and "crop_x" not in stitcher:
        coordinates = stitcher.get("cropped_to_canvas_x", [0])
        count = len(coordinates) if isinstance(coordinates, (list, tuple)) else 1
        batch = max(count, repairs.shape[0], background_image.shape[0] if background_image is not None else 1)
        results = []
        for index in range(batch):
            selected = dict(stitcher)
            for key in (
                "canvas_to_orig_x", "canvas_to_orig_y", "canvas_to_orig_w", "canvas_to_orig_h",
                "cropped_to_canvas_x", "cropped_to_canvas_y", "cropped_to_canvas_w", "cropped_to_canvas_h",
                "canvas_image", "cropped_mask_for_blend",
            ):
                value = selected.get(key)
                if isinstance(value, (list, tuple)):
                    selected[key] = value[index % len(value)] if value else _first_item(value)
                elif isinstance(value, torch.Tensor):
                    # 批张量也要逐帧取单帧，否则整批保留会让输出批次翻倍
                    if key == "canvas_image" and value.ndim == 4 and value.shape[0] > 0:
                        selected[key] = value[index % value.shape[0] : index % value.shape[0] + 1]
                    elif key == "cropped_mask_for_blend" and value.ndim == 3 and value.shape[0] > 0:
                        selected[key] = value[index % value.shape[0] : index % value.shape[0] + 1]
            selected["crop_x"], selected["crop_y"], selected["crop_width"], selected["crop_height"] = read_stitcher_region(selected)
            canvas = selected.get("canvas_image")
            if isinstance(canvas, torch.Tensor):
                left = _to_number(selected.get("canvas_to_orig_x", 0), "canvas_to_orig_x")
                top = _to_number(selected.get("canvas_to_orig_y", 0), "canvas_to_orig_y")
                width = _to_number(selected.get("canvas_to_orig_w", canvas.shape[2]), "canvas_to_orig_w")
                height = _to_number(selected.get("canvas_to_orig_h", canvas.shape[1]), "canvas_to_orig_h")
                selected["original_image"] = canvas[:, top : top + height, left : left + width]
            background = background_image[index % background_image.shape[0] : index % background_image.shape[0] + 1] if background_image is not None else None
            override = mask[index % mask.shape[0] : index % mask.shape[0] + 1] if mask is not None and mask.ndim > 2 else mask
            results.append(stitch(
                repairs[index % repairs.shape[0] : index % repairs.shape[0] + 1],
                stitcher=selected, background_image=background, mask=override,
                expand_pixels=expand_pixels, feather_pixels=feather_pixels,
                color_match_strength=color_match_strength, blend_mode=blend_mode,
            ))
        return torch.cat(results, dim=0)

    base = resolve_base_image(stitcher, background_image)
    region = read_stitcher_region(stitcher)
    stitcher_mask = read_stitcher_mask(stitcher)
    fallback_mask = stitcher_mask if blend_mode == "遮罩" else None

    base_height, base_width = base.shape[1:3]
    x, y, width, height = region

    # 第三方拼接器的区域尺寸不可信：先限幅再缩放分配，避免异常尺寸直接 OOM
    if width > MAX_CROP_DIMENSION or height > MAX_CROP_DIMENSION or width * height > MAX_CANVAS_PIXELS:
        raise ValueError(
            f"拼接器的裁剪区域尺寸 {width}x{height} 异常（上限 {MAX_CROP_DIMENSION} 边长 / "
            f"{MAX_CANVAS_PIXELS} 像素），请检查拼接器来源是否正确"
        )

    left = max(0, x)
    top = max(0, y)
    right = min(base_width, x + width)
    bottom = min(base_height, y + height)
    if right <= left or bottom <= top:
        raise ValueError(
            f"裁剪区域 ({x}, {y}, {width}, {height}) 完全落在底图 "
            f"{base_width}x{base_height} 之外，无法贴回"
        )

    if mask is not None:
        region_mask = _resize_mask(_normalize_mask(mask), width, height)
    else:
        region_mask = _resize_mask(fallback_mask, width, height) if fallback_mask is not None else None

    # _resize_image 对 RGBA 已做预乘 alpha 缩放，避免透明区颜色渗入边缘
    resized = _resize_image(repairs, width, height)
    offset_x = left - x
    offset_y = top - y
    resized = resized[:, offset_y : offset_y + (bottom - top), offset_x : offset_x + (right - left)]
    # 修复图可能是 RGBA（Qwen 等编辑模型会输出带 alpha 的图），这里对齐到底图通道
    resized, piece_alpha = _reconcile_channels(resized, base)

    if region_mask is None:
        region_mask = torch.ones((resized.shape[0], height, width), dtype=torch.float32)
    if region_mask.shape[1:3] != (height, width):
        region_mask = _resize_mask(region_mask, width, height)
    region_mask = _dilate_mask(region_mask, expand_pixels)
    color_samples = region_mask <= 1e-4 if blend_mode == "遮罩" or mask is not None else None
    region_mask = _feather_region_mask(region_mask, feather_pixels, region, base_height, base_width)

    region_mask = region_mask[:, offset_y : offset_y + (bottom - top), offset_x : offset_x + (right - left)]

    batch = max(base.shape[0], resized.shape[0])
    base_index = torch.arange(batch) % base.shape[0]
    repair_index = torch.arange(batch) % resized.shape[0]
    out = base[base_index].clone()
    piece = resized[repair_index]
    mask_index = torch.arange(batch) % region_mask.shape[0]
    weights = region_mask[mask_index].unsqueeze(-1)
    if piece_alpha is not None:
        # alpha 为 0 的地方表示模型没画，保留底图
        weights = weights * piece_alpha[repair_index]

    if color_match_strength > 0.0 and piece.shape[-1] >= 3 and stitcher_mask is not None:
        context = _resize_mask(stitcher_mask, width, height) <= 1e-4
        if color_samples is not None:
            sample_batch = max(context.shape[0], color_samples.shape[0])
            context = context[torch.arange(sample_batch) % context.shape[0]] & color_samples[torch.arange(sample_batch) % color_samples.shape[0]]
        context = context[:, offset_y : offset_y + (bottom - top), offset_x : offset_x + (right - left)]
        results = []
        for index in range(batch):
            background = out[index, top:bottom, left:right]
            samples = context[index % context.shape[0]].clone()
            if piece_alpha is not None:
                samples &= piece_alpha[repair_index[index], ..., 0] >= 0.999
            if background.shape[-1] == 4:
                samples &= background[..., 3] >= 0.999
            corrected = match_color(piece[index], background, color_match_strength, samples.to(torch.float32))
            results.append(corrected)
        piece = torch.stack(results, dim=0)

    background = out[:, top:bottom, left:right]
    if base.shape[-1] == 4:
        alpha = background[..., 3:4] * (1.0 - weights) + weights
        colors = background[..., :3] * background[..., 3:4] * (1.0 - weights) + piece[..., :3] * weights
        colors = colors / alpha.clamp_min(torch.finfo(colors.dtype).tiny)
        blended = torch.cat([colors, alpha], dim=-1)
    else:
        blended = background * (1.0 - weights) + piece * weights
    out[:, top:bottom, left:right] = torch.where(weights > 0, blended.clamp(0.0, 1.0), background)
    return out


class LNStitcher(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LNStitcher",
            display_name="LN-拼接器",
            category="LN/遮罩",
            description=(
                "把重绘结果按遮罩或整个裁剪框贴回原图，可独立调整边缘过渡。"
                "原图由拼接器自动带出，也可以连接「背景图像」替换背景。"
                "下拉说明：拼接方式「遮罩」按遮罩形状贴回（遮罩外保留原图）、「边界框」按整个裁剪框矩形贴回。"
            ),
            search_aliases=[
                "拼接器",
                "拼接",
                "贴回",
                "局部重绘拼接",
                "Stitcher",
                "Inpaint Stitch",
                "Crop And Stitch",
            ],
            inputs=[
                io.Image.Input(
                    "inpainted_image",
                    display_name="修复图像",
                    tooltip="重绘或放大后的裁剪图，会自动缩放到裁剪区域尺寸。",
                ),
                StitcherType.Input(
                    "stitcher",
                    display_name="拼接器",
                    tooltip=(
                        "「LN-遮罩裁剪」的拼接器输出，里面带着原图、裁剪框位置和遮罩，"
                        "所以不用再接原图。拼接方式可选择遮罩或整个裁剪框。"
                    ),
                ),
                io.Image.Input(
                    "background_image",
                    display_name="背景图像",
                    optional=True,
                    tooltip=(
                        "可选。连接后用它替换原图作为底板，其余区域显示这张图的内容，"
                        "相当于把重绘结果合成到新背景上。"
                        "尺寸与原图不同时会自动缩放到原图尺寸，保证贴回位置仍然成立。"
                    ),
                ),
                io.Mask.Input(
                    "mask",
                    display_name="遮罩替换",
                    optional=True,
                    tooltip=(
                        "用新遮罩替换拼接器里记录的遮罩。"
                        "遮罩必须对应裁剪图，尺寸不同时完整缩放到裁剪框；不会按原图坐标重新裁切。"
                        "两种拼接方式均生效；已有软边会保留，羽化为 0 时不额外羽化。"
                    ),
                ),
                io.Int.Input(
                    "expand_pixels",
                    display_name="遮罩扩展像素",
                    optional=True,
                    default=0,
                    min=0,
                    max=MAX_EXPAND_PIXELS,
                    step=1,
                    display_mode=io.NumberDisplay.number,
                    tooltip="按原图像素扩展贴回遮罩，范围限制在裁剪框内；需要更多余量时增大裁剪节点的扩展系数。",
                ),
                io.Int.Input(
                    "feather_pixels",
                    display_name="遮罩羽化像素",
                    optional=True,
                    default=0,
                    min=0,
                    max=MAX_FEATHER_PIXELS,
                    step=1,
                    display_mode=io.NumberDisplay.number,
                    tooltip=(
                        "按原图像素向遮罩内部羽化，不扩大覆盖范围；两种拼接方式均生效。"
                        "原图自身的边界不额外淡出；0 关闭羽化，输入遮罩已有的软边仍保留。"
                    ),
                ),
                io.Float.Input(
                    "color_match_strength",
                    display_name="色彩匹配强度",
                    optional=True,
                    default=0.0,
                    min=0.0,
                    max=1.0,
                    step=0.1,
                    display_mode=io.NumberDisplay.number,
                    tooltip=(
                        "从未重绘的上下文估计轻微色差，再校正修复图；不拿待重绘区域作为参考。"
                        "没有足够可靠上下文时跳过。0 关闭（默认），1 全量匹配，可能影响有意调色。"
                    ),
                ),
                io.Combo.Input(
                    "blend_mode",
                    display_name="拼接方式",
                    options=["遮罩", "边界框"],
                    default="遮罩",
                    optional=True,
                    tooltip="两种方式都使用拼接器记录的位置。遮罩：按遮罩贴回；边界框：贴回整个裁剪矩形。",
                ),
            ],
            outputs=[
                io.Image.Output(
                    "IMAGE",
                    display_name="图像",
                    tooltip="贴回后的完整图像，尺寸与底图一致（批次取两者较大值）。",
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        inpainted_image: torch.Tensor,
        stitcher: Any,
        background_image: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        expand_pixels: int = 0,
        feather_pixels: int = 0,
        color_match_strength: float = 0.0,
        blend_mode: str = "遮罩",
    ) -> io.NodeOutput:
        if not 0 <= int(expand_pixels or 0) <= MAX_EXPAND_PIXELS:
            raise ValueError(f"遮罩扩展像素必须在 0–{MAX_EXPAND_PIXELS} 之间")
        if not 0 <= int(feather_pixels or 0) <= MAX_FEATHER_PIXELS:
            raise ValueError(f"遮罩羽化像素必须在 0–{MAX_FEATHER_PIXELS} 之间")
        if not 0.0 <= float(color_match_strength or 0.0) <= 1.0:
            raise ValueError("色彩匹配强度必须在 0–1 之间")

        result = stitch(
            inpainted_image,
            stitcher=stitcher,
            background_image=background_image,
            mask=mask,
            expand_pixels=int(expand_pixels or 0),
            feather_pixels=int(feather_pixels or 0),
            color_match_strength=float(color_match_strength or 0.0),
            blend_mode=blend_mode,
        )
        return io.NodeOutput(result)
