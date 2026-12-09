from __future__ import annotations

import math

import numpy as np
import torch
from comfy.utils import common_upscale
from comfy_api.latest import io
from scipy import ndimage


StitcherType = io.Custom("STITCHER")

STITCHER_VERSION = 1

MAX_EXPAND_PIXELS = 512
MAX_FEATHER_PIXELS = 256
MAX_TARGET_SIZE = 16384
# 裁剪框与补边画布的上限：目标宽高比极端时 _fit_aspect 会把框扩到几十万像素，
# 不设限会直接分配几十 GB 画布崩溃；超限时给出明确报错而不是 OOM。
MAX_CROP_DIMENSION = 32768
MAX_CANVAS_PIXELS = 256_000_000
ALIGN_CHOICES = ("8", "16", "32", "64")


def _normalize_image(image: torch.Tensor) -> torch.Tensor:
    """将 IMAGE 规范化为 [B,H,W,C] 的 CPU 浮点张量。"""
    if not isinstance(image, torch.Tensor):
        raise TypeError("图像必须是 ComfyUI IMAGE 张量")
    if image.ndim != 4:
        raise ValueError(f"图像必须是 [B,H,W,C]，当前维度为 {tuple(image.shape)}")
    if image.shape[0] <= 0:
        raise ValueError("图像批次不能为空")
    if image.shape[1] <= 0 or image.shape[2] <= 0:
        raise ValueError(f"图像宽高必须大于 0，当前为 {image.shape[2]}x{image.shape[1]}")
    return image.detach().to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0)


def _normalize_mask(mask: torch.Tensor) -> torch.Tensor:
    """将 MASK 规范化为 [B,H,W] 的 CPU 浮点张量。"""
    if not isinstance(mask, torch.Tensor):
        raise TypeError("遮罩必须是 ComfyUI MASK 张量")
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    if mask.ndim == 4:
        if mask.shape[-1] == 1:
            mask = mask.squeeze(-1)
        elif mask.shape[-1] == 3:
            # 误接图像时按亮度转成遮罩
            mask = mask[..., :3].mean(dim=-1)
        elif mask.shape[-1] == 4:
            # RGBA 误接时乘以 alpha：透明区不算遮罩
            mask = mask[..., :3].mean(dim=-1) * mask[..., 3]
        else:
            mask = mask[..., 0]
    if mask.ndim != 3:
        raise ValueError(f"遮罩必须是 [H,W] 或 [B,H,W]，当前维度为 {tuple(mask.shape)}")
    if mask.shape[0] <= 0:
        raise ValueError("遮罩批次不能为空")
    if mask.shape[1] <= 0 or mask.shape[2] <= 0:
        raise ValueError(f"遮罩宽高必须大于 0，当前为 {mask.shape[2]}x{mask.shape[1]}")
    return mask.detach().to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0)


def _match_batch(mask: torch.Tensor, batch: int) -> torch.Tensor:
    """把遮罩批次对齐到图像批次：不足时循环补齐，多余时截断。"""
    if mask.shape[0] == batch:
        return mask
    index = torch.arange(batch) % mask.shape[0]
    return mask[index].clone()


def _resize_method(
    target_width: int,
    source_width: int,
    target_height: int,
    source_height: int,
) -> str:
    """宽高都在缩小才用面积平均，其余情况用双三次保留细节。"""
    if target_width <= source_width and target_height <= source_height:
        return "area"
    return "bicubic"


def _resize_image(image: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """缩放 [B,H,W,C] 图像；已经是目标尺寸时原样返回。

    RGBA 先预乘 alpha 再缩放、缩放后除回，避免透明区的颜色
    （常为黑或脏色）渗进半透明边缘产生色边。
    """
    if (image.shape[2], image.shape[1]) == (width, height):
        return image
    method = _resize_method(width, image.shape[2], height, image.shape[1])
    if image.shape[-1] == 4:
        alpha = image[..., 3:4].clamp(0.0, 1.0)
        premultiplied = torch.cat([image[..., :3] * alpha, alpha], dim=-1)
        resized = common_upscale(
            premultiplied.movedim(-1, 1), width, height, method, "disabled"
        ).movedim(1, -1)
        resized_alpha = resized[..., 3:4].clamp(0.0, 1.0)
        colors = resized[..., :3] / resized_alpha.clamp_min(torch.finfo(resized.dtype).tiny)
        colors = torch.where(resized_alpha > 0, colors, torch.zeros_like(colors)).clamp(0.0, 1.0)
        return torch.cat([colors, resized_alpha], dim=-1)
    return common_upscale(image.movedim(-1, 1), width, height, method, "disabled").movedim(1, -1)


def _resize_mask(mask: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """缩放 [B,H,W] 遮罩。

    遮罩不用双三次：它在边缘会产生过冲振铃，把裁剪框撑大几像素。
    缩小走面积平均、放大走双线性，全程浮点，不经过 8 位量化。
    """
    if (mask.shape[2], mask.shape[1]) == (width, height):
        return mask
    source_height, source_width = int(mask.shape[1]), int(mask.shape[2])
    if width <= source_width and height <= source_height:
        resized = common_upscale(mask.unsqueeze(1), width, height, "area", "disabled").squeeze(1)
    elif width >= source_width and height >= source_height:
        resized = common_upscale(mask.unsqueeze(1), width, height, "bilinear", "disabled").squeeze(1)
    else:
        # 单轴缩小、另一轴放大：先用面积平均处理缩小轴，再用双线性放大另一轴，
        # 避免整幅双线性时缩小轴出现混叠。
        step_width = min(width, source_width)
        step_height = min(height, source_height)
        resized = common_upscale(mask.unsqueeze(1), step_width, step_height, "area", "disabled")
        resized = common_upscale(resized, width, height, "bilinear", "disabled").squeeze(1)
    return resized.clamp(0.0, 1.0)


def _hipass(mask: torch.Tensor, threshold: float) -> torch.Tensor:
    """把低于阈值的灰度直接清零，用来滤掉分割结果里的淡灰噪点。"""
    if threshold <= 0.0:
        return mask
    return torch.where(mask < threshold, torch.zeros_like(mask), mask)


def _fill_holes(mask: torch.Tensor) -> torch.Tensor:
    """填充被遮罩完全包围的孔洞，遮罩自身的软边保持原样。

    只抬高孔洞内部，外层软边原样保留；逐帧处理，避免跨图连成一片。
    """
    filled = np.empty(mask.shape, dtype=np.float32)
    for index in range(mask.shape[0]):
        solid = mask[index].numpy() > 0.5
        filled[index] = (ndimage.binary_fill_holes(solid) & ~solid).astype(np.float32)
    return torch.maximum(mask, torch.from_numpy(filled))


def _dilate_mask(mask: torch.Tensor, pixels: int) -> torch.Tensor:
    """灰度膨胀，pixels 就是真实的膨胀像素数。"""
    if pixels <= 0:
        return mask
    size = pixels * 2 + 1
    dilated = ndimage.grey_dilation(mask.numpy(), size=(1, size, size), mode="nearest")
    return torch.from_numpy(np.ascontiguousarray(dilated, dtype=np.float32))


def _blur_mask(mask: torch.Tensor, pixels: int) -> torch.Tensor:
    """高斯模糊遮罩，pixels 是模糊强度；过渡带实际宽约 ±1.5×pixels。"""
    if pixels <= 0:
        return mask
    sigma = max(0.5, pixels / 2.0)
    blurred = ndimage.gaussian_filter(mask.numpy(), sigma=(0.0, sigma, sigma), mode="nearest")
    return torch.from_numpy(np.ascontiguousarray(blurred, dtype=np.float32)).clamp_(0.0, 1.0)


def _mask_region(mask: torch.Tensor) -> tuple[int, int, int, int] | None:
    """单张 [H,W] 遮罩非零区域的外接矩形 (x, y, 宽, 高)；全空时返回 None。

    阈值取 1e-4 而不是 0：遮罩缩放（面积平均/双线性）会在边缘留下浮点残留，
    那点残留不该把裁剪框撑大。
    """
    rows, columns = torch.where(mask > 1e-4)
    if rows.numel() == 0:
        return None
    x1 = int(columns.min().item())
    y1 = int(rows.min().item())
    x2 = int(columns.max().item()) + 1
    y2 = int(rows.max().item()) + 1
    return x1, y1, x2 - x1, y2 - y1


def _union_region(mask: torch.Tensor) -> tuple[int, int, int, int]:
    """整批遮罩共用一个裁剪框；整批都空时退回整幅画面。"""
    height, width = mask.shape[1:3]
    regions = [_mask_region(mask[index]) for index in range(mask.shape[0])]
    found = [region for region in regions if region is not None]
    if not found:
        return 0, 0, width, height
    x1 = min(region[0] for region in found)
    y1 = min(region[1] for region in found)
    x2 = max(region[0] + region[2] for region in found)
    y2 = max(region[1] + region[3] for region in found)
    return x1, y1, x2 - x1, y2 - y1


def _grow_region(
    region: tuple[int, int, int, int],
    factor: float,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """按比例向外扩展裁剪框，扩展量会被画面边界截断。

    factor 是「总尺寸倍数」：1.2 表示宽高各变成 1.2 倍，即每边扩 10%。
    贴边时只往有空间的一侧扩，裁剪框随之内缩，不会为了凑比例去补画边缘像素。
    """
    x, y, box_width, box_height = region
    factor = max(1.0, float(factor))
    grow_x = int(round(box_width * (factor - 1.0) / 2.0))
    grow_y = int(round(box_height * (factor - 1.0) / 2.0))

    left = max(0, x - grow_x)
    top = max(0, y - grow_y)
    right = min(width, x + box_width + grow_x)
    bottom = min(height, y + box_height + grow_y)
    return left, top, max(1, right - left), max(1, bottom - top)


def _fit_aspect(
    region: tuple[int, int, int, int],
    target_width: int,
    target_height: int,
) -> tuple[int, int, int, int]:
    """把裁剪框调整到目标宽高比，只往需要的一侧扩，中心不变。"""
    x, y, box_width, box_height = region
    target_ratio = target_width / target_height
    current_ratio = box_width / box_height
    if abs(current_ratio - target_ratio) < 1e-6:
        return region

    center_x = x + box_width / 2.0
    center_y = y + box_height / 2.0
    if current_ratio < target_ratio:
        box_width = max(1, int(round(box_height * target_ratio)))
    else:
        box_height = max(1, int(round(box_width / target_ratio)))
    new_x = int(round(center_x - box_width / 2.0))
    new_y = int(round(center_y - box_height / 2.0))
    return new_x, new_y, box_width, box_height


def _align_size(value: int, multiple: int) -> int:
    """向上对齐到倍数，保证输出尺寸能被采样器整除。"""
    if multiple <= 1:
        return max(1, value)
    return max(multiple, int(math.ceil(value / multiple)) * multiple)


def _aligned_region(
    region: tuple[int, int, int, int],
    multiple: int,
) -> tuple[int, int, int, int]:
    """保持中心，把裁剪框的宽高补齐到倍数。

    这里是「多裁一点」而不是「缩放图像」，所以输出像素与原图一一对应。
    """
    x, y, box_width, box_height = region
    target_width = _align_size(box_width, multiple)
    target_height = _align_size(box_height, multiple)
    if (target_width, target_height) == (box_width, box_height):
        return region
    center_x = x + box_width / 2.0
    center_y = y + box_height / 2.0
    new_x = int(round(center_x - target_width / 2.0))
    new_y = int(round(center_y - target_height / 2.0))
    return new_x, new_y, target_width, target_height


def _replicate_pad(
    tensor: torch.Tensor,
    left: int,
    top: int,
    right: int,
    bottom: int,
    channels_last: bool,
) -> torch.Tensor:
    """用边缘像素向外复制补边，补边宽度可以超过原图尺寸。"""
    if channels_last:
        # [B,H,W,C]
        if top > 0:
            tensor = torch.cat([tensor[:, :1].expand(-1, top, -1, -1), tensor], dim=1)
        if bottom > 0:
            tensor = torch.cat([tensor, tensor[:, -1:].expand(-1, bottom, -1, -1)], dim=1)
        if left > 0:
            tensor = torch.cat([tensor[:, :, :1].expand(-1, -1, left, -1), tensor], dim=2)
        if right > 0:
            tensor = torch.cat([tensor, tensor[:, :, -1:].expand(-1, -1, right, -1)], dim=2)
        return tensor
    # [B,H,W]
    if top > 0:
        tensor = torch.cat([tensor[:, :1].expand(-1, top, -1), tensor], dim=1)
    if bottom > 0:
        tensor = torch.cat([tensor, tensor[:, -1:].expand(-1, bottom, -1)], dim=1)
    if left > 0:
        tensor = torch.cat([tensor[:, :, :1].expand(-1, -1, left), tensor], dim=2)
    if right > 0:
        tensor = torch.cat([tensor, tensor[:, :, -1:].expand(-1, -1, right)], dim=2)
    return tensor


def crop_for_inpaint(
    image: torch.Tensor,
    mask: torch.Tensor,
    *,
    fill_holes: bool,
    expand_pixels: int,
    invert: bool,
    feather_pixels: int,
    hipass_threshold: float,
    context_factor: float,
    resize_to_target: bool,
    target_width: int,
    target_height: int,
    align_multiple: int,
) -> tuple[dict, torch.Tensor, torch.Tensor]:
    """按遮罩裁出局部画面，并打包还原所需的全部信息。"""
    images = _normalize_image(image)
    masks = _normalize_mask(mask)
    batch, height, width, _ = images.shape

    if masks.shape[1:3] != (height, width):
        masks = _resize_mask(masks, width, height)
    masks = _match_batch(masks, batch)

    masks = _hipass(masks, hipass_threshold)
    if fill_holes:
        masks = _fill_holes(masks)
    masks = _dilate_mask(masks, expand_pixels)
    if invert:
        masks = 1.0 - masks

    region = _union_region(masks)
    region = _grow_region(region, context_factor, width, height)

    if resize_to_target:
        output_width = _align_size(int(target_width), align_multiple)
        output_height = _align_size(int(target_height), align_multiple)
        region = _fit_aspect(region, output_width, output_height)
    else:
        # 不缩放时只把裁剪框补齐到倍数，输出像素与原图一一对应
        region = _aligned_region(region, align_multiple)
        output_width = region[2]
        output_height = region[3]

    crop_x, crop_y, crop_width, crop_height = region

    if crop_width > MAX_CROP_DIMENSION or crop_height > MAX_CROP_DIMENSION:
        raise ValueError(
            f"裁剪框尺寸 {crop_width}x{crop_height} 超过上限 {MAX_CROP_DIMENSION}："
            "通常是目标宽高比太极端，把裁剪框扩得过大。"
            "请减小目标宽高比，或改用不缩放并调小扩展系数。"
        )

    pad_left = max(0, -crop_x)
    pad_top = max(0, -crop_y)
    pad_right = max(0, crop_x + crop_width - width)
    pad_bottom = max(0, crop_y + crop_height - height)

    canvas_width = pad_left + width + pad_right
    canvas_height = pad_top + height + pad_bottom
    if canvas_width * canvas_height > MAX_CANVAS_PIXELS:
        raise ValueError(
            f"补边画布 {canvas_width}x{canvas_height} 超过上限 {MAX_CANVAS_PIXELS} 像素："
            "请减小目标宽高比或扩展系数。"
        )

    canvas = images
    canvas_mask = masks
    if pad_left or pad_top or pad_right or pad_bottom:
        canvas = _replicate_pad(images, pad_left, pad_top, pad_right, pad_bottom, True)
        # 补边区是复制出来的假内容，贴回时会被裁掉，所以不放进重绘区域
        canvas_height = pad_top + height + pad_bottom
        canvas_width = pad_left + width + pad_right
        padded_mask = torch.zeros((batch, canvas_height, canvas_width), dtype=torch.float32)
        padded_mask[:, pad_top : pad_top + height, pad_left : pad_left + width] = masks
        canvas_mask = padded_mask

    left = crop_x + pad_left
    top = crop_y + pad_top
    cropped_image = canvas[:, top : top + crop_height, left : left + crop_width].contiguous()
    cropped_mask = canvas_mask[:, top : top + crop_height, left : left + crop_width].contiguous()
    blend_mask = cropped_mask.clone()
    cropped_mask = _blur_mask(cropped_mask, feather_pixels)

    if resize_to_target:
        cropped_image = _resize_image(cropped_image, output_width, output_height)
        cropped_mask = _resize_mask(cropped_mask, output_width, output_height)

    stitcher = {
        "ln_stitcher": STITCHER_VERSION,
        "orig_width": width,
        "orig_height": height,
        # 原图随拼接器一起走，拼接时不用再接一次
        "original_image": images,
        "crop_x": crop_x,
        "crop_y": crop_y,
        "crop_width": crop_width,
        "crop_height": crop_height,
        "target_width": output_width,
        "target_height": output_height,
        "crop_mask": blend_mask,
        # —— 以下键沿用 Inpaint Crop 的拼接器结构，方便与第三方拼接节点互通 ——
        "canvas_to_orig_x": [pad_left] * batch,
        "canvas_to_orig_y": [pad_top] * batch,
        "canvas_to_orig_w": [width] * batch,
        "canvas_to_orig_h": [height] * batch,
        "canvas_image": [canvas[index : index + 1] for index in range(batch)],
        "cropped_to_canvas_x": [crop_x + pad_left] * batch,
        "cropped_to_canvas_y": [crop_y + pad_top] * batch,
        "cropped_to_canvas_w": [crop_width] * batch,
        "cropped_to_canvas_h": [crop_height] * batch,
        "cropped_mask_for_blend": [blend_mask[index : index + 1] for index in range(batch)],
        "downscale_algorithm": "area",
        "upscale_algorithm": "bicubic",
        "blend_pixels": feather_pixels,
    }
    return stitcher, cropped_image, cropped_mask


class LNMaskCrop(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LNMaskCrop",
            display_name="LN-遮罩裁剪",
            category="LN/遮罩",
            description=(
                "按遮罩把画面裁成一块便于重绘的局部，并把还原所需的位置、遮罩和目标尺寸"
                "打包成拼接器，交给「LN-拼接器」贴回原图。"
                "下拉说明：对齐倍数把裁剪框宽高向上对齐到该数的倍数（8/16/32/64），便于重绘模型处理，倍数越大补边越多。"
            ),
            search_aliases=[
                "遮罩裁剪",
                "局部重绘裁剪",
                "裁剪重绘",
                "Mask Crop",
                "Inpaint Crop",
                "Crop And Stitch",
                "Stitcher",
            ],
            inputs=[
                io.Image.Input(
                    "image",
                    display_name="图像",
                    tooltip="需要局部处理的画面；批次会共用同一个裁剪框。",
                ),
                io.Mask.Input(
                    "mask",
                    display_name="遮罩",
                    tooltip=(
                        "需要重绘的区域。尺寸与图像不同时会自动缩放到图像尺寸；"
                        "整批遮罩为空时退回整幅画面。"
                    ),
                ),
                io.Boolean.Input(
                    "fill_holes",
                    display_name="遮罩填充",
                    default=True,
                    label_on="填充",
                    label_off="不填",
                    tooltip=(
                        "把被遮罩完全包围的孔洞一并算进重绘区域；遮罩自身的软边保持不变。"
                        "分割模型漏掉内部区域时打开。"
                    ),
                ),
                io.Int.Input(
                    "expand_pixels",
                    display_name="遮罩膨胀像素",
                    default=0,
                    min=0,
                    max=MAX_EXPAND_PIXELS,
                    step=1,
                    display_mode=io.NumberDisplay.number,
                    tooltip=(
                        "把遮罩向外扩张的实际像素数，边缘保持硬边。"
                        "这是给重绘留余量的正确入口；不会产生半透明过渡带。"
                    ),
                ),
                io.Int.Input(
                    "feather_pixels",
                    display_name="遮罩模糊像素",
                    default=0,
                    min=0,
                    max=MAX_FEATHER_PIXELS,
                    step=1,
                    display_mode=io.NumberDisplay.number,
                    tooltip=(
                        "只模糊送去重绘的裁剪遮罩，不改变贴回遮罩。"
                        "拼接边缘过渡请在「LN-拼接器」中单独调整；0 表示不模糊。"
                    ),
                ),
                io.Boolean.Input(
                    "invert",
                    display_name="遮罩反转",
                    default=False,
                    label_on="反转",
                    label_off="不反转",
                    tooltip="反转遮罩，让原本保留的区域被重绘。反转发生在膨胀之后、模糊之前。",
                ),
                io.Float.Input(
                    "hipass_threshold",
                    display_name="遮罩高通滤波阈值",
                    default=0.1,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    display_mode=io.NumberDisplay.number,
                    tooltip=(
                        "把低于该值的灰度直接清零，用来滤掉分割结果里的淡灰噪点。"
                        "硬边遮罩不受影响；软边遮罩会被削掉最外圈一点点。"
                    ),
                ),
                io.Float.Input(
                    "context_factor",
                    display_name="扩展系数",
                    default=1.2,
                    min=1.0,
                    max=100.0,
                    step=0.01,
                    display_mode=io.NumberDisplay.number,
                    tooltip=(
                        "以遮罩外接框为中心按比例扩大取景范围，让模型看到更多周围内容。"
                        "这是总尺寸倍数：1.2 表示宽高各变成 1.2 倍，即每边扩 10%。"
                        "扩展量会被画面边界截断，贴边时只往有空间的一侧扩，不会补出假像素。"
                    ),
                ),
                io.Boolean.Input(
                    "resize_to_target",
                    display_name="缩放到目标尺寸",
                    default=False,
                    label_on="缩放",
                    label_off="不缩放",
                    tooltip=(
                        "打开后把裁剪结果缩放到「输出目标宽高」；关闭时保持裁剪框的原始像素，"
                        "只把宽高补齐到「对齐倍数」。"
                    ),
                ),
                io.Int.Input(
                    "target_width",
                    display_name="输出目标宽度",
                    default=1024,
                    min=64,
                    max=MAX_TARGET_SIZE,
                    step=1,
                    display_mode=io.NumberDisplay.number,
                    tooltip="只在「缩放到目标尺寸」打开时生效，会按对齐倍数向上取整。",
                ),
                io.Int.Input(
                    "target_height",
                    display_name="输出目标高度",
                    default=1024,
                    min=64,
                    max=MAX_TARGET_SIZE,
                    step=1,
                    display_mode=io.NumberDisplay.number,
                    tooltip="只在「缩放到目标尺寸」打开时生效，会按对齐倍数向上取整。",
                ),
                io.Combo.Input(
                    "align_multiple",
                    display_name="对齐倍数",
                    options=list(ALIGN_CHOICES),
                    default="8",
                    tooltip=(
                        "输出宽高补齐到该倍数。常见取值：8（SD1.5 等）、16（部分模型）、"
                        "32、64。不缩放时靠多裁一点实现，不会拉伸画面。"
                    ),
                ),
            ],
            outputs=[
                StitcherType.Output(
                    "stitcher",
                    display_name="拼接器",
                    tooltip="还原所需的全部信息，必须连接到「LN-拼接器」。",
                ),
                io.Image.Output(
                    "cropped_image",
                    display_name="裁剪图像",
                    tooltip="送去重绘或放大的局部画面。",
                ),
                io.Mask.Output(
                    "cropped_mask",
                    display_name="裁剪遮罩",
                    tooltip="与裁剪图像同尺寸的遮罩，标出需要重绘的区域。",
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        mask: torch.Tensor,
        fill_holes: bool,
        expand_pixels: int,
        feather_pixels: int,
        invert: bool,
        hipass_threshold: float,
        context_factor: float,
        resize_to_target: bool,
        target_width: int,
        target_height: int,
        align_multiple: str,
    ) -> io.NodeOutput:
        if not 0 <= int(expand_pixels) <= MAX_EXPAND_PIXELS:
            raise ValueError(f"遮罩膨胀像素必须在 0–{MAX_EXPAND_PIXELS} 之间")
        if not 0 <= int(feather_pixels) <= MAX_FEATHER_PIXELS:
            raise ValueError(f"遮罩模糊像素必须在 0–{MAX_FEATHER_PIXELS} 之间")
        context = float(context_factor)
        if not math.isfinite(context) or not 1.0 <= context <= 100.0:
            raise ValueError(f"扩展系数 context_factor 必须是 1–100 之间的有限数值，当前为 {context_factor!r}")
        hipass = float(hipass_threshold)
        if not math.isfinite(hipass) or not 0.0 <= hipass <= 1.0:
            raise ValueError(f"遮罩高通滤波阈值 hipass_threshold 必须在 0–1 之间，当前为 {hipass_threshold!r}")
        if not 64 <= int(target_width) <= MAX_TARGET_SIZE:
            raise ValueError(f"输出目标宽度 target_width 必须在 64–{MAX_TARGET_SIZE} 之间，当前为 {target_width!r}")
        if not 64 <= int(target_height) <= MAX_TARGET_SIZE:
            raise ValueError(f"输出目标高度 target_height 必须在 64–{MAX_TARGET_SIZE} 之间，当前为 {target_height!r}")
        align_text = str(align_multiple).strip()
        if align_text not in ALIGN_CHOICES:
            raise ValueError(f"输出尺寸对齐倍数必须是 {ALIGN_CHOICES} 之一，当前为 {align_multiple!r}")

        stitcher, cropped_image, cropped_mask = crop_for_inpaint(
            image,
            mask,
            fill_holes=bool(fill_holes),
            expand_pixels=int(expand_pixels),
            invert=bool(invert),
            feather_pixels=int(feather_pixels),
            hipass_threshold=float(hipass_threshold),
            context_factor=float(context_factor),
            resize_to_target=bool(resize_to_target),
            target_width=int(target_width),
            target_height=int(target_height),
            align_multiple=int(align_text),
        )
        return io.NodeOutput(stitcher, cropped_image, cropped_mask)
