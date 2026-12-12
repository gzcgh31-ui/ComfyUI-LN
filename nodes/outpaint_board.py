"""LN-外补画板：在画布上拖拽编辑外补区域，输出扩展后的图像与遮罩。

后端只做一件事：把 `pads`（左/右/上/下，正数外扩、负数裁掉原图）变成结果张量。
前端编辑器负责交互，并把拖拽/比例约束后的精确像素写进 `layout` 输入：

    {"source": [宽, 高], "ratio": "16:9", "unit": "百分比",
     "pads": [左, 右, 上, 下], "translated": false}

`source` 与本次执行图像尺寸一致时，后端直接采用 `pads`（预览即所得）；
不一致（预览图过期、手改控件、API 直接调用）时退回控件值，并只做 90% 保底裁剪。
"""

from __future__ import annotations

import json
import math
from typing import Any

import torch
import torch.nn.functional as F
from comfy_api.latest import io


PAD_LIMIT = 3000
MAX_LONG_SIDE = 8192
MULTIPLES = (0, 8, 16, 32, 64)
MAX_CROP_RATIO = 0.1
MAX_TOTAL_EDGE = 32768
MAX_TOTAL_PIXELS = 128_000_000
UNITS = ("百分比", "像素")
RATIOS = (
    "自由比例",
    "原始比例",
    "1:1",
    "2:3",
    "3:2",
    "3:4",
    "4:3",
    "5:7",
    "9:16",
    "16:9",
    "21:9",
    "1:2",
    "2:1",
)


def _nearest(value: float) -> int:
    """四舍五入取整（与前端 Math.floor(v + 0.5) 完全一致）。"""
    return math.floor(value + 0.5)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _scalar(value: Any, label: str) -> Any:
    """取出控件值：动态输入列表模式下控件会包成单元素列表。"""
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError(f"{label} 不能为空")
        return value[0]
    return value


def _parse_color(value: Any) -> tuple[int, int, int, float]:
    """解析 #RRGGBB / #RRGGBBAA；返回 (r, g, b, alpha)。"""
    text = str(value or "").strip()
    if len(text) not in (7, 9) or not text.startswith("#"):
        raise ValueError("外补颜色必须使用 #RRGGBB 或 #RRGGBBAA 格式")
    try:
        int(text[1:], 16)
    except ValueError:
        raise ValueError("外补颜色必须使用 #RRGGBB 或 #RRGGBBAA 格式") from None
    red = int(text[1:3], 16)
    green = int(text[3:5], 16)
    blue = int(text[5:7], 16)
    alpha = int(text[7:9], 16) / 255.0 if len(text) == 9 else 1.0
    return red, green, blue, alpha


def pads_from_widgets(
    unit: str,
    raw: tuple[int, int, int, int],
    width: int,
    height: int,
) -> list[int]:
    """按当前单位把控件值换算成像素；百分比按对应轴的边长截断取整。"""
    pads: list[int] = []
    for index, value in enumerate(raw):
        number = int(value)
        if unit == "百分比":
            base = width if index < 2 else height
            pads.append(int(number * base / 100))
        else:
            pads.append(number)
    return pads


def limit_crops(width: int, height: int, pads: list[int]) -> list[int]:
    """限制负向裁剪：单轴最多裁掉 10%，两侧按原比例分配，保证留下 90% 原图。"""
    result = [int(value) for value in pads]
    for first, second, size in ((0, 1, width), (2, 3, height)):
        crop_first = max(0, -result[first])
        crop_second = max(0, -result[second])
        budget = int(size * MAX_CROP_RATIO)
        if crop_first + crop_second > budget:
            cropped = _nearest(budget * crop_first / (crop_first + crop_second))
            if crop_first:
                result[first] = -cropped
            if crop_second:
                result[second] = -(budget - cropped)
    return result


def output_geometry(
    width: int,
    height: int,
    pads: list[int],
    maximum: int,
    multiple: int,
) -> dict[str, Any]:
    """计算最终输出几何。

    与前端 `web/lib/outpaint_geometry.js` 的 `outputGeometry` 逐行一致，
    由 `tests/outpaint_geometry_vectors.json` 的共享向量保证两端不漂移。

    规则：
    - `maximum > 0` 时等比缩小到长边不超过该值（只缩不放）。
    - `multiple > 0` 且只有单轴有外补时，把「没有外补的那条边」缩放到整数倍。
    - 两轴都有外补（或都没有）时，只增删外补色块区域，用安全边距保证不啃原图。
    - `maximum` 与 `multiple` 同时启用时两者都要满足：对齐目标先按
      `cap = (maximum // multiple) * multiple` 封顶；若按当前缩放连
      「不啃原图」的最小尺寸都超过 cap，则减小缩放重算。
    - `maximum < multiple` 时 maximum 为硬上限，该轴放弃整除对齐。
    - 最终输出长边超过 MAX_TOTAL_EDGE 时报错（按最终尺寸判断，
      已被 maximum 缩小的超大输入不受影响）。
    """
    left, right, top, bottom = (int(value) for value in pads)
    total_w = width + left + right
    total_h = height + top + bottom
    if total_w <= 0 or total_h <= 0:
        raise ValueError(f"外补/裁剪后尺寸无效：{total_w}×{total_h}")

    multiple_eff = multiple if (maximum <= 0 or maximum >= multiple) else 0
    scale = min(1.0, maximum / max(total_w, total_h)) if maximum > 0 else 1.0
    horizontal = left > 0 or right > 0
    vertical = top > 0 or bottom > 0

    if multiple_eff > 0 and horizontal != vertical:
        base = total_h if horizontal else total_w
        target = max(multiple_eff, _nearest(base * scale / multiple_eff) * multiple_eff)
        if maximum > 0 and target / base * max(total_w, total_h) > maximum:
            target = math.floor(base * scale / multiple_eff) * multiple_eff
        if target > 0:
            scale = target / base
    elif multiple_eff > 0 and not horizontal and not vertical:
        scale = max(scale, multiple_eff / min(total_w, total_h))
        if maximum > 0:
            scale = min(scale, maximum / max(total_w, total_h))

    cap = (maximum // multiple_eff) * multiple_eff if (maximum > 0 and multiple_eff > 0) else None

    scaled_w = scaled_h = 1
    adjustments = [0, 0, 0, 0]
    for _attempt in range(16):
        scaled_w = max(1, _nearest(total_w * scale))
        scaled_h = max(1, _nearest(total_h * scale))
        adjustments = [0, 0, 0, 0]
        shrink: float | None = None

        if multiple_eff > 0:
            for first, second, total, original in (
                (0, 1, scaled_w, total_w),
                (2, 3, scaled_h, total_h),
            ):
                pad_first, pad_second = int(pads[first]), int(pads[second])
                if pad_first <= 0 and pad_second <= 0:
                    if not horizontal and not vertical:
                        # 完全没有外补时，整图缩放取整会把多出来的像素从两侧均匀裁掉。
                        target = max(multiple_eff, math.floor(total / multiple_eff) * multiple_eff)
                        if cap is not None:
                            target = min(target, cap)
                        delta = target - total
                        adjustments[first] = -((-delta) // 2)
                        adjustments[second] = delta - adjustments[first]
                    continue
                # 缩放后每侧还剩下多少可裁的外补像素；负数侧没有可裁空间。
                safe_first = math.floor(max(0, pad_first) * total / original)
                safe_second = math.floor(max(0, pad_second) * total / original)
                extent = total - safe_first - safe_second
                minimum = math.ceil(extent / multiple_eff) * multiple_eff
                if cap is not None and minimum > cap:
                    # 按当前缩放无法在不啃原图的前提下满足上限，减小缩放重算。
                    factor = cap / extent if extent > 0 else 0.5
                    shrink = factor if shrink is None else min(shrink, factor)
                    continue
                target = max(multiple_eff, minimum, _nearest(total / multiple_eff) * multiple_eff)
                if cap is not None:
                    target = min(target, cap)
                delta = target - total
                positive_total = max(0, pad_first) + max(0, pad_second)
                amount = (
                    _nearest(abs(delta) * max(0, pad_first) / positive_total)
                    if positive_total
                    else 0
                )
                if delta < 0:
                    amount = min(safe_first, max(abs(delta) - safe_second, amount))
                    adjustments[first] = -amount
                else:
                    adjustments[first] = amount
                adjustments[second] = delta - adjustments[first]

        final_w = scaled_w + adjustments[0] + adjustments[1]
        final_h = scaled_h + adjustments[2] + adjustments[3]
        if maximum > 0 and max(final_w, final_h) > maximum:
            factor = maximum / max(final_w, final_h)
            shrink = factor if shrink is None else min(shrink, factor)

        if shrink is None:
            break
        if shrink >= 1.0:
            shrink = 0.999
        scale *= shrink
    else:
        raise ValueError(
            f"无法同时满足最大输出长边 {maximum} 与整除数 {multiple}：{total_w}×{total_h}"
        )

    final_w = scaled_w + adjustments[0] + adjustments[1]
    final_h = scaled_h + adjustments[2] + adjustments[3]
    if max(final_w, final_h) > MAX_TOTAL_EDGE:
        raise ValueError(f"外补/裁剪后尺寸 {final_w}×{final_h} 超出上限 {MAX_TOTAL_EDGE}")

    return {
        "scaled_w": scaled_w,
        "scaled_h": scaled_h,
        "width": final_w,
        "height": final_h,
        "adjustments": adjustments,
        "scale": scale,
    }


def resolve_layout(
    layout: Any,
    width: int,
    height: int,
    fallback: list[int],
) -> tuple[list[int], bool, bool]:
    """读取前端写入的布局 JSON。

    返回 (pads, translated, matched)：
    - `matched` 为 True 表示 `source` 与本次图像尺寸一致，`pads` 为前端精确值；
    - `translated` 为 True 表示用户平移过源图，pads 之和可能为 0，需跳过 90% 保底裁剪。
    """
    if not layout:
        return list(fallback), False, False
    try:
        data = json.loads(layout) if isinstance(layout, str) else layout
    except (ValueError, TypeError):
        return list(fallback), False, False
    if not isinstance(data, dict):
        return list(fallback), False, False
    exact = data.get("pads")
    source = data.get("source")
    if not (
        isinstance(exact, list)
        and len(exact) == 4
        and all(isinstance(value, (int, float)) and math.isfinite(value) for value in exact)
    ):
        return list(fallback), False, False
    if not (isinstance(source, list) and len(source) == 2):
        return list(fallback), False, False
    try:
        source_size = (_nearest(float(source[0])), _nearest(float(source[1])))
    except (TypeError, ValueError):
        return list(fallback), False, False
    if source_size != (width, height):
        return list(fallback), False, False
    pads = [
        max(-MAX_TOTAL_EDGE, min(MAX_TOTAL_EDGE, _nearest(float(value))))
        for value in exact
    ]
    total_w = width + pads[0] + pads[1]
    total_h = height + pads[2] + pads[3]
    translated = data.get("translated") is True and total_w > 0 and total_h > 0
    return pads, translated, True


def _normalize_image(image: Any) -> torch.Tensor:
    """规范化为 [B,H,W,C] 的 float32 张量，保留原设备。"""
    if not isinstance(image, torch.Tensor):
        raise TypeError("图像必须是 ComfyUI IMAGE 张量")
    if image.ndim != 4:
        raise ValueError(f"图像必须是 [B,H,W,C]，当前维度为 {tuple(image.shape)}")
    if image.shape[0] <= 0:
        raise ValueError("图像批次不能为空")
    if image.shape[1] <= 0 or image.shape[2] <= 0:
        raise ValueError(f"图像宽高必须大于 0，当前为 {image.shape[2]}x{image.shape[1]}")
    return image if image.dtype == torch.float32 else image.to(torch.float32)


def _normalize_mask(
    mask: Any,
    batch: int,
    height: int,
    width: int,
    image: torch.Tensor,
) -> torch.Tensor:
    """把遮罩对齐到图像的批次、尺寸、设备与精度。"""
    if not isinstance(mask, torch.Tensor):
        raise TypeError("遮罩必须是 ComfyUI MASK 张量")
    masks = mask.to(device=image.device, dtype=image.dtype)
    if masks.ndim == 2:
        masks = masks.unsqueeze(0)
    if masks.ndim != 3:
        raise ValueError(f"遮罩必须是 [H,W] 或 [B,H,W]，当前维度为 {tuple(masks.shape)}")
    if masks.shape[0] <= 0:
        raise ValueError("遮罩批次不能为空")
    if tuple(masks.shape[1:3]) != (height, width):
        masks = F.interpolate(
            masks.unsqueeze(1),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)
    indices = torch.arange(batch, device=masks.device).clamp(max=masks.shape[0] - 1)
    return masks[indices]


def outpaint(
    image: torch.Tensor,
    pads: list[int],
    maximum: int,
    multiple: int,
    color: str,
    mask: Any = None,
) -> tuple[torch.Tensor, torch.Tensor, bool, dict[str, Any]]:
    """按 pads 生成外补结果。

    - 正 pads：用 `color` 铺底，源图居中拷贝；
    - 负 pads：直接从源图裁掉对应区域；
    - 接遮罩时，源图区域按遮罩把画面 lerp 到 `color`（等于「用颜色填掉遮罩内内容」）；
    - 输出遮罩：外补区域为 1、源图区域保留输入遮罩（未接遮罩则为 0）。
    """
    image = _normalize_image(image)
    batch, height, width, channels = (int(size) for size in image.shape)
    left, right, top, bottom = (int(value) for value in pads)
    total_w = width + left + right
    total_h = height + top + bottom
    if total_w <= 0 or total_h <= 0:
        raise ValueError(f"外补/裁剪后尺寸无效：{total_w}×{total_h}")

    red, green, blue, alpha = _parse_color(color)
    color_pixel = image.new_zeros(channels)
    color_pixel[: min(3, channels)] = image.new_tensor([red, green, blue])[: min(3, channels)] / 255.0
    if channels >= 4:
        color_pixel[3] = alpha

    source_x = min(width, max(0, -left))
    source_y = min(height, max(0, -top))
    end_x = min(width, max(0, total_w - left))
    end_y = min(height, max(0, total_h - top))
    if end_x <= source_x or end_y <= source_y:
        raise ValueError(f"外补/裁剪后没有保留任何源图区域：{end_x - source_x}×{end_y - source_y}")

    source = image[:, source_y:end_y, source_x:end_x]
    cropped_h, cropped_w = int(source.shape[1]), int(source.shape[2])
    left = min(total_w, max(0, left))
    top = min(total_h, max(0, top))
    pads = [left, total_w - left - cropped_w, top, total_h - top - cropped_h]

    if mask is None:
        source_mask = image.new_zeros((batch, height, width))
    else:
        source_mask = _normalize_mask(mask, batch, height, width, image)
    source_mask = source_mask[:, source_y:end_y, source_x:end_x]

    # 先算几何（含最终尺寸上限校验），再分配画布，避免超大 pads 先 OOM 后报错。
    geometry = output_geometry(cropped_w, cropped_h, pads, int(maximum), int(multiple))
    target = (geometry["scaled_h"], geometry["scaled_w"])

    # 总像素上限：单边上限挡不住 32768×32768 这类画布（float32 约 13GB）。
    if batch * total_w * total_h > MAX_TOTAL_PIXELS:
        raise ValueError(
            f"外补/裁剪后画布 {total_w}×{total_h}（批次 {batch}）超过总像素上限 "
            f"{MAX_TOTAL_PIXELS // 1_000_000}MP，请减小外补范围或先缩小图片"
        )

    if max(total_w, total_h) <= MAX_TOTAL_EDGE:
        canvas_h = cropped_h + top + pads[3]
        canvas_w = cropped_w + left + pads[1]
        canvas = color_pixel.expand(batch, canvas_h, canvas_w, channels).clone()
        canvas[:, top : top + cropped_h, left : left + cropped_w] = (
            source
            if mask is None
            else torch.lerp(source, color_pixel, source_mask.clamp(0.0, 1.0).unsqueeze(-1))
        )
        out_mask = image.new_ones((batch, canvas_h, canvas_w))
        out_mask[:, top : top + cropped_h, left : left + cropped_w] = source_mask

        if (canvas_h, canvas_w) != target:
            canvas = F.interpolate(
                canvas.movedim(-1, 1),
                size=target,
                mode="bilinear",
                align_corners=False,
                antialias=True,
            ).movedim(1, -1)
            out_mask = F.interpolate(
                out_mask.unsqueeze(1),
                size=target,
                mode="bilinear",
                align_corners=False,
                antialias=True,
            ).squeeze(1)
    else:
        # 总尺寸超过上限但已被 maximum 缩小：直接在缩放后的分辨率上拼画布，
        # 不分配原始总尺寸的中间画布。
        scale = geometry["scale"]
        scaled_w, scaled_h = geometry["scaled_w"], geometry["scaled_h"]
        src_w = max(1, _nearest(cropped_w * scale))
        src_h = max(1, _nearest(cropped_h * scale))
        resized_source = F.interpolate(
            source.movedim(-1, 1),
            size=(src_h, src_w),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        ).movedim(1, -1)
        resized_mask = F.interpolate(
            source_mask.unsqueeze(1),
            size=(src_h, src_w),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        ).squeeze(1)
        offset_x = min(max(0, _nearest(left * scale)), max(0, scaled_w - src_w))
        offset_y = min(max(0, _nearest(top * scale)), max(0, scaled_h - src_h))
        canvas = color_pixel.expand(batch, scaled_h, scaled_w, channels).clone()
        canvas[:, offset_y : offset_y + src_h, offset_x : offset_x + src_w] = (
            resized_source
            if mask is None
            else torch.lerp(
                resized_source, color_pixel, resized_mask.clamp(0.0, 1.0).unsqueeze(-1)
            )
        )
        out_mask = image.new_ones((batch, scaled_h, scaled_w))
        out_mask[:, offset_y : offset_y + src_h, offset_x : offset_x + src_w] = resized_mask

    adjust_left, adjust_right, adjust_top, adjust_bottom = geometry["adjustments"]
    keep_y0 = max(0, -adjust_top)
    keep_y1 = target[0] - max(0, -adjust_bottom)
    keep_x0 = max(0, -adjust_left)
    keep_x1 = target[1] - max(0, -adjust_right)
    canvas = canvas[:, keep_y0:keep_y1, keep_x0:keep_x1]
    out_mask = out_mask[:, keep_y0:keep_y1, keep_x0:keep_x1]

    if any(value > 0 for value in geometry["adjustments"]):
        final_h, final_w = geometry["height"], geometry["width"]
        final = color_pixel.expand(batch, final_h, final_w, channels).clone()
        final_mask = image.new_ones((batch, final_h, final_w))
        offset_x = max(0, adjust_left)
        offset_y = max(0, adjust_top)
        final[
            :, offset_y : offset_y + canvas.shape[1], offset_x : offset_x + canvas.shape[2]
        ] = canvas
        final_mask[
            :, offset_y : offset_y + out_mask.shape[1], offset_x : offset_x + out_mask.shape[2]
        ] = out_mask
        canvas, out_mask = final, final_mask

    outpainted = any(value > 0 for value in pads)
    return canvas, out_mask, outpainted, geometry


class LNOutpaintBoard(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LNOutpaintBoard",
            display_name="LN-外补画板",
            category="LN/图像",
            description=(
                "在节点里直接拖拽编辑外补区域：四条边可外扩或裁剪，支持比例锁定、"
                "最大输出长边与整除数对齐，输出扩展后的图像、遮罩以及是否存在外补。"
            ),
            search_aliases=[
                "外补画板",
                "外补",
                "扩图",
                "画布扩展",
                "Outpaint",
                "Outpaint Board",
                "Canvas Expand",
                "Pad Image",
            ],
            inputs=[
                io.Image.Input(
                    "image",
                    display_name="图像",
                    tooltip="要外补的画面。编辑器会读取该输入的上游图像做实时预览。",
                ),
                io.Combo.Input(
                    "unit",
                    display_name="单位",
                    options=list(UNITS),
                    default="百分比",
                    tooltip="四边外补数值的单位：「百分比」按原图对应边长的百分比计（左右用宽度、上下用高度），截断取整；「像素」按像素数计。",
                ),
                io.Int.Input(
                    "left",
                    display_name="左",
                    default=0,
                    min=-PAD_LIMIT,
                    max=PAD_LIMIT,
                    step=1,
                    display_mode=io.NumberDisplay.number,
                    tooltip="正数向左外扩，负数裁掉左侧原图；单轴最多裁掉 10%。",
                ),
                io.Int.Input(
                    "right",
                    display_name="右",
                    default=0,
                    min=-PAD_LIMIT,
                    max=PAD_LIMIT,
                    step=1,
                    display_mode=io.NumberDisplay.number,
                    tooltip="正数向右外扩，负数裁掉右侧原图；单轴最多裁掉 10%。",
                ),
                io.Int.Input(
                    "top",
                    display_name="上",
                    default=0,
                    min=-PAD_LIMIT,
                    max=PAD_LIMIT,
                    step=1,
                    display_mode=io.NumberDisplay.number,
                    tooltip="正数向上外扩，负数裁掉上方原图；单轴最多裁掉 10%。",
                ),
                io.Int.Input(
                    "bottom",
                    display_name="下",
                    default=0,
                    min=-PAD_LIMIT,
                    max=PAD_LIMIT,
                    step=1,
                    display_mode=io.NumberDisplay.number,
                    tooltip="正数向下外扩，负数裁掉下方原图；单轴最多裁掉 10%。",
                ),
                io.Int.Input(
                    "max_side",
                    display_name="最大输出长边",
                    default=0,
                    min=0,
                    max=MAX_LONG_SIDE,
                    step=128,
                    display_mode=io.NumberDisplay.number,
                    tooltip="输出长边上限，0 表示不限制；只会等比缩小，不会放大。",
                ),
                io.Combo.Input(
                    "multiple",
                    display_name="整除数",
                    options=list(MULTIPLES),
                    default=0,
                    tooltip=(
                        "把输出对齐到该整数倍。单轴外补时缩放整图保证贴边，"
                        "双轴外补时只增删外补色块，不触碰原图。0 表示不对齐；与最大输出长边同时启用时两者都满足（对齐目标不超过长边上限）。"
                    ),
                ),
                io.Color.Input(
                    "color",
                    display_name="外补颜色",
                    default="#808080",
                    tooltip="外扩区域的填充底色；支持 #RRGGBB，带 8 位时第 4 通道写入 Alpha。",
                ),
                io.Mask.Input(
                    "mask",
                    display_name="遮罩",
                    optional=True,
                    tooltip=(
                        "可选。接了遮罩时，源图区域内按遮罩把画面填成外补颜色，"
                        "同时作为输出遮罩的源图部分。"
                    ),
                ),
                io.String.Input(
                    "layout",
                    display_name="布局数据",
                    default="",
                    socketless=True,
                    advanced=True,
                    tooltip="由编辑器自动维护的精确像素布局，不需要手动填写。",
                ),
            ],
            outputs=[
                io.Image.Output(
                    "IMAGE",
                    display_name="图像",
                    tooltip="外补/裁剪后的图像；外扩区域为外补颜色，批次数量与输入一致。",
                ),
                io.Mask.Output(
                    "MASK",
                    display_name="遮罩",
                    tooltip="外补区域为 1（白），源图区域保留输入遮罩；未接遮罩时源图区域为 0。",
                ),
                io.Boolean.Output(
                    "outpainted",
                    display_name="外补是否存在",
                    tooltip="四条边里存在正向外扩时为 true；只做裁剪时为 false。",
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        unit: Any,
        left: Any,
        right: Any,
        top: Any,
        bottom: Any,
        max_side: Any,
        multiple: Any,
        color: Any,
        mask: Any = None,
        layout: Any = "",
    ) -> io.NodeOutput:
        unit = str(_scalar(unit, "单位"))
        if unit not in UNITS:
            raise ValueError(f"单位必须是 {'/'.join(UNITS)}，当前为 {unit}")
        raw = (
            int(_scalar(left, "左")),
            int(_scalar(right, "右")),
            int(_scalar(top, "上")),
            int(_scalar(bottom, "下")),
        )
        maximum = int(_scalar(max_side, "最大输出长边"))
        if maximum < 0:
            raise ValueError(f"最大输出长边不能为负数，当前为 {maximum}")
        multiple = int(_scalar(multiple, "整除数"))
        if multiple not in MULTIPLES:
            raise ValueError(f"整除数必须是 {MULTIPLES} 之一，当前为 {multiple}")

        images = _normalize_image(image)
        _batch, height, width, _channels = (int(size) for size in images.shape)

        pads = pads_from_widgets(unit, raw, width, height)
        pads, translated, matched = resolve_layout(layout, width, height, pads)
        if not translated:
            pads = limit_crops(width, height, pads)

        result, result_mask, outpainted, geometry = outpaint(
            images, pads, maximum, multiple, str(_scalar(color, "外补颜色")), mask
        )

        print(
            f"[LNOutpaintBoard] 输入 {width}×{height} / 源图 {width + pads[0] + pads[1]}"
            f"×{height + pads[2] + pads[3]} / pads {pads} / 整除数 {multiple} / "
            f"长边上限 {maximum or '无'} / 输出 {geometry['width']}×{geometry['height']}"
            f"{'（布局来自编辑器）' if matched else '（按控件值）'} / 外补 {outpainted}"
        )
        return io.NodeOutput(result, result_mask, outpainted)
