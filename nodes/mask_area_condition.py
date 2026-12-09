from __future__ import annotations

from typing import Any

import torch
from comfy_api.latest import io


MAX_SUMMARY_ITEMS = 12


def _normalize_masks(mask: Any) -> torch.Tensor:
    """将 MASK 输入规范化为 [B,H,W] 浮点张量。

    支持单张 [H,W]、批次 [B,H,W]，以及框架在列表输入模式下传入的张量列表。
    """
    if isinstance(mask, torch.Tensor):
        items = [mask]
    elif isinstance(mask, (list, tuple)):
        items = list(mask)
    else:
        raise TypeError("遮罩必须是 ComfyUI MASK 张量")

    if not items:
        raise ValueError("遮罩输入为空")

    normalized: list[torch.Tensor] = []
    spatial: tuple[int, int] | None = None
    expanded = False
    for item in items:
        if not isinstance(item, torch.Tensor):
            raise TypeError("遮罩必须是 ComfyUI MASK 张量")
        if item.ndim == 2:
            item = item.unsqueeze(0)
            expanded = True
        if item.ndim != 3:
            raise ValueError(f"遮罩必须是 [H,W] 或 [B,H,W]，当前维度为 {tuple(item.shape)}")
        if item.shape[0] <= 0:
            raise ValueError("遮罩批次不能为空")
        if item.shape[1] <= 0 or item.shape[2] <= 0:
            raise ValueError(f"遮罩宽高必须大于 0，当前为 {item.shape[2]}x{item.shape[1]}")
        if spatial is None:
            spatial = (int(item.shape[1]), int(item.shape[2]))
        elif spatial != (int(item.shape[1]), int(item.shape[2])):
            raise ValueError(f"同一批遮罩的宽高必须一致，当前为 {spatial[1]}x{spatial[0]} 与 {item.shape[2]}x{item.shape[1]}")
        # 逐张拍平成 [H,W] 后再统一堆成一批，避免张量列表叠加成 [N,B,H,W]
        normalized.append(item.detach().to(device="cpu", dtype=torch.float32).reshape(-1, item.shape[1], item.shape[2]))

    if len(normalized) == 1 and not expanded:
        return normalized[0]
    return torch.cat(normalized, dim=0)


def _normalize_image(image: Any) -> torch.Tensor:
    """将 IMAGE 输入规范化为 [B,H,W,C] 浮点张量。"""
    if not isinstance(image, torch.Tensor):
        raise TypeError("图像必须是 ComfyUI IMAGE 张量")
    if image.ndim != 4:
        raise ValueError(f"图像必须是 [B,H,W,C]，当前维度为 {tuple(image.shape)}")
    if image.shape[0] <= 0:
        raise ValueError("图像批次不能为空")
    if image.shape[1] <= 0 or image.shape[2] <= 0:
        raise ValueError(f"图像宽高必须大于 0，当前为 {image.shape[2]}x{image.shape[1]}")
    return image.detach().to(device="cpu", dtype=torch.float32)


def _unwrap_scalar(value: Any, label: str) -> Any:
    """取出控件值：列表输入模式下控件会包成单元素列表。"""
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError(f"{label} 不能为空")
        return value[0]
    return value


def _validate_thresholds(min_percent: Any, max_percent: Any) -> tuple[float, float]:
    """校验面积阈值：两者都在 0–100 之间，且上限不小于下限。"""
    minimum = float(_unwrap_scalar(min_percent, "面积下限"))
    maximum = float(_unwrap_scalar(max_percent, "面积上限"))
    if not 0.0 <= minimum <= 100.0:
        raise ValueError(f"面积下限必须在 0–100 之间，当前为 {minimum}")
    if not 0.0 <= maximum <= 100.0:
        raise ValueError(f"面积上限必须在 0–100 之间，当前为 {maximum}")
    if maximum < minimum:
        raise ValueError(f"面积上限（{maximum}）不能小于面积下限（{minimum}）")
    return minimum, maximum


def _summarize(
    percent: float,
    pixels: int,
    total: int,
    count: int,
    minimum: float,
    maximum: float,
    whole_batch: bool,
) -> str:
    """拼出给「统计结果」文本输出用的单行摘要。"""
    scope = "整批" if whole_batch else "单张"
    unit = "图" if whole_batch else "张"
    return (
        f"面积 {percent:.2f}%（{pixels}/{total} 像素，{scope}统计 {count} {unit}）"
        f"｜低于下限 {percent < minimum}｜区间内 {minimum <= percent <= maximum}"
        f"｜高于上限 {percent > maximum}｜遮罩为空 {pixels == 0}"
    )


def _batch_summary(percents: list[float]) -> str:
    """逐图统计时把所有结果压成一行文本摘要。"""
    head = "、".join(f"{index}: {percent:.2f}%" for index, percent in enumerate(percents[:MAX_SUMMARY_ITEMS]))
    if len(percents) > MAX_SUMMARY_ITEMS:
        head = f"{head}、…（共 {len(percents)} 张）"
    return f"逐图面积 {head}"


class LNMaskAreaCondition(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LNMaskAreaCondition",
            display_name="LN-遮罩面积条件",
            category="LN/遮罩",
            description=(
                "统计遮罩非零像素占画面的百分比，并按「面积下限/面积上限」判断大小："
                "输出是否低于下限、是否落在区间内、是否高于上限，以及原遮罩直通和文本摘要。"
            ),
            search_aliases=[
                "遮罩面积",
                "面积条件",
                "遮罩占比",
                "遮罩大小",
                "Mask Area",
                "Mask Area Condition",
                "Mask Coverage",
                "Area Threshold",
            ],
            inputs=[
                io.Mask.Input(
                    "mask",
                    display_name="遮罩",
                    tooltip=(
                        "需要统计的遮罩，支持 [H,W] 与 [B,H,W]。非零像素算作遮罩内；"
                        "百分比 = 非零像素数 ÷ 画面总像素数 × 100。"
                    ),
                ),
                io.Float.Input(
                    "min_percent",
                    display_name="面积下限",
                    default=10.0,
                    min=0.0,
                    max=100.0,
                    step=0.01,
                    display_mode=io.NumberDisplay.number,
                    tooltip="小于该百分比视为「遮罩太小」；设为 0 时只有完全空白的遮罩才算低于下限。",
                ),
                io.Float.Input(
                    "max_percent",
                    display_name="面积上限",
                    default=100.0,
                    min=0.0,
                    max=100.0,
                    step=0.01,
                    display_mode=io.NumberDisplay.number,
                    tooltip="大于该百分比视为「遮罩太大」；保持 100 表示不限制上限。",
                ),
                io.Boolean.Input(
                    "whole_batch",
                    display_name="整批统计",
                    default=False,
                    label_on="整批合并",
                    label_off="逐图统计",
                    tooltip=(
                        "关闭：每张遮罩单独统计，面积百分比与四个布尔判断都按图输出。"
                        "开启：整批合并统计，所有非零像素除以所有画面总像素，判断只输出一个合并结果。"
                    ),
                ),
                io.Image.Input(
                    "image",
                    display_name="图像",
                    optional=True,
                    tooltip=(
                        "可选。接了图像时用画面尺寸作为分母，并原样透传；"
                        "不接则用遮罩自身的宽高。"
                    ),
                ),
            ],
            outputs=[
                io.Float.Output(
                    "area_percent",
                    display_name="面积百分比",
                    is_output_list=True,
                    tooltip=(
                        "非零像素占画面的百分比（0–100）。单张与整批统计时是只有一个值的列表"
                        "（下游单值输入会自动取第一个元素）；逐图统计时每张一个值。"
                    ),
                ),
                io.Int.Output(
                    "pixel_count",
                    display_name="非零像素",
                    is_output_list=True,
                    tooltip=(
                        "统计范围内的非零像素数量。单张与整批统计时是只有一个值的列表"
                        "（下游单值输入会自动取第一个元素）；逐图统计时每张一个值。"
                    ),
                ),
                io.Boolean.Output(
                    "below_min",
                    display_name="低于下限",
                    is_output_list=True,
                    tooltip=(
                        "面积百分比小于「面积下限」时为 true。逐图统计时每张一个值；"
                        "单张与整批统计时是只有一个值的列表（下游单值输入会自动取第一个元素）。"
                    ),
                ),
                io.Boolean.Output(
                    "in_range",
                    display_name="区间内",
                    is_output_list=True,
                    tooltip=(
                        "面积百分比落在「面积下限」与「面积上限」之间（含边界）时为 true。"
                        "逐图统计时每张一个值；单张与整批统计时是只有一个值的列表。"
                    ),
                ),
                io.Boolean.Output(
                    "above_max",
                    display_name="高于上限",
                    is_output_list=True,
                    tooltip=(
                        "面积百分比大于「面积上限」时为 true。逐图统计时每张一个值；"
                        "单张与整批统计时是只有一个值的列表。"
                    ),
                ),
                io.Boolean.Output(
                    "is_empty",
                    display_name="遮罩为空",
                    is_output_list=True,
                    tooltip=(
                        "遮罩没有任何非零像素时为 true。逐图统计时逐张判断；"
                        "整批统计时整批都没有非零像素才为 true。"
                    ),
                ),
                io.String.Output(
                    "summary",
                    display_name="统计结果",
                    tooltip="一行文本摘要，包含面积百分比、像素数量以及各项判断结果。",
                ),
                io.Mask.Output(
                    "MASK",
                    display_name="遮罩",
                    tooltip="原样透传的输入遮罩，方便串在流程中间使用。",
                ),
                io.Image.Output(
                    "IMAGE",
                    display_name="图像",
                    tooltip="原样透传的可选输入图像；未接图像时输出由遮罩生成的三通道画面。",
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        mask: Any,
        min_percent: Any,
        max_percent: Any,
        whole_batch: Any = False,
        image: Any = None,
    ) -> io.NodeOutput:
        minimum, maximum = _validate_thresholds(min_percent, max_percent)
        batch_mode = bool(_unwrap_scalar(whole_batch, "整批统计"))

        masks = _normalize_masks(mask)
        batch, height, width = tuple(int(size) for size in masks.shape)
        counts = torch.sum(masks > 0.0, dim=(1, 2)).to(torch.long)

        if image is None:
            pixels_per_frame = height * width
        else:
            # 接了图像就以画面尺寸为分母，避免遮罩与图像尺寸不一致时百分比失真
            images = _normalize_image(image)
            if tuple(images.shape[1:3]) != (height, width):
                raise ValueError(
                    f"图像尺寸（{images.shape[2]}x{images.shape[1]}）与遮罩尺寸（{width}x{height}）不一致，"
                    "请先统一尺寸再统计面积"
                )
            pixels_per_frame = int(images.shape[1]) * int(images.shape[2])
            if int(images.shape[0]) != batch:
                raise ValueError(
                    f"图像批次数量（{int(images.shape[0])}）与遮罩批次数量（{batch}）不一致，"
                    "请对齐批次后再统计面积"
                )

        if batch_mode:
            pixels = int(counts.sum().item())
            total = pixels_per_frame * batch
            percent = (pixels / total) * 100.0 if total > 0 else 0.0
            percents = [percent]
            counts_out = [pixels]
            below = [percent < minimum]
            inside = [minimum <= percent <= maximum]
            above = [percent > maximum]
            empty = [pixels == 0]
            summary = _summarize(percent, pixels, total, batch, minimum, maximum, True)
        else:
            percents = [
                (int(counts[index].item()) / pixels_per_frame) * 100.0 if pixels_per_frame > 0 else 0.0
                for index in range(batch)
            ]
            counts_out = [int(counts[index].item()) for index in range(batch)]
            below = [value < minimum for value in percents]
            inside = [minimum <= value <= maximum for value in percents]
            above = [value > maximum for value in percents]
            empty = [value == 0 for value in counts_out]
            summary = (
                _summarize(percents[0], counts_out[0], pixels_per_frame, batch, minimum, maximum, False)
                if batch == 1
                else _batch_summary(percents)
            )

        print(
            f"[LNMaskAreaCondition] 面积下限 {minimum}% / 面积上限 {maximum}% / "
            f"{'整批统计' if batch_mode else '逐图统计'} → {summary}"
        )

        if image is None:
            # 生成的 IMAGE 是画面输出，钳制到 0–1，避免超范围的遮罩值让下游节点异常；
            # MASK 输出仍原样透传，不做钳制。
            image_out = masks.clamp(0.0, 1.0).unsqueeze(-1).repeat(1, 1, 1, 3)
        else:
            image_out = _normalize_image(image)

        # 面积/像素与四个布尔判断都是扁平列表输出：单张与整批都是单元素列表
        # （下游单值输入取第一个元素），逐图统计时逐张一个值，与 percents 等长。
        # 注意：声明了 is_output_list 的端口必须始终返回可迭代对象，
        # 返回标量会让 ComfyUI 合并结果时抛 TypeError。
        return io.NodeOutput(
            percents,
            counts_out,
            below,
            inside,
            above,
            empty,
            summary,
            masks,
            image_out,
        )
