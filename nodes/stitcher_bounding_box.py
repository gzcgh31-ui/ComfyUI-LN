from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from comfy_api.latest import io


# Inpaint Crop 输出的 stitcher 类型；沿用第三方节点注册的 "STITCHER" 名称即可对接
StitcherType = io.Custom("STITCHER")

# 拼接器中记录「裁剪区域在画布上的位置」的四个键
CROPPED_TO_CANVAS_KEYS = (
    "cropped_to_canvas_x",
    "cropped_to_canvas_y",
    "cropped_to_canvas_w",
    "cropped_to_canvas_h",
)


def _to_int(value: Any, key: str) -> int:
    """把拼接器里的一个数值转成 int，兼容张量、NumPy 标量与字符串。"""
    if value is None or isinstance(value, bool):
        raise ValueError(f"拼接器的 '{key}' 不是有效数值：{value!r}")

    item = getattr(value, "item", None)  # torch 张量 / NumPy 标量
    if callable(item):
        try:
            value = item()
        except Exception as error:  # 张量里不止一个元素时 .item() 会失败
            raise ValueError(f"拼接器的 '{key}' 不是单个数值：{value!r}") from error

    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"拼接器的 '{key}' 不是有效数值：{value!r}") from error

    if not math.isfinite(number):
        raise ValueError(f"拼接器的 '{key}' 不是有限数值：{value!r}")
    return int(round(number))


def _first_of_batch(value: Any, key: str) -> Any:
    """拼接器的坐标按图批次存成列表，本节点只取第一张图对应的值。"""
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) == 0:
            raise ValueError(f"拼接器的 '{key}' 是空列表，请检查 Inpaint Crop 是否正常执行")
        return value[0]
    return value


def cropped_to_canvas_box(stitcher: Any) -> tuple[int, int, int, int]:
    """从拼接器中读出裁剪区域在原图上的 (x, y, 宽度, 高度)。"""
    if not isinstance(stitcher, Mapping):
        raise TypeError(
            "拼接器输入必须是 Inpaint Crop 节点输出的 stitcher 字典，"
            f"当前收到的是 {type(stitcher).__name__}"
        )

    native = {"crop_x", "crop_y", "crop_width", "crop_height"} <= set(stitcher)
    keys = ("crop_x", "crop_y", "crop_width", "crop_height") if native else CROPPED_TO_CANVAS_KEYS
    box = []
    for key in keys:
        if key not in stitcher:
            raise ValueError(f"拼接器缺少 '{key}'，请连接 Inpaint Crop 的 stitcher 输出")
        box.append(_to_int(_first_of_batch(stitcher[key], key), key))

    x, y, width, height = box
    if not native:
        x -= _to_int(_first_of_batch(stitcher.get("canvas_to_orig_x", 0), "canvas_to_orig_x"), "canvas_to_orig_x")
        y -= _to_int(_first_of_batch(stitcher.get("canvas_to_orig_y", 0), "canvas_to_orig_y"), "canvas_to_orig_y")
    if width <= 0 or height <= 0:
        raise ValueError(f"拼接器的裁剪区域宽高必须大于 0，当前为 {width}x{height}")
    return x, y, width, height


class LNStitcherBoundingBox(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LNStitcherBoundingBox",
            display_name="LN-拼接器到边界框",
            category="LN/遮罩",
            description=(
                "读取 LN-遮罩裁剪或 Inpaint Crop 的拼接器，"
                "输出裁剪区域在原图上的左上角坐标与宽高，供裁剪、绘制或合成节点使用。"
                "坐标取批次中第一帧的值；裁剪框带补边（pad）时 X/Y 可能为负数。"
            ),
            search_aliases=[
                "拼接器到边界框",
                "拼接器边界框",
                "重绘区域",
                "裁剪区域",
                "Stitcher Bounding Box",
                "Cropped to Canvas",
                "Inpaint Crop",
            ],
            inputs=[
                StitcherType.Input(
                    "stitcher",
                    display_name="拼接器",
                    tooltip=(
                        "LN-遮罩裁剪或 Inpaint Crop 输出的拼接器，读取裁剪区域并换算为原图坐标。"
                    ),
                ),
            ],
            outputs=[
                io.Int.Output(
                    "x",
                    display_name="X 坐标",
                    tooltip=(
                        "裁剪区域左边缘在原图上的 X 坐标（取批次中第一帧）。"
                        "裁剪框带补边（pad）时可能为负数，表示区域伸出原图左边缘。"
                    ),
                ),
                io.Int.Output(
                    "y",
                    display_name="Y 坐标",
                    tooltip=(
                        "裁剪区域上边缘在原图上的 Y 坐标（取批次中第一帧）。"
                        "裁剪框带补边（pad）时可能为负数，表示区域伸出原图上边缘。"
                    ),
                ),
                io.Int.Output(
                    "width",
                    display_name="宽度",
                    tooltip="裁剪区域宽度（像素）。",
                ),
                io.Int.Output(
                    "height",
                    display_name="高度",
                    tooltip="裁剪区域高度（像素）。",
                ),
                io.BoundingBox.Output(
                    "bbox",
                    display_name="边界框",
                    tooltip=(
                        "同一个裁剪区域的 BOUNDING_BOX（原图坐标系，取批次中第一帧），"
                        "格式为 {\"x\": X 坐标, \"y\": Y 坐标, \"width\": 宽度, \"height\": 高度}。"
                        "裁剪框带补边（pad）时 x/y 可能为负数，下游若假设坐标非负需自行钳制。"
                    ),
                ),
            ],
        )

    @classmethod
    def execute(cls, stitcher: Any) -> io.NodeOutput:
        x, y, width, height = cropped_to_canvas_box(stitcher)
        bbox = {"x": x, "y": y, "width": width, "height": height}
        return io.NodeOutput(x, y, width, height, bbox)
