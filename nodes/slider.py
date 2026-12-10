from __future__ import annotations

import math

from comfy_api.latest import io

VALUE_TYPES = ("整数", "浮点")
FLOAT_STEP = 0.05
BOUND_LIMIT = 1_000_000.0


def _finite(value: float, fallback: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return fallback
    return number if math.isfinite(number) else fallback


def resolve_slider(value_type: str, minimum: float, maximum: float, value: float) -> tuple[int, float]:
    """把滑杆数值按类型与范围整理成 (整数输出, 浮点输出)。

    - 范围自动纠正顺序（最小值大于最大值时互换），数值先钳制进范围。
    - 整数模式：取最接近的整数，浮点输出为该整数的浮点形式。
    - 浮点模式：吸附到 0.05 的整数倍（吸附后若越界则以边界为准），
      整数输出为四舍五入后的整数。
    """
    lo = _finite(minimum, 0.0)
    hi = _finite(maximum, 1.0)
    if lo > hi:
        lo, hi = hi, lo
    current = min(max(_finite(value, lo), lo), hi)
    if value_type == "整数":
        int_value = int(round(current))
        return int_value, float(int_value)
    float_value = round(round(current / FLOAT_STEP) * FLOAT_STEP, 2)
    float_value = min(max(float_value, lo), hi)
    return int(round(float_value)), float_value


class LNSlider(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LNSlider",
            display_name="LN-滑杆",
            category="LN/工具",
            description=(
                "滑杆数值节点：拖动滑杆输出数值。类型选「整数」时滑杆按 1 步进、"
                "整数输出为整数；选「浮点」时按 0.05 步进、浮点输出保留两位小数。"
                "两个输出口始终都有值，整数口与浮点口可按需要连接。"
            ),
            search_aliases=["滑杆", "滑条", "数值滑杆", "Slider", "Float Slider", "Int Slider"],
            inputs=[
                io.Combo.Input(
                    "value_type",
                    display_name="类型",
                    options=list(VALUE_TYPES),
                    default="浮点",
                    tooltip=(
                        "「整数」：滑杆每次变化 1，数值取整数；"
                        "「浮点」：滑杆每次变化 0.05，数值保留两位小数。"
                        "切换类型时当前数值会按新类型取整/吸附，范围不变。"
                    ),
                ),
                io.Float.Input(
                    "min_value",
                    display_name="最小值",
                    default=0.0,
                    min=-BOUND_LIMIT,
                    max=BOUND_LIMIT,
                    step=0.05,
                    display_mode=io.NumberDisplay.number,
                    tooltip="滑杆的下限。大于最大值时会自动互换。",
                ),
                io.Float.Input(
                    "max_value",
                    display_name="最大值",
                    default=1.0,
                    min=-BOUND_LIMIT,
                    max=BOUND_LIMIT,
                    step=0.05,
                    display_mode=io.NumberDisplay.number,
                    tooltip="滑杆的上限。小于最小值时会自动互换。",
                ),
                io.Float.Input(
                    "value",
                    display_name="数值",
                    default=0.0,
                    min=-BOUND_LIMIT,
                    max=BOUND_LIMIT,
                    step=FLOAT_STEP,
                    display_mode=io.NumberDisplay.slider,
                    tooltip=(
                        "拖动滑杆或直接输入数值，范围由最小值/最大值决定。"
                        "整数类型按 1 步进，浮点类型按 0.05 步进。"
                    ),
                ),
            ],
            outputs=[
                io.Int.Output("int_value", display_name="整数"),
                io.Float.Output("float_value", display_name="浮点"),
            ],
        )

    @classmethod
    def execute(
        cls,
        value_type: str = "浮点",
        min_value: float = 0.0,
        max_value: float = 1.0,
        value: float = 0.0,
    ) -> io.NodeOutput:
        int_value, float_value = resolve_slider(value_type, min_value, max_value, value)
        return io.NodeOutput(int_value, float_value)
