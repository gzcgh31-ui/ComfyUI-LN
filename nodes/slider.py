from __future__ import annotations

import math

from comfy_api.latest import io

FLOAT_STEP = 0.05
BOUND_LIMIT = 1_000_000.0


def _finite(value: float, fallback: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return fallback
    return number if math.isfinite(number) else fallback


def resolve_slider(minimum: float, maximum: float, value: float) -> float:
    """把滑条数值按范围整理成浮点输出。

    范围自动纠正顺序（最小值大于最大值时互换），数值先钳制进范围，
    再吸附到 0.05 的整数倍（吸附后若越界则以边界为准）。
    """
    lo = _finite(minimum, 0.0)
    hi = _finite(maximum, 1.0)
    if lo > hi:
        lo, hi = hi, lo
    current = min(max(_finite(value, lo), lo), hi)
    # 与前端 Math.round 一致的“半值向上”，避免显示与实际输出差一个步进
    # （Python round 是银行家舍入，0.025 会吸附到 0.0 而前端显示 0.05）。
    snapped = round(math.floor(current / FLOAT_STEP + 0.5) * FLOAT_STEP, 2)
    return min(max(snapped, lo), hi)


class LNSlider(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LNSlider",
            display_name="LN-滑条",
            category="LN/工具",
            description=(
                "浮点滑条节点：拖动滑条输出浮点数值，步进 0.05，保留两位小数。"
                "最小值/最大值决定滑条范围，顺序写反时自动互换。"
            ),
            search_aliases=["滑条", "滑杆", "数值滑条", "Slider", "Float Slider"],
            inputs=[
                io.Float.Input(
                    "min_value",
                    display_name="最小值",
                    default=0.0,
                    min=-BOUND_LIMIT,
                    max=BOUND_LIMIT,
                    step=0.05,
                    display_mode=io.NumberDisplay.number,
                    tooltip="滑条的下限。大于最大值时会自动互换。",
                ),
                io.Float.Input(
                    "max_value",
                    display_name="最大值",
                    default=1.0,
                    min=-BOUND_LIMIT,
                    max=BOUND_LIMIT,
                    step=0.05,
                    display_mode=io.NumberDisplay.number,
                    tooltip="滑条的上限。小于最小值时会自动互换。",
                ),
                io.Float.Input(
                    "value",
                    display_name="数值",
                    default=0.0,
                    min=-BOUND_LIMIT,
                    max=BOUND_LIMIT,
                    step=FLOAT_STEP,
                    display_mode=io.NumberDisplay.slider,
                    tooltip="拖动滑条或直接输入数值，范围由最小值/最大值决定，每次变化 0.05。",
                ),
            ],
            outputs=[
                io.Float.Output("float_value", display_name="浮点"),
            ],
        )

    @classmethod
    def execute(
        cls,
        min_value: float = 0.0,
        max_value: float = 1.0,
        value: float = 0.0,
    ) -> io.NodeOutput:
        return io.NodeOutput(resolve_slider(min_value, max_value, value))
