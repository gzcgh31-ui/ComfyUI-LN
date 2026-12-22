from __future__ import annotations

import math

from comfy_api.latest import io

FLOAT_STEP = 0.01
BOUND_LIMIT = 1_000_000_000.0


def resolve_float(value: float) -> float:
    """整理浮点数值：非有限值回退为 0，吸附到 0.01 的整数倍（半值向上）。"""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(number):
        return 0.0
    number = min(max(number, -BOUND_LIMIT), BOUND_LIMIT)
    return round(math.floor(number / FLOAT_STEP + 0.5) * FLOAT_STEP, 2)


class LNFloatValue(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LNFloatValue",
            display_name="浮点数 LN",
            category="LN/工具",
            description=(
                "浮点数值节点：增减步进 0.01，保留两位小数，范围不限（±10 亿以内）。"
                "适合给官方节点步进 0.1 太粗的参数（如 CFG、LoRA 强度）提供更细的数值，"
                "把参数转成输入口后连接本节点即可。"
            ),
            search_aliases=["浮点数", "浮点", "数值", "Float", "Float Value"],
            inputs=[
                io.Float.Input(
                    "value",
                    display_name="数值",
                    default=0.0,
                    min=-BOUND_LIMIT,
                    max=BOUND_LIMIT,
                    step=FLOAT_STEP,
                    display_mode=io.NumberDisplay.number,
                    tooltip="浮点数值，点箭头或拖动每次增减 0.01，也可以直接输入任意数值。",
                ),
            ],
            outputs=[
                io.Float.Output("float_value", display_name="浮点"),
            ],
        )

    @classmethod
    def execute(cls, value: float = 0.0) -> io.NodeOutput:
        return io.NodeOutput(resolve_float(value))
