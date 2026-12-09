from __future__ import annotations

from typing import Any

from comfy_api.latest import io


def _is_empty(value: Any) -> bool:
    """判断任意类型的值是否为空。

    - None 视为空
    - 空字符串 "" / 空 bytes b"" 视为空
    - 支持 len() 且长度为 0 的容器/张量视为空（如 list、tuple、
      dict、set、torch.Tensor 批次为空等）
    - 数字、布尔、有内容的对象一律视为非空（注意：0 与 False 不是"空"）
    """
    if value is None:
        return True
    try:
        return len(value) == 0
    except Exception:  # noqa: BLE001 — 判空节点必须吞掉被测对象的任意异常
        # 不支持 __len__（TypeError）或 __len__ 本身抛错的值都视为有内容，
        # 判空节点不应因为被测对象的异常而崩溃。
        return False


class LNIsEmpty(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LNIsEmpty",
            display_name="LN-是否为空",
            category="LN/工具",
            description="判断任意类型输入是否为空：未连接或为空输出 true，有内容输出 false。",
            search_aliases=["是否为空", "空判断", "判空", "Is Empty", "Is Null", "Empty"],
            inputs=[
                io.AnyType.Input(
                    "value",
                    display_name="输入",
                    optional=True,
                    tooltip=(
                        "任意类型的输入。未连接（什么都没输入）时视为空值并输出 true；"
                        "连接了但内容为空（空字符串、空列表等）也输出 true，有内容时输出 false。"
                        "注意：纯空白字符串（如空格）视为非空。"
                    ),
                ),
            ],
            outputs=[
                io.Boolean.Output("is_empty", display_name="布尔"),
            ],
        )

    @classmethod
    def execute(cls, value: Any = None) -> io.NodeOutput:
        # 第一层：完全没连接 / 什么都没输入（value 为 None）→ 视为"输入了空值"，输出 true
        if value is None:
            return io.NodeOutput(True)
        # 第二层：已连接但有内容 → 按具体类型判断是否为空
        return io.NodeOutput(_is_empty(value))
