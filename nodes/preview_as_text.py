from __future__ import annotations

import json
from typing import Any

from comfy_api.latest import io


def preview_text(source: Any = None) -> str:
    """把任意输入转成文本，逻辑同 ComfyUI 核心 PreviewAny（Preview as Text）。

    字符串原样、数字/布尔 str()、其余先试 JSON（ensure_ascii=False，
    中文不转义），不行再 str()，再不行给固定提示。张量走 str()，
    打印选项与核心一致（edgeitems=6，只显示边缘元素）。
    """
    try:
        import torch

        torch.set_printoptions(edgeitems=6)
    except Exception:  # noqa: BLE001 - 无 torch 时纯文本转换照常工作
        torch = None
    try:
        if isinstance(source, str):
            return source
        if isinstance(source, (int, float, bool)):
            return str(source)
        if source is None:
            return "None"
        try:
            return json.dumps(source, indent=4, ensure_ascii=False)
        except Exception:  # noqa: BLE001 - 与核心一致，逐级回退
            try:
                return str(source)
            except Exception:  # noqa: BLE001
                return "source exists, but could not be serialized."
    finally:
        if torch is not None:
            torch.set_printoptions()


class LNPreviewAsTextNode(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LNPreviewAsTextNode",
            display_name="文本预览 LN",
            category="LN/工具",
            description=(
                "把任意类型的输入转成文本显示在节点里，"
                "同时输出字符串。右键任意节点选「添加文本预览」可快速接上，"
                "调试时看某个输出到底是什么值。"
            ),
            search_aliases=["文本预览", "预览文本", "Preview as Text", "PreviewAny", "调试"],
            is_output_node=True,
            inputs=[
                io.AnyType.Input(
                    "source",
                    display_name="输入",
                    optional=True,
                    tooltip="任意类型的输入，运行后在节点里以文本显示其值，并从「文本」输出。",
                ),
            ],
            outputs=[
                io.String.Output("text", display_name="文本"),
            ],
        )

    @classmethod
    def execute(cls, source: Any = None) -> io.NodeOutput:
        value = preview_text(source)
        return io.NodeOutput(value, ui={"text": (value,)})
