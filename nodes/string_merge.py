from __future__ import annotations

from collections.abc import Iterable, Mapping

from comfy_api.latest import io

_MAX_STRINGS = 50


def merge_strings(texts: Iterable[object], separator: str = "") -> str:
    """按顺序合并字符串；None 与空字符串跳过，不产生多余分隔符。"""
    parts = []
    for text in texts:
        if text is None:
            continue
        value = text if isinstance(text, str) else str(text)
        if value == "":
            continue
        parts.append(value)
    if len(parts) > _MAX_STRINGS:
        raise ValueError(f"合并字符串数量 {len(parts)} 超过上限 {_MAX_STRINGS} 个")
    return str(separator).join(parts)


class LNStringMerge(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        template = io.Autogrow.TemplatePrefix(
            io.String.Input(
                "text",
                display_name="字符串",
                tooltip="要合并的字符串；连接一个输入口后会自动多出下一个，最多 50 个。",
                force_input=True,
            ),
            prefix="text",
            min=1,
            max=_MAX_STRINGS,
        )
        return io.Schema(
            node_id="LNStringMerge",
            display_name="合并字符串 LN",
            category="LN/文本",
            description=(
                "把多个字符串按连接顺序合并成一个字符串。输入口动态增加（连一个多一个，"
                "最多 50 个）；分隔符输入框填写合并时插入的分隔内容，留空则直接首尾相接；"
                "空字符串会被跳过，不会产生多余分隔符。"
            ),
            search_aliases=["合并字符串", "字符串合并", "拼接文本", "String Merge", "Concat Text"],
            inputs=[
                io.Autogrow.Input(
                    "texts",
                    template=template,
                    display_name="字符串组",
                    tooltip="要合并的字符串组，按输入口从上到下的顺序合并。",
                ),
                io.String.Input(
                    "separator",
                    display_name="分隔符",
                    default="",
                    tooltip="合并时插入相邻字符串之间的内容，如逗号、空格；留空则直接相接。想用换行分隔可输入 \\n。",
                ),
            ],
            outputs=[
                io.String.Output("merged_text", display_name="合并文本"),
            ],
        )

    @classmethod
    def execute(cls, texts: Mapping[str, str] | None = None, separator: str = "") -> io.NodeOutput:
        values = list(texts.values()) if isinstance(texts, Mapping) else []
        sep = str(separator).replace("\\n", "\n").replace("\\t", "\t")
        return io.NodeOutput(merge_strings(values, sep))
