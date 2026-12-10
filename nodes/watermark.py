from __future__ import annotations

import numpy as np
import torch
from comfy_api.latest import io
from PIL import Image, ImageDraw

from .text_adder import _font_names, _load_font, _parse_rgba

HORIZONTAL_CHOICES = ("居中", "靠左", "靠右")
VERTICAL_CHOICES = ("居中", "靠上", "靠下")


def _font_choices() -> list[str]:
    names = _font_names()
    return names if names else ["思源黑体-常规 （随包）"]


def _frame_to_pil(frame: torch.Tensor) -> Image.Image:
    array = (frame.detach().cpu().float().clamp(0, 1).numpy() * 255).round().astype(np.uint8)
    if array.ndim == 2:
        array = array[:, :, None]
    if array.shape[2] == 1:
        array = np.repeat(array, 3, axis=2)
    return Image.fromarray(array)


def _pil_to_frame(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image).astype(np.float32) / 255.0
    return torch.from_numpy(array)


def _position(base_w: int, base_h: int, mark_w: int, mark_h: int,
              horizontal: str, vertical: str, x_offset_pct: int, y_offset_pct: int) -> tuple[int, int]:
    """单个水印的左上角坐标（偏移恒为非负：靠边时向内移，居中时向右/下移）。"""
    x_offset = int(base_w * x_offset_pct / 100)
    y_offset = int(base_h * y_offset_pct / 100)
    if horizontal == "靠左":
        x = x_offset
    elif horizontal == "靠右":
        x = base_w - mark_w - x_offset
    else:
        x = (base_w - mark_w) // 2 + x_offset
    if vertical == "靠上":
        y = y_offset
    elif vertical == "靠下":
        y = base_h - mark_h - y_offset
    else:
        y = (base_h - mark_h) // 2 + y_offset
    return x, y


def _text_layer(text: str, font_name: str, font_size: int, color: str, opacity: int) -> Image.Image:
    """把文字渲染成透明 RGBA 图层（四周留 10% 字号的安全边距）。"""
    font = _load_font(font_name, font_size)
    probe = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    left, top, right, bottom = probe.textbbox((0, 0), text, font=font)
    text_w = max(1, right - left)
    text_h = max(1, bottom - top)
    margin = int(font_size * 0.1)
    layer = Image.new("RGBA", (text_w + 2 * margin, text_h + 2 * margin), (0, 0, 0, 0))
    red, green, blue, _ = _parse_rgba(color, (255, 255, 255, 255))
    alpha = int(255 * opacity / 100)
    ImageDraw.Draw(layer).text((margin - left, margin - top), text, font=font, fill=(red, green, blue, alpha))
    return layer


def _image_layer(mark: Image.Image, size_percent: int, opacity: int) -> Image.Image:
    """把水印图按自身尺寸的百分比缩放，并按不透明度缩放其 alpha。"""
    layer = mark.convert("RGBA")
    new_w = max(1, int(layer.width * size_percent / 100))
    new_h = max(1, int(layer.height * size_percent / 100))
    if (new_w, new_h) != layer.size:
        layer = layer.resize((new_w, new_h), Image.LANCZOS)
    if opacity < 100:
        alpha = layer.getchannel("A").point(lambda value: int(value * opacity / 100))
        layer.putalpha(alpha)
    return layer


def _composite_at(overlay: Image.Image, layer: Image.Image, x: int, y: int) -> None:
    """把水印层按 alpha 合成到 overlay 的 (x, y) 处，超出部分裁掉（alpha 只作用一次）。"""
    left = max(0, -x)
    top = max(0, -y)
    right = min(layer.width, overlay.width - x)
    bottom = min(layer.height, overlay.height - y)
    if right <= left or bottom <= top:
        return
    piece = layer.crop((left, top, right, bottom))
    overlay.alpha_composite(piece, (x + left, y + top))


def _apply_watermark(base: Image.Image, layer: Image.Image, *,
                     horizontal: str, vertical: str, x_offset_pct: int, y_offset_pct: int,
                     tile: bool, spacing_pct: int) -> Image.Image:
    base = base.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    if tile:
        spacing = int(base.height * spacing_pct / 100)
        step_x = layer.width + spacing
        step_y = layer.height + spacing
        columns = base.width // step_x + 2
        rows = base.height // step_y + 2
        for i in range(columns):
            for j in range(rows):
                _composite_at(overlay, layer, i * step_x - layer.width, j * step_y - layer.height)
    else:
        x, y = _position(base.width, base.height, layer.width, layer.height,
                         horizontal, vertical, x_offset_pct, y_offset_pct)
        _composite_at(overlay, layer, x, y)
    return Image.alpha_composite(base, overlay)


class LNWatermark(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LNWatermark",
            display_name="LN-图像水印",
            category="LN/图像",
            description=(
                "给图像添加文字或图片水印：连接「水印图像」时用图片水印，否则用文字水印。"
                "文字大小按底图高度的百分比计算；图片水印按水印图自身尺寸的百分比缩放。"
                "支持位置、偏移、旋转、文字平铺与不透明度，批量图像逐帧处理。"
            ),
            search_aliases=["水印", "图像水印", "文字水印", "Watermark"],
            inputs=[
                io.Image.Input("image", display_name="图像"),
                io.String.Input(
                    "text",
                    display_name="水印文本",
                    default="水印",
                    tooltip="文字水印的内容。连接了「水印图像」时不生效；为空时不添加水印。",
                ),
                io.Combo.Input(
                    "font",
                    display_name="字体",
                    options=_font_choices(),
                    default=_font_choices()[0],
                    tooltip="文字水印的字体，只列出插件 fonts/ 文件夹中的字体；fonts/ 为空时首次使用自动下载默认字体。",
                ),
                io.Int.Input(
                    "size_percent",
                    display_name="水印大小百分比",
                    default=5,
                    min=0,
                    max=100,
                    step=1,
                    tooltip="文字水印：字号 = 底图高度 × 百分比；图片水印：按水印图自身宽高缩放（100 = 原始大小）。为 0 时不添加水印。",
                ),
                io.Int.Input(
                    "opacity",
                    display_name="水印不透明度",
                    default=50,
                    min=0,
                    max=100,
                    step=1,
                    tooltip="水印的不透明度（百分比）：0 完全透明，100 完全不透明。图片水印会按此比例缩放其自身透明度。",
                ),
                io.Combo.Input(
                    "horizontal",
                    display_name="水平位置",
                    options=list(HORIZONTAL_CHOICES),
                    default="居中",
                    tooltip="水印的水平位置：「居中」居中放置；「靠左」贴左边缘；「靠右」贴右边缘。平铺时不生效。",
                ),
                io.Combo.Input(
                    "vertical",
                    display_name="垂直位置",
                    options=list(VERTICAL_CHOICES),
                    default="居中",
                    tooltip="水印的垂直位置：「居中」居中放置；「靠上」贴上边缘；「靠下」贴下边缘。平铺时不生效。",
                ),
                io.Int.Input(
                    "x_offset_percent",
                    display_name="X偏移百分比",
                    default=0,
                    min=0,
                    max=50,
                    step=1,
                    tooltip="水平偏移，按底图宽度的百分比：靠左/靠右时向内移，居中时向右移。平铺时不生效。",
                ),
                io.Int.Input(
                    "y_offset_percent",
                    display_name="Y偏移百分比",
                    default=0,
                    min=0,
                    max=50,
                    step=1,
                    tooltip="垂直偏移，按底图高度的百分比：靠上/靠下时向内移，居中时向下移。平铺时不生效。",
                ),
                io.Color.Input(
                    "color",
                    display_name="文字颜色",
                    default="#ffffff",
                    tooltip="文字水印的颜色（取色器）。连接了「水印图像」时不生效。",
                ),
                io.Boolean.Input(
                    "tile",
                    display_name="水印平铺",
                    default=False,
                    tooltip="开启后文字水印按网格铺满整张图（每个字块各自旋转），水平/垂直位置与偏移不生效。图片水印不支持平铺。",
                ),
                io.Int.Input(
                    "angle",
                    display_name="水印角度",
                    default=0,
                    min=-90,
                    max=90,
                    step=1,
                    tooltip="水印旋转角度（度），正值逆时针，负值顺时针。",
                ),
                io.Int.Input(
                    "spacing_percent",
                    display_name="水印间距",
                    default=10,
                    min=0,
                    max=50,
                    step=1,
                    tooltip="平铺时字块之间的间距，按底图高度的百分比（横纵相同）。未平铺时不生效。",
                ),
                io.Boolean.Input(
                    "output_alpha",
                    display_name="输出透明通道",
                    default=False,
                    tooltip="关闭时输出不带透明通道（RGB）；开启时输出带透明通道（RGBA），底图的透明度会保留。",
                ),
                io.Image.Input(
                    "watermark_image",
                    display_name="水印图像",
                    optional=True,
                    tooltip="可选：连接后改用图片水印（文字、字体、颜色、平铺、间距不生效）。批量时按帧循环配对。",
                ),
            ],
            outputs=[
                io.Image.Output("image", display_name="图像"),
            ],
        )

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        text: str = "水印",
        font: str = "",
        size_percent: int = 5,
        opacity: int = 50,
        horizontal: str = "居中",
        vertical: str = "居中",
        x_offset_percent: int = 0,
        y_offset_percent: int = 0,
        color: str = "#ffffff",
        tile: bool = False,
        angle: int = 0,
        spacing_percent: int = 10,
        output_alpha: bool = False,
        watermark_image: torch.Tensor | None = None,
    ) -> io.NodeOutput:
        frames = image if image.ndim == 4 else image.unsqueeze(0)
        outputs: list[torch.Tensor] = []
        for index in range(frames.shape[0]):
            base = _frame_to_pil(frames[index])
            result = cls._watermark_frame(
                base,
                text=text,
                font=font,
                size_percent=size_percent,
                opacity=opacity,
                horizontal=horizontal,
                vertical=vertical,
                x_offset_percent=x_offset_percent,
                y_offset_percent=y_offset_percent,
                color=color,
                tile=tile,
                angle=angle,
                spacing_percent=spacing_percent,
                mark_frame=None if watermark_image is None else watermark_image[index % watermark_image.shape[0]],
            )
            if not output_alpha and result.mode == "RGBA":
                result = result.convert("RGB")
            outputs.append(_pil_to_frame(result))
        return io.NodeOutput(torch.stack(outputs))

    @classmethod
    def _watermark_frame(cls, base: Image.Image, *, mark_frame: torch.Tensor | None, **params) -> Image.Image:
        size_percent = int(params["size_percent"])
        if size_percent <= 0 or int(params["opacity"]) <= 0:
            return base.convert("RGBA")
        if mark_frame is not None:
            layer = _image_layer(_frame_to_pil(mark_frame), size_percent, int(params["opacity"]))
            tile = False
        else:
            text = str(params["text"] or "")
            if not text:
                return base.convert("RGBA")
            font_size = max(1, int(base.height * size_percent / 100))
            layer = _text_layer(text, params["font"], font_size, params["color"], int(params["opacity"]))
            tile = bool(params["tile"])
        angle = int(params["angle"])
        if angle != 0:
            layer = layer.rotate(angle, expand=True, resample=Image.BICUBIC)
        return _apply_watermark(
            base,
            layer,
            horizontal=params["horizontal"],
            vertical=params["vertical"],
            x_offset_pct=int(params["x_offset_percent"]),
            y_offset_pct=int(params["y_offset_percent"]),
            tile=tile,
            spacing_pct=int(params["spacing_percent"]),
        )
