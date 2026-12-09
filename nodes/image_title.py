from __future__ import annotations

import os
from enum import Enum
from pathlib import Path

import numpy as np
import torch
from comfy_api.latest import io
from PIL import Image, ImageDraw, ImageFont


class LNTitlePosition(Enum):
    """标题相对图片的绘制位置。"""

    OUTSIDE_TOP = "outside_top"
    INSIDE_TOP = "inside_top"
    MIDDLE = "middle"
    INSIDE_BOTTOM = "inside_bottom"
    OUTSIDE_BOTTOM = "outside_bottom"


class LNTitleAlign(Enum):
    """标题文字在标题栏内的水平对齐方式。"""

    LEFT = "left"
    CENTER = "center"
    RIGHT = "right"


class LNOutputSize(Enum):
    """绘制标题前按最长边缩放的档位。"""

    ORIGINAL = "original"
    K1 = "1k"
    K2 = "2k"
    K4 = "4k"


_INSIDE_POSITIONS = frozenset(
    {
        LNTitlePosition.INSIDE_TOP,
        LNTitlePosition.MIDDLE,
        LNTitlePosition.INSIDE_BOTTOM,
    }
)

_LONG_EDGE_TARGETS: dict[LNOutputSize, int] = {
    LNOutputSize.ORIGINAL: 0,
    LNOutputSize.K1: 1024,
    LNOutputSize.K2: 2048,
    LNOutputSize.K4: 4096,
}

_FONT_ENV_KEY = "COMFYUI_LN_TITLE_FONT"
_PROJECT_FONT_DIR = Path(__file__).resolve().parents[1] / "fonts"
_FONT_FILE_NAMES = (
    "NotoSansSC-Regular.otf",
    "NotoSansCJKsc-Regular.otf",
    "SourceHanSansCN-Regular.otf",
    "msyh.ttc",
    "msyh.ttf",
    "PingFang.ttc",
    "Hiragino Sans GB.ttc",
    "wqy-microhei.ttc",
    "wqy-zenhei.ttc",
    "NotoSansCJK-Regular.ttc",
    "NotoSansSC-Regular.ttf",
    "DejaVuSans.ttf",
    "Arial Unicode.ttf",
)
_FONT_DIRECTORIES = (
    _PROJECT_FONT_DIR,
    Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts",
    Path("/usr/share/fonts"),
    Path("/usr/local/share/fonts"),
    Path.home() / ".local" / "share" / "fonts",
    Path("/System/Library/Fonts"),
    Path("/Library/Fonts"),
)
_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}
_UNRESOLVED = object()
_FONT_FILE: str | None | object = _UNRESOLVED
_FONT_WARNED = False


def _warn_font_fallback(message: str) -> None:
    """字体回退只警告一次，避免批次处理时刷屏。"""
    global _FONT_WARNED
    if not _FONT_WARNED:
        _FONT_WARNED = True
        print(f"[LN-图片标题] 警告：{message}")


def _resolve_color(value: str, label: str) -> tuple[int, int, int]:
    """把 #RGB / #RRGGBB / #RRGGBBAA 颜色解析为 RGB 三元组。

    8 位写法中的 Alpha 分量会被忽略（标题底色透明度由单独控件控制）。
    """
    text = str(value).strip()
    if text.startswith("#"):
        text = text[1:]
    if len(text) == 3:
        text = "".join(channel * 2 for channel in text)
    if len(text) not in (6, 8):
        raise ValueError(
            f"{label}必须使用 #RRGGBB 或 #RGB 格式，当前为 {value!r}"
        )
    try:
        int(text, 16)
        return tuple(int(text[index : index + 2], 16) for index in (0, 2, 4))
    except ValueError as error:
        raise ValueError(
            f"{label}必须使用 #RRGGBB 或 #RGB 格式，当前为 {value!r}"
        ) from error


def _scale_long_edge(
    image: torch.Tensor,
    output_size: LNOutputSize,
) -> torch.Tensor:
    """按最长边把图片缩放到目标档位，保持宽高比；原始尺寸时原样返回。"""
    target = _LONG_EDGE_TARGETS[output_size]
    if target == 0:
        return image
    height, width = image.shape[1:3]
    scale = target / max(height, width)
    target_width = max(1, round(width * scale))
    target_height = max(1, round(height * scale))
    if (target_height, target_width) == (height, width):
        return image
    samples = image.detach().to(device="cpu", dtype=torch.float32).movedim(-1, 1)
    samples = torch.nn.functional.interpolate(
        samples,
        size=(target_height, target_width),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )
    samples = samples.movedim(1, -1).clamp(0.0, 1.0).contiguous()
    return samples.to(device=image.device, dtype=image.dtype)


def _batch_to_rgba(image: torch.Tensor) -> list[Image.Image]:
    """把 [B,H,W,C] IMAGE 张量逐张转换为 PIL RGBA 图像。"""
    frames: list[Image.Image] = []
    for item in image:
        array = item.detach().to(device="cpu", dtype=torch.float32).numpy()
        array = np.clip(array * 255.0, 0, 255).astype(np.uint8)
        if array.shape[-1] == 1:
            array = np.repeat(array, 3, axis=-1)
        channels = array.shape[-1]
        if channels == 3:
            frames.append(Image.fromarray(array, mode="RGB").convert("RGBA"))
        elif channels == 4:
            frames.append(Image.fromarray(array, mode="RGBA"))
        else:
            raise ValueError(f"图像通道数必须为 1、3 或 4，当前为 {channels}")
    return frames


def _find_font_file() -> str | None:
    override = os.environ.get(_FONT_ENV_KEY)
    if override:
        if os.path.isfile(override):
            return override
        _warn_font_fallback(
            f"环境变量 {_FONT_ENV_KEY} 指向的字体文件不存在：{override}，已改用自动查找。"
        )
    for directory in _FONT_DIRECTORIES:
        for name in _FONT_FILE_NAMES:
            candidate = directory / name
            if candidate.is_file():
                return str(candidate)
    # 兜底递归扫描覆盖全部字体目录（含 macOS 的系统字体目录与插件自带 fonts/）。
    for directory in _FONT_DIRECTORIES:
        if not directory.is_dir():
            continue
        try:
            files = sorted(directory.rglob("*.tt[cf]")) + sorted(
                directory.rglob("*.otf")
            )
        except OSError:
            continue
        preferred = [
            path
            for path in files
            if "cjk" in path.name.lower()
            or "noto" in path.name.lower()
            or "思源" in path.name
        ]
        if preferred:
            return str(preferred[0])
        if files:
            return str(files[0])
    return None


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """按字号加载标题字体；优先使用可显示中文的字体文件。"""
    global _FONT_FILE
    if _FONT_FILE is _UNRESOLVED:
        _FONT_FILE = _find_font_file()
    key = (_FONT_FILE or "", size)
    cached = _FONT_CACHE.get(key)
    if cached is not None:
        return cached

    font: ImageFont.FreeTypeFont | ImageFont.ImageFont
    if key[0]:
        try:
            font = ImageFont.truetype(key[0], size=size)
        except OSError:
            _warn_font_fallback(
                f"字体文件 {key[0]} 加载失败，已回退到 PIL 默认字体，中文可能无法显示。"
            )
            font = ImageFont.load_default(size=size)
    else:
        _warn_font_fallback(
            "未找到可用的中文字体，已回退到 PIL 默认字体，中文可能无法显示；"
            f"可通过环境变量 {_FONT_ENV_KEY} 指定字体文件。"
        )
        try:
            font = ImageFont.load_default(size=size)
        except TypeError:
            font = ImageFont.load_default()
    _FONT_CACHE[key] = font
    return font


def _text_origin(
    draw: ImageDraw.ImageDraw,
    title: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    *,
    canvas_width: int,
    bar_height: int,
    text_padding: int,
    text_align: LNTitleAlign,
) -> tuple[int, int]:
    """计算标题文字的绘制坐标，已把 textbbox 的偏移抵消掉。"""
    left, top, right, bottom = draw.textbbox((0, 0), title, font=font)
    text_width = right - left
    text_height = bottom - top
    if text_align is LNTitleAlign.LEFT:
        x = text_padding - left
    elif text_align is LNTitleAlign.RIGHT:
        x = canvas_width - text_padding - text_width - left
    else:
        x = (canvas_width - text_width) // 2 - left
    y = (bar_height - text_height) // 2 - top
    return x, y


_MIN_FONT_SIZE = 8


def _fit_text(
    draw: ImageDraw.ImageDraw,
    title: str,
    font_size: int,
    *,
    max_width: int,
    max_height: int,
) -> tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, str]:
    """把标题适配到可用区域：先逐步缩小字号，最小字号仍超宽时省略号截断。"""
    max_width = max(1, max_width)
    max_height = max(1, max_height)
    size = max(_MIN_FONT_SIZE, int(font_size))
    font = _load_font(size)
    while True:
        left, top, right, bottom = draw.textbbox((0, 0), title, font=font)
        width, height = right - left, bottom - top
        if width <= max_width and height <= max_height:
            return font, title
        if size <= _MIN_FONT_SIZE:
            break
        scale = min(max_width / max(width, 1), max_height / max(height, 1))
        reduced = max(_MIN_FONT_SIZE, int(size * scale))
        size = reduced if reduced < size else size - 1
        font = _load_font(size)

    # 最小字号仍放不下：逐字截断并加省略号，保证文字不溢出色条。
    text = title
    while text:
        candidate = text + "…"
        left, _, right, _ = draw.textbbox((0, 0), candidate, font=font)
        if right - left <= max_width:
            return font, candidate
        text = text[:-1]
    return font, "…"


def _draw_bar(
    draw: ImageDraw.ImageDraw,
    title: str,
    font_size: int,
    *,
    canvas_width: int,
    bar_height: int,
    text_padding: int,
    text_align: LNTitleAlign,
    text_color: tuple[int, int, int],
) -> None:
    if not title:
        return
    font, fitted = _fit_text(
        draw,
        title,
        font_size,
        max_width=canvas_width - 2 * text_padding,
        max_height=bar_height,
    )
    x, y = _text_origin(
        draw,
        fitted,
        font,
        canvas_width=canvas_width,
        bar_height=bar_height,
        text_padding=text_padding,
        text_align=text_align,
    )
    draw.text((x, y), fitted, font=font, fill=(*text_color, 255))


def _add_title(
    frame: Image.Image,
    title: str,
    *,
    position: LNTitlePosition,
    bar_color: tuple[int, int, int],
    bar_opacity: int,
    bar_height: int,
    font_size: int,
    text_color: tuple[int, int, int],
    text_align: LNTitleAlign,
    text_padding: int,
) -> Image.Image:
    """在单张图片上绘制标题，返回新图片。

    标题为空时不绘制色条；图外位置仍需扩展画布以保持批次等高，
    扩展区用相邻边缘像素复制填充（replicate），不出现色条颜色。
    """
    width, height = frame.size
    inside = position in _INSIDE_POSITIONS
    if inside:
        bar_height = min(bar_height, height)
    if bar_height <= 0:
        return frame

    # 先摆好图片，再把标题栏合成到上层：这样输入图片的透明度不会被标题栏改写。
    canvas = Image.new("RGBA", (width, height if inside else height + bar_height))
    frame_top, bar_top = _layout_offsets(position, height, bar_height)
    canvas.alpha_composite(frame, (0, frame_top))
    if not title:
        if not inside:
            edge_y = 0 if position is LNTitlePosition.OUTSIDE_TOP else height - 1
            edge_row = frame.crop((0, edge_y, width, edge_y + 1))
            canvas.paste(edge_row.resize((width, bar_height)), (0, bar_top))
        return canvas
    bar = _render_bar(
        width,
        bar_height,
        title,
        bar_color=bar_color,
        bar_opacity=bar_opacity,
        font_size=font_size,
        text_color=text_color,
        text_align=text_align,
        text_padding=text_padding,
    )
    canvas.alpha_composite(bar, (0, bar_top))
    return canvas


def _layout_offsets(
    position: LNTitlePosition,
    height: int,
    bar_height: int,
) -> tuple[int, int]:
    """返回（图片纵向偏移，标题栏纵向偏移）。"""
    if position is LNTitlePosition.INSIDE_TOP:
        return 0, 0
    if position is LNTitlePosition.MIDDLE:
        return 0, (height - bar_height) // 2
    if position is LNTitlePosition.INSIDE_BOTTOM:
        return 0, height - bar_height
    if position is LNTitlePosition.OUTSIDE_TOP:
        return bar_height, 0
    return 0, height


def _render_bar(
    width: int,
    height: int,
    title: str,
    *,
    bar_color: tuple[int, int, int],
    bar_opacity: int,
    font_size: int,
    text_color: tuple[int, int, int],
    text_align: LNTitleAlign,
    text_padding: int,
) -> Image.Image:
    """绘制一条带底色和文字的 RGBA 标题栏。"""
    bar = Image.new("RGBA", (width, height))
    draw = ImageDraw.Draw(bar)
    draw.rectangle((0, 0, width, height), fill=(*bar_color, min(max(bar_opacity, 0), 255)))
    _draw_bar(
        draw,
        title,
        font_size,
        canvas_width=width,
        bar_height=height,
        text_padding=text_padding,
        text_align=text_align,
        text_color=text_color,
    )
    return bar


def _normalize_position(value: LNTitlePosition | str) -> LNTitlePosition:
    if isinstance(value, LNTitlePosition):
        return value
    try:
        return LNTitlePosition(value)
    except ValueError as error:
        options = "、".join(item.value for item in LNTitlePosition)
        raise ValueError(f"标题位置必须是 {options} 之一，当前为 {value!r}") from error


def _normalize_align(value: LNTitleAlign | str) -> LNTitleAlign:
    if isinstance(value, LNTitleAlign):
        return value
    try:
        return LNTitleAlign(value)
    except ValueError as error:
        options = "、".join(item.value for item in LNTitleAlign)
        raise ValueError(f"标题对齐必须是 {options} 之一，当前为 {value!r}") from error


def _normalize_output_size(value: LNOutputSize | str) -> LNOutputSize:
    if isinstance(value, LNOutputSize):
        return value
    try:
        return LNOutputSize(value)
    except ValueError as error:
        options = "、".join(item.value for item in LNOutputSize)
        raise ValueError(f"图像尺寸必须是 {options} 之一，当前为 {value!r}") from error


def _validate_image(image: torch.Tensor) -> tuple[int, int, int, int]:
    if not isinstance(image, torch.Tensor):
        raise TypeError("图像必须是 ComfyUI IMAGE 张量")
    if image.ndim != 4:
        raise ValueError(f"图像必须是 [B,H,W,C]，当前维度为 {tuple(image.shape)}")

    batch, height, width, channels = image.shape
    if batch <= 0:
        raise ValueError("图像批次不能为空")
    if height <= 0 or width <= 0:
        raise ValueError(f"图像宽高必须大于 0，当前为 {width}x{height}")
    if channels not in (1, 3, 4):
        raise ValueError(f"图像通道数必须为 1、3 或 4，当前为 {channels}")
    if not image.is_floating_point():
        raise TypeError("图像张量必须使用浮点类型")
    return batch, height, width, channels


def _validate_percentage(value: int | str, label: str) -> int:
    if isinstance(value, str):
        value = value.strip().removesuffix("%")
    try:
        number = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label}必须是 0–100 的整数百分比，当前为 {value!r}") from error
    if not 0 <= number <= 100:
        raise ValueError(f"{label}必须在 0–100 之间，当前为 {number}")
    return number


def _titles_by_frame(titles: str, count: int) -> list[str]:
    labels = str(titles).splitlines()
    labels.extend([""] * (count - len(labels)))
    return labels[:count]


def _keep_alpha(image: torch.Tensor) -> bool:
    """输入带 alpha 通道时保留透明度，否则输出标准三通道 IMAGE。"""
    return image.shape[-1] == 4


def _composite_on_white(item: Image.Image) -> Image.Image:
    """把 RGBA 画布合成到白色背景后转 RGB。

    直接 convert("RGB") 会丢弃 Alpha，图外色条的透明度会失效；
    先合成到白色，半透明色条会呈现为与白色混合后的颜色。
    """
    background = Image.new("RGBA", item.size, (255, 255, 255, 255))
    background.alpha_composite(item)
    return background.convert("RGB")


def add_titles(
    image: torch.Tensor,
    *,
    titles: str,
    title_position: LNTitlePosition | str,
    title_bar_color: str,
    title_bar_opacity: int | str,
    title_bar_height: int | str,
    font_size: int,
    text_padding: int,
    text_color: str,
    text_align: LNTitleAlign | str,
    output_size: LNOutputSize | str = LNOutputSize.ORIGINAL,
) -> torch.Tensor:
    """为批次中的每张图片添加标题，返回同批次数量的 IMAGE 张量。"""
    _validate_image(image)
    position = _normalize_position(title_position)
    align = _normalize_align(text_align)
    size = _normalize_output_size(output_size)
    opacity = _validate_percentage(title_bar_opacity, "底色透明度")
    height_percent = _validate_percentage(title_bar_height, "标题色条高度")
    font_size = int(font_size)
    text_padding = int(text_padding)
    if font_size < 1:
        raise ValueError(f"标题字号必须大于 0，当前为 {font_size}")
    if text_padding < 0:
        raise ValueError(f"标题间距不能为负数，当前为 {text_padding}")
    bar_color = _resolve_color(title_bar_color, "标题底色")
    foreground = _resolve_color(text_color, "标题颜色")

    resized = _scale_long_edge(image, size)
    frames = _batch_to_rgba(resized)
    labels = _titles_by_frame(titles, len(frames))
    if not any(labels):
        return resized

    bar_opacity = round(255 * opacity / 100)
    results = [
        _add_title(
            frame,
            labels[index],
            position=position,
            bar_color=bar_color,
            bar_opacity=bar_opacity,
            bar_height=max(1, round(frame.height * height_percent / 100)),
            font_size=font_size,
            text_color=foreground,
            text_align=align,
            text_padding=text_padding,
        )
        for index, frame in enumerate(frames)
    ]
    arrays = [
        np.asarray(
            item if _keep_alpha(image) else _composite_on_white(item),
            dtype=np.float32,
        )
        / 255.0
        for item in results
    ]
    stacked = np.stack(arrays)
    return torch.from_numpy(stacked).to(device=image.device, dtype=image.dtype)


class LNImageTitle(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LNImageTitle",
            display_name="LN-图片标题",
            category="LN/文本",
            description=(
                "为图片顶部或底部添加外置标题栏，或把标题叠加在图片内部；"
                "批次图片可用逐行文本设置独立标题。"
                "下拉说明：标题位置「图外顶部/图外底部」在图片外扩展色条（输出变高）、「图内顶部/图内底部」把色条叠在图片内部、"
                "「居中」色条位于图片中央；标题对齐为文字在色条内的左/中/右对齐；图像尺寸在绘制前按最长边缩放："
                "「原始尺寸」不缩放、「1K/2K/4K」缩放到对应最长边。"
            ),
            search_aliases=[
                "图片标题",
                "图像标题",
                "标题栏",
                "加标题",
                "Image Title",
                "Title Bar",
            ],
            inputs=[
                io.Image.Input(
                    "image",
                    display_name="图片",
                    tooltip="需要添加标题的图片；输入批次时按行依次取用标题。",
                ),
                io.String.Input(
                    "titles",
                    display_name="独立标题（每行一个）",
                    default="image-01",
                    multiline=True,
                    tooltip="按行对应批次中的每张图片；行数不足时其余图片不加标题。",
                ),
                io.Combo.Input(
                    "title_position",
                    display_name="标题位置",
                    options=LNTitlePosition,
                    default=LNTitlePosition.INSIDE_BOTTOM,
                    tooltip="图外位置会增加输出高度，图内位置覆盖图片边缘且不改变尺寸。",
                ),
                io.Color.Input(
                    "title_bar_color",
                    display_name="标题底色",
                    default="#2563EB",
                    socketless=True,
                    tooltip="标题栏或图内标题带的底色。",
                ),
                io.Int.Input(
                    "title_bar_opacity",
                    display_name="底色透明度",
                    default=60,
                    min=0,
                    max=100,
                    step=1,
                    extra_dict={"suffix": "%"},
                    tooltip="标题底色的不透明度；0 表示完全透明。",
                ),
                io.Int.Input(
                    "title_bar_height",
                    display_name="标题色条高度",
                    default=10,
                    min=1,
                    max=100,
                    step=1,
                    extra_dict={"suffix": "%"},
                    tooltip="标题栏高度占图片高度的百分比。",
                ),
                io.Int.Input(
                    "font_size",
                    display_name="标题字号",
                    default=36,
                    min=1,
                    max=512,
                    step=1,
                    tooltip="标题文字的字号（像素）；放不进色条时会自动缩小，仍超宽则省略号截断。",
                ),
                io.Int.Input(
                    "text_padding",
                    display_name="标题间距",
                    default=4,
                    min=0,
                    max=1024,
                    step=1,
                    tooltip="标题文字与标题栏左右边缘的间距（像素）。",
                ),
                io.Color.Input(
                    "text_color",
                    display_name="标题颜色",
                    default="#FFFFFF",
                    socketless=True,
                    tooltip="标题文字的颜色。",
                ),
                io.Combo.Input(
                    "text_align",
                    display_name="标题对齐",
                    options=LNTitleAlign,
                    default=LNTitleAlign.CENTER,
                ),
                io.Combo.Input(
                    "output_size",
                    display_name="图像尺寸",
                    options=LNOutputSize,
                    default=LNOutputSize.ORIGINAL,
                    tooltip="绘制标题前按最长边缩放图片；原始尺寸表示不缩放。",
                ),
            ],
            outputs=[io.Image.Output("IMAGE", display_name="图片")],
        )

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        titles: str,
        title_position: LNTitlePosition,
        title_bar_color: str,
        title_bar_opacity: int,
        title_bar_height: int,
        font_size: int,
        text_padding: int,
        text_color: str,
        text_align: LNTitleAlign,
        output_size: LNOutputSize,
    ) -> io.NodeOutput:
        titled = add_titles(
            image,
            titles=titles,
            title_position=title_position,
            title_bar_color=title_bar_color,
            title_bar_opacity=title_bar_opacity,
            title_bar_height=title_bar_height,
            font_size=font_size,
            text_padding=text_padding,
            text_color=text_color,
            text_align=text_align,
            output_size=output_size,
        )
        return io.NodeOutput(titled)


__all__ = [
    "LNImageTitle",
    "LNOutputSize",
    "LNTitleAlign",
    "LNTitlePosition",
    "add_titles",
]
