"""LN-文字添加：在图像上渲染文字（字体 / 字号 / 字间距 / 坐标 / 最大宽度 / 对齐 / 描边）。

字体下拉框只扫描本节点包的 ``fonts/`` 目录：文件夹里有什么字体就列什么字体，
不读取系统字体。把字体文件放进 ``fonts/`` 后重启 ComfyUI 即可在下拉框中选择。
``fonts/`` 为空时，首次使用会自动下载默认中文字体（思源黑体-常规）到该目录。

实现要点：
  * 逐字绘制，因此“字间距”对中文 / 英文 / 标点一律生效
  * ``y`` 是“第一行字形的顶部”，行高 = 字形实际高度 + 上下间距
  * 对齐按整行占位宽度计算，同一段文字在各行之间保持一致
  * 描边采用圆盘膨胀，斜角不会缺口或外溢
"""

from __future__ import annotations

import hashlib
import os
import urllib.request

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from comfy_api.latest import io

try:                                   # 距离场描边需要 scipy；缺失时回退到形态学膨胀
    from scipy import ndimage as _ndimage
except Exception:                      # pragma: no cover
    _ndimage = None

# ============================================================
# 字体扫描（带缓存，按目录内容指纹失效）
# ============================================================
FONT_EXTS = (".ttf", ".ttc", ".otf", ".otc")
FONTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fonts")

_FONT_CACHE: dict = {"names": [], "index": {}, "signature": None}

DEFAULT_FONT_NAME = "思源黑体-常规.otf"
DEFAULT_FONT_URLS = (
    "https://cdn.jsdelivr.net/gh/notofonts/noto-cjk@main/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf",
    "https://raw.githubusercontent.com/notofonts/noto-cjk/main/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf",
)
DEFAULT_FONT_SHA256 = "2c76254f6fc379fddfce0a7e84fb5385bb135d3e399294f6eeb6680d0365b74b"
_font_download_tried = False


def _ensure_default_font() -> bool:
    """fonts/ 为空时首次使用自动下载默认字体；每个进程只尝试一次。"""
    global _font_download_tried
    if _font_download_tried:
        return False
    _font_download_tried = True
    destination = os.path.join(FONTS_DIR, DEFAULT_FONT_NAME)
    print("[ComfyUI-LN] fonts/ 为空，正在下载默认字体（思源黑体-常规，约 16MB）…", flush=True)
    for url in DEFAULT_FONT_URLS:
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "ComfyUI-LN"})
            with urllib.request.urlopen(request, timeout=180) as response:
                data = response.read()
            if len(data) <= 1_000_000:
                continue
            if hashlib.sha256(data).hexdigest() != DEFAULT_FONT_SHA256:
                continue
            os.makedirs(FONTS_DIR, exist_ok=True)
            tmp_path = destination + ".tmp"
            with open(tmp_path, "wb") as handle:
                handle.write(data)
            os.replace(tmp_path, destination)
            print("[ComfyUI-LN] 默认字体下载完成", flush=True)
            return True
        except Exception:
            continue
    print(
        "[ComfyUI-LN] 警告：默认字体下载失败，将使用 PIL 内置字体（中文可能显示为方框）；"
        "可手动把字体文件放入 ComfyUI-LN/fonts/ 后重启 ComfyUI",
        flush=True,
    )
    return False

# 单字宽度缓存：排版时调用次数很多，缓存后长文本渲染明显更快
_GLYPH_WIDTH_CACHE: dict = {}
_GLYPH_WIDTH_CACHE_MAX = 100000


def _font_dirs() -> list[tuple[str, str]]:
    """需要扫描的字体目录：只有本节点包的 ``fonts/`` 目录，不读取系统字体。

    显示名保留「(随包)」后缀，与旧工作流中已保存的字体选择保持兼容。
    """
    if os.path.isdir(FONTS_DIR):
        return [("随包", FONTS_DIR)]
    return []


def _folder_signature():
    """字体目录内容指纹，用于判断缓存是否过期"""
    signature = []
    for tag, folder in _font_dirs():
        try:
            files = sorted(
                name
                for name in os.listdir(folder)
                if name.lower().endswith(FONT_EXTS) and os.path.isfile(os.path.join(folder, name))
            )
        except OSError:
            continue
        signature.append((tag, folder, tuple(files)))
    return tuple(signature)


def _is_probably_cjk(path: str) -> bool:
    """粗判字体是否含中文，仅用于下拉框排序；判错不影响功能"""
    filename = os.path.basename(path).lower()
    stem = os.path.splitext(filename)[0]
    if any(
        keyword in filename
        for keyword in (
            "yahei", "msyh", "simhei", "simsun", "simkai", "simfang", "deng", "mingliu",
            "msjh", "noto", "sourcehan", "source han", "lxgw", "wenkai", "zcool", "mashan",
            "ma shan", "zhimang", "zhi mang", "longcang", "long cang", "liujian", "liu jian",
            "alibaba", "harmonyos", "fzhei", "fangsong", "kaiti", "songti", "heiti",
            "hans", "hant", "cjk", "gb2312", "gbk",
        )
    ):
        return True
    # 仅按整段后缀判断，避免 “Arial” 命中 “kr” 之类的误判
    for suffix in ("sc", "tc", "jp", "kr", "cn", "chs", "cht", "zh", "gb"):
        if len(stem) > len(suffix) and stem.endswith(("-" + suffix, "_" + suffix, " " + suffix, suffix)):
            return True
    try:
        font = ImageFont.truetype(path, 32)
        return font.getbbox("国")[2] > font.getbbox("A")[2] * 1.4
    except Exception:
        return False


def _font_index(refresh: bool = False) -> dict[str, str]:
    """扫描并缓存 {下拉框显示名: 字体绝对路径}"""
    signature = _folder_signature()
    if not refresh and _FONT_CACHE["signature"] == signature and _FONT_CACHE["names"]:
        return _FONT_CACHE["index"]

    index: dict[str, str] = {}
    seen: set[str] = set()

    for tag, folder in _font_dirs():
        try:
            files = sorted(
                name
                for name in os.listdir(folder)
                if name.lower().endswith(FONT_EXTS) and os.path.isfile(os.path.join(folder, name))
            )
        except OSError:
            continue

        rows = []
        for filename in files:
            stem = os.path.splitext(filename)[0]
            if stem.lower().endswith("extg"):          # 跳过罕用字扩展面，体积大且几乎用不到
                continue
            path = os.path.join(folder, filename)
            if os.path.normcase(path) in seen:
                continue
            rows.append((stem, path))

        rows.sort(key=lambda row: (not _is_probably_cjk(row[1]), row[0].lower()))

        for stem, path in rows:
            seen.add(os.path.normcase(path))
            display = f"{stem} ({tag})"
            suffix = 2
            while display in index:
                display = f"{stem} ({tag}-{suffix})"
                suffix += 1
            index[display] = path

    if not index:
        index = {"PIL 内置默认字体 (无)": ""}

    _FONT_CACHE.update({"names": list(index), "index": index, "signature": signature})
    return index


def _font_names() -> list[str]:
    return list(_font_index())


def _resolve_font_path(font) -> str:
    """把下拉框显示名 / 文件路径 / 文件名 解析成真实字体路径"""
    if font is None:
        return ""
    font = str(font).strip()
    if not font:
        return ""

    index = _font_index()
    if font in index:
        return index[font]
    if os.path.isfile(font):
        return font

    lowered = font.lower()
    for name, path in index.items():
        if lowered in name.lower() or lowered in os.path.basename(path).lower():
            return path

    if os.path.isdir(FONTS_DIR):
        for filename in sorted(os.listdir(FONTS_DIR)):
            if filename.lower().endswith(FONT_EXTS) and lowered in filename.lower():
                return os.path.join(FONTS_DIR, filename)
    return ""


def _load_font(font, size: int) -> ImageFont.FreeTypeFont:
    """加载字体；fonts/ 为空时先自动下载默认字体，任何失败都回退保证不报错。"""
    size = max(1, int(size))
    candidates: list[str] = []
    resolved = _resolve_font_path(font)
    if resolved:
        candidates.append(resolved)
    for path in _font_index().values():
        if path and path not in candidates:
            candidates.append(path)

    if not candidates and _ensure_default_font():
        for path in _font_index(refresh=True).values():
            if path and path not in candidates:
                candidates.append(path)

    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default(size=size)


# ============================================================
# 颜色解析（COLOR 控件给的是 "#rrggbb" 字符串）
# ============================================================
def _parse_rgba(color, default=(0, 0, 0, 255)) -> tuple[int, int, int, int]:
    if color is None:
        return default
    if isinstance(color, (tuple, list)):
        values = list(color) + [255] * (4 - len(color))
        return tuple(int(max(0, min(255, value))) for value in values[:4])

    text = str(color).strip()
    if not text:
        return default
    if text.startswith("#"):
        text = text[1:]
    if "%" in text:
        text = text.split("%", 1)[0]
    # 全部是十六进制字符才按色值解析，避免 "red" 被当成 #RGB
    if text and all(ch in "0123456789abcdefABCDEF" for ch in text):
        if len(text) == 3:
            return tuple(int(ch * 2, 16) for ch in text) + (255,)
        if len(text) == 4:  # CSS #RGBA：每位重复展开
            return tuple(int(ch * 2, 16) for ch in text)
        if len(text) in (6, 8):
            channels = [int(text[i:i + 2], 16) for i in range(0, len(text), 2)]
            while len(channels) < 4:
                channels.append(255)
            return tuple(channels)

    names = {
        "white": (255, 255, 255, 255), "black": (0, 0, 0, 255),
        "red": (255, 0, 0, 255), "green": (0, 128, 0, 255),
        "blue": (0, 0, 255, 255), "yellow": (255, 255, 0, 255),
        "gray": (128, 128, 128, 255), "grey": (128, 128, 128, 255),
        "transparent": (0, 0, 0, 0),
    }
    return names.get(text.lower(), default)


# ============================================================
# 排版：逐字换行 / 单字宽度 / 逐字绘制 / 描边偏移
# ============================================================
def _font_cache_key(font):
    """缓存键：按字体文件 + 字号，而不是 id(font)。

    不能用 id(font)：字体对象被回收后新对象可能复用同一地址，
    会读到上一个字号的宽度，导致排版随调用顺序漂移。
    """
    try:
        return (str(getattr(font, "path", "") or ""), int(getattr(font, "size", 0)))
    except Exception:
        return (str(type(font)), 0)


def _measure(font, char: str) -> float:
    """单字前进宽度（带缓存）"""
    key = (_font_cache_key(font), char)
    width = _GLYPH_WIDTH_CACHE.get(key)
    if width is None:
        try:
            width = float(font.getlength(char))
        except Exception:
            try:
                width = float(font.getbbox(char)[2])
            except Exception:
                width = 1.0
        if len(_GLYPH_WIDTH_CACHE) < _GLYPH_WIDTH_CACHE_MAX:
            _GLYPH_WIDTH_CACHE[key] = width
    return width


def _effective_max_width(max_width: int, font) -> int:
    """max_width 明显小于字号时按“每行字数”理解，换算成像素宽度。

    折行与对齐必须用同一个换算结果，否则居中/右对齐会按原始小数值
    计算区域宽度，文字整块飞出画面。
    """
    if 0 < max_width < font.size * 1.2:
        return int(max_width * font.size)
    return int(max_width)


def _wrap_lines(text: str, font, max_width: int, letter_spacing: int) -> list[str]:
    """按最大宽度逐字换行；max_width <= 0 表示不限制。
    若 max_width 明显小于字号，则按“每行字数”理解（兼容按字符数折行的习惯）。"""
    max_width = _effective_max_width(max_width, font)
    limit = float(max_width) if max_width > 0 else 0.0

    lines: list[str] = []
    for paragraph in str(text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if paragraph == "":
            lines.append("")
            continue
        if limit <= 0:
            lines.append(paragraph)
            continue
        current, current_width = "", 0.0
        for char in paragraph:
            width = _measure(font, char)
            step = width + letter_spacing
            if current and current_width + step > limit:
                lines.append(current)
                current, current_width = char, width
            else:
                current += char
                current_width += step
        if current:
            lines.append(current)
    return lines or [""]


def _line_metrics(draw: ImageDraw.ImageDraw, font, line: str, letter_spacing: int):
    """返回 (墨迹左偏移, 整行占位宽度, 字形上沿, 字形下沿)"""
    try:
        left, top, right, bottom = draw.textbbox((0, 0), line or " ", font=font)
    except Exception:
        left, top, right, bottom = 0, 0, 0, 0
    advance = sum(_measure(font, char) for char in line) + letter_spacing * max(0, len(line) - 1)
    return float(left), max(float(right - left), advance, 1.0), float(top), float(bottom)


def _draw_line(draw: ImageDraw.ImageDraw, font, line: str, x: float, y: float,
               letter_spacing: int, fill) -> None:
    """逐字绘制一行。
    PIL 的 draw.text(spacing=...) 只作用于 \\n 多行，不会加字距，
    因此这里自己累计每个字的前进位置，字间距才能真正生效。"""
    pen = float(x)
    for char in line:
        draw.text((pen, y), char, font=font, fill=fill)
        pen += _measure(font, char) + letter_spacing


# 超采样倍率：文字与描边先在 N 倍分辨率下光栅化，再缩回原尺寸。
# 这样描边边缘（尤其粗描边和斜角）才是平滑的抗锯齿曲线，而不是像素台阶。
SUPERSAMPLE = 4
# 单行贴图面积上限（像素）。字号/描边特别大时自动降倍率，避免内存爆掉。
TILE_AREA_LIMIT = 24_000_000
# 单行贴图硬上限（像素）：超过直接报错，避免长文本 + 大字号把内存吃光。
TILE_HARD_LIMIT = 64_000_000
# 圆盘多边形逼近的边数上限（边数越多越接近正圆）
DISK_SEGMENTS = 24


def _supersample_factor(font_size: int, stroke_width: int, line_width: float = 0.0) -> int:
    """按字号、描边宽度与实际行宽挑一个安全的超采样倍率。

    只按字号估算会在长文本时低估贴图面积（行宽可达几十万像素），
    因此把实测行宽也纳入面积估算。
    """
    line_extent = float(font_size) * 1.6 + stroke_width * 2.0 + 8.0
    width_extent = max(line_extent, float(line_width) + stroke_width * 2.0 + 8.0)
    factor = SUPERSAMPLE
    while factor > 1 and width_extent * factor * line_extent * factor > TILE_AREA_LIMIT:
        factor -= 1
    return factor


def _load_font_scaled(font, size: int):
    """按倍率加载字体：光栅化的坐标被放大了，字体本身也必须同比放大。

    font 是已加载的字体对象；回退字体（load_default）的 path 是内存流，
    无法按路径重开，此时直接按目标字号取回退字体，保证字号生效。
    """
    size = max(1, int(round(size)))
    path = getattr(font, "path", None)
    if isinstance(path, (str, os.PathLike)) and os.path.isfile(path):
        return _load_font(path, size)
    return ImageFont.load_default(size=size)


def _shifted(array: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """平移数组，空出来的部分补 0（不做环绕）"""
    result = array
    if dy:
        result = np.roll(result, dy, axis=0)
        if dy > 0:
            result[:dy, :] = 0
        else:
            result[dy:, :] = 0
    if dx:
        result = np.roll(result, dx, axis=1)
        if dx > 0:
            result[:, :dx] = 0
        else:
            result[:, dx:] = 0
    return result


def _axis_cumulative_max(mask: np.ndarray, axis: int, limit: int) -> tuple[np.ndarray, np.ndarray]:
    """沿 axis 做「长度 limit 的线段」膨胀，同时返回负向与正向两张累积表。

    返回 ``(neg, pos)``：``neg[k]`` 是平移 -1..-k 的并集，``pos[k]`` 是平移 +1..+k 的并集，
    两者第 0 层都是原掩码。这样任意方向的线段都能用两次切片 + 一次 maximum 拼出来。
    """
    height, width = mask.shape
    neg = np.zeros((limit + 1, height, width), dtype=mask.dtype)
    pos = np.zeros((limit + 1, height, width), dtype=mask.dtype)
    neg[0] = mask
    pos[0] = mask
    step_x = 1 if axis == 1 else 0
    step_y = 1 if axis == 0 else 0
    current_neg = mask
    current_pos = mask
    for step in range(1, limit + 1):
        current_neg = np.maximum(current_neg, _shifted(mask, -step * step_x, -step * step_y))
        current_pos = np.maximum(current_pos, _shifted(mask, step * step_x, step * step_y))
        neg[step] = current_neg
        pos[step] = current_pos
    return neg, pos


def _dilate_segment(cum_x, cum_y, vector: tuple[int, int]) -> np.ndarray:
    """用「从原点指向 vector 的线段」膨胀。

    线段是水平分量与垂直分量的 Minkowski 和，因此结果 = 两个轴向平移并集的逐点最大值，
    按分量的正负从对应的累积表里取切片即可，无需逐格平移。
    """
    vector_x, vector_y = int(vector[0]), int(vector[1])
    x_part = cum_x[1][abs(vector_x)] if vector_x >= 0 else cum_x[0][abs(vector_x)]
    y_part = cum_y[1][abs(vector_y)] if vector_y >= 0 else cum_y[0][abs(vector_y)]
    return np.maximum(x_part, y_part)


def _dilate_disk(mask: np.ndarray, radius: float) -> np.ndarray:
    """用半径 radius 的圆盘做数学形态学膨胀（向量化）。

    圆盘近似成 ``DISK_SEGMENTS`` 条从圆心指向多边形顶点的线段，每条线段由
    水平/垂直两个轴向平移的并集组成，所以只需预算两张轴向累积表
    （各 O(半径) 次向量化操作），之后每个方向都是两次切片 + 一次 maximum。
    整体复杂度从 O(半径²) 降到 O(半径 + 方向数)，边缘光滑且没有方向性台阶。

    多边形半径按 1/cos(π/n) 放大，使内切半径正好等于 radius。
    """
    if radius <= 0:
        return mask
    segments = max(8, min(DISK_SEGMENTS, int(np.ceil(np.pi * radius / 2.0)) * 2))
    scale_radius = radius / np.cos(np.pi / segments)
    limit = int(np.ceil(scale_radius))

    cum_x = _axis_cumulative_max(mask, 1, limit)      # (neg, pos)
    cum_y = _axis_cumulative_max(mask, 0, limit)

    result = mask
    two_pi = 2.0 * np.pi
    for index in range(segments):
        angle = two_pi * index / segments
        vector = (int(round(scale_radius * np.cos(angle))),
                  int(round(scale_radius * np.sin(angle))))
        result = np.maximum(result, _dilate_segment(cum_x, cum_y, vector))
    return result


def _line_bounds(font, line: str, letter_spacing: int, aspect: float,
                 pen_x: float, ascender_y: float, padding: float):
    """整行（含描边留白）的整数包围盒 (x0, y0, x1, y1)。

    所有入参都必须是同一个坐标系下的值（超采样时字体也已同比放大）。
    按“每个字形自己的墨迹框”取并集，负字间距导致字形重叠时也不会被裁掉。
    """
    left = float(pen_x)
    top = float(ascender_y)
    right = left
    bottom = top + _measure(font, "国")
    pen = float(pen_x)
    for char in line:
        try:
            l, t, r, b = font.getbbox(char)
        except Exception:
            l, t, r, b = 0, 0, _measure(font, char), font.size
        if r > l or b > t:
            left = min(left, pen + l)
            top = min(top, float(ascender_y) + t)
            right = max(right, pen + r)
            bottom = max(bottom, float(ascender_y) + b)
        pen += _measure(font, char) + letter_spacing

    # padding 以 1x 为单位传入，这里换算到当前坐标系
    pad = float(padding) * aspect
    return (int(left - pad), int(top - pad),
            int(right + pad + 1.0), int(bottom + pad + 1.0))


# 距离场描边的过渡带宽度（单位：超采样像素）。越大描边边缘越柔和平滑，
# 4 超采样像素 ≈ 输出 1 像素的渐隐，是"平滑但不发虚"的平衡点。
STROKE_SOFTNESS = 4.0


def _stroke_from_distance(glyph_array: np.ndarray,
                          radius: float,
                          softness: float = STROKE_SOFTNESS) -> np.ndarray:
    """用距离场生成描边覆盖度：几何上是精确圆盘，边缘是平滑过渡（抗锯齿）。

    - 到字芯的距离 <= radius 的区域被完全覆盖，向外在 ``softness`` 像素内平滑衰减；
    - 只对「字芯外扩一个半径」的一圈做距离变换，不碰整张贴图，开销很小；
    - 结果最后与字芯取最大值，保证描边一定包住字芯。

    相比「按整数偏移逐次盖章」，这种做法没有方向性台阶，描边厚度也精确等于设定值。
    """
    glyph = Image.fromarray(glyph_array, mode="L")
    bbox = glyph.getbbox()
    if bbox is None or radius <= 0:
        return glyph_array

    pad = int(np.ceil(radius)) + 2
    x0 = max(0, bbox[0] - pad)
    y0 = max(0, bbox[1] - pad)
    x1 = min(glyph_array.shape[1], bbox[2] + pad)
    y1 = min(glyph_array.shape[0], bbox[3] + pad)

    band = glyph_array[y0:y1, x0:x1] >= 128
    distance = _ndimage.distance_transform_edt(~band).astype(np.float32)
    coverage = np.clip((radius - distance) / max(0.05, softness) + 0.5, 0.0, 1.0)

    result = glyph_array.astype(np.float32) / 255.0
    np.maximum(result[y0:y1, x0:x1], coverage, out=result[y0:y1, x0:x1])
    return (np.clip(result, 0.0, 1.0) * 255.0).astype(np.uint8)


def _stroke_from_dilation(glyph_array: np.ndarray, radius: float) -> np.ndarray:
    """无 scipy 时的回退方案：形态学圆盘膨胀（只膨胀字芯外一圈）"""
    glyph = Image.fromarray(glyph_array, mode="L")
    bbox = glyph.getbbox()
    if bbox is None or radius <= 0:
        return glyph_array

    pad = int(np.ceil(radius)) + 2
    x0 = max(0, bbox[0] - pad)
    y0 = max(0, bbox[1] - pad)
    x1 = min(glyph_array.shape[1], bbox[2] + pad)
    y1 = min(glyph_array.shape[0], bbox[3] + pad)

    dilated = _dilate_disk(glyph_array[y0:y1, x0:x1], radius)
    result = glyph_array.copy()
    np.maximum(result[y0:y1, x0:x1], dilated, out=result[y0:y1, x0:x1])
    return result


def _build_stroke_layer(glyph_array: np.ndarray, radius: float) -> np.ndarray:
    """生成描边层掩码；优先用距离场，scipy 不可用时退回形态学膨胀"""
    if radius <= 0:
        return glyph_array
    if _ndimage is not None:
        return _stroke_from_distance(glyph_array, radius)
    return _stroke_from_dilation(glyph_array, radius)


def _render_line_tile(font, line: str, letter_spacing: int, pen_x: float, ascender_y: float,
                      stroke_width: int, fill_color, stroke_color, padding: float):
    """光栅化一行文字，返回 (贴图, 1x 下的目标左上角坐标 x, y)。

    在 ``SUPERSAMPLE`` 倍分辨率下绘制文字与描边（字体同比放大），
    再按 BOX 滤波缩回 1x，得到平滑的抗锯齿边缘。
    """
    line_width = sum(_measure(font, char) for char in line) + letter_spacing * max(0, len(line) - 1)
    scale = _supersample_factor(font.size, stroke_width, line_width)
    hi_font = _load_font_scaled(font, font.size * scale)
    aspect = hi_font.size / float(font.size)          # 实际生效的倍率（取整后可能略有偏差）
    stroke_radius = stroke_width * aspect

    # 有描边时，留白要够圆盘膨胀伸展（否则描边会被贴图边缘裁掉）
    box = _line_bounds(hi_font, line, letter_spacing * scale, aspect,
                       pen_x * scale, ascender_y * scale, padding + stroke_radius / aspect)
    tile_w = max(1, box[2] - box[0])
    tile_h = max(1, box[3] - box[1])
    if tile_w * tile_h > TILE_HARD_LIMIT:
        raise ValueError(
            f"单行文字贴图过大（{tile_w}×{tile_h}）：请减小字号，"
            "或设置最大宽度让长文本自动换行"
        )

    # 字芯层：在超采样分辨率下光栅化一次
    glyph_layer = Image.new("L", (tile_w, tile_h), 0)
    _draw_line(ImageDraw.Draw(glyph_layer), hi_font, line, pen_x * scale - box[0],
               ascender_y * scale - box[1], letter_spacing * scale, 255)

    # 贴图 RGB 保持纯色、alpha 通道承载遮罩×颜色 alpha，再 alpha_composite 合成；
    # 若用 paste(color, mask) 会把 RGB 先按遮罩压暗、合成时再乘一次 alpha，边缘和
    # 半透明颜色都会被重复压暗。
    def _color_layer(color, mask_layer):
        layer = Image.new("RGBA", (tile_w, tile_h), color[:3] + (255,))
        if color[3] < 255:
            mask_layer = Image.fromarray(
                (np.asarray(mask_layer, dtype=np.uint16) * color[3] // 255).astype(np.uint8),
                mode="L",
            )
        layer.putalpha(mask_layer)
        return layer

    tile = Image.new("RGBA", (tile_w, tile_h), (0, 0, 0, 0))
    if stroke_width > 0:
        # 描边层：对字芯掩码做一次距离场外扩（几何精确 + 平滑过渡），
        # 只处理「字芯外扩一个半径」的范围，避免整张贴图的开销。
        glyph_array = np.asarray(glyph_layer, dtype=np.uint8)
        stroke_layer = Image.fromarray(
            _build_stroke_layer(glyph_array, stroke_radius), mode="L")
        tile.alpha_composite(_color_layer(stroke_color, stroke_layer))
    tile.alpha_composite(_color_layer(fill_color, glyph_layer))

    # 缩回 1x。用 BOX（区域平均）而不是 LANCZOS：整数倍降采样时它就是精确的盒式滤波，
    # 不会像 LANCZOS 那样在笔画边缘产生振铃/过冲。
    output_w = max(1, round(tile_w / aspect))
    output_h = max(1, round(tile_h / aspect))
    return (tile.resize((output_w, output_h), Image.Resampling.BOX),
            int(box[0] / aspect), int(box[1] / aspect))


# ============================================================
# 渲染主流程
# ============================================================
def render_text(
    image: torch.Tensor,
    text: str,
    font: str,
    font_size: int,
    letter_spacing: int,
    line_spacing: int,
    x: int,
    y: int,
    max_width: int,
    align: str,
    color: str,
    outline_color: str,
    outline_width: int,
) -> torch.Tensor:
    if not isinstance(image, torch.Tensor):
        raise TypeError("图像必须是 ComfyUI IMAGE 张量")
    if image.ndim != 4:
        raise ValueError(f"图像必须是 [B,H,W,C]，当前维度为 {tuple(image.shape)}")

    if not text:
        return image

    batch, height, width, channels = image.shape
    if height <= 0 or width <= 0:
        raise ValueError(f"图像宽高必须大于 0，当前为 {width}x{height}")
    if channels not in (1, 3, 4):
        raise ValueError(f"图像通道数必须为 1、3 或 4，当前为 {channels}")

    pil_font = _load_font(font, font_size)
    fill_color = _parse_rgba(color, (255, 255, 255, 255))
    stroke_color = _parse_rgba(outline_color, (0, 0, 0, 255))
    stroke_width = max(0, int(outline_width))
    letter_gap = int(letter_spacing)
    line_gap = int(line_spacing)
    alignment = str(align).strip().lower()
    limit = _effective_max_width(int(max_width), pil_font)

    # 排版只算一次：与图像尺寸无关，保证整批结果一致
    probe = ImageDraw.Draw(Image.new("L", (8, 8), 0))
    lines = _wrap_lines(text, pil_font, limit, letter_gap)
    _, _, reference_top, reference_bottom = _line_metrics(probe, pil_font, "国AgЙ", 0)
    glyph_height = float(reference_bottom - reference_top) or float(font_size)
    line_height = glyph_height + line_gap

    # 每行的绘制位置与超采样贴图都只算一次，整批共用
    placements = []
    for line_index, line in enumerate(lines):
        if not line.strip():
            continue
        ink_left, ink_width, glyph_top, _ = _line_metrics(probe, pil_font, line, letter_gap)

        region_width = float(limit) if limit > 0 else ink_width
        if alignment == "center":
            left = x + (region_width - ink_width) / 2.0
        elif alignment == "right":
            left = x + region_width - ink_width
        else:
            left = float(x)

        draw_x = left - ink_left                          # 按墨迹左沿对齐，视觉才准
        draw_y = y + line_index * line_height - glyph_top
        # 对齐到整数像素：位图字体的字形位置必须落在像素栅格上才不会发虚
        tile, paste_x, paste_y = _render_line_tile(
            pil_font, line, letter_gap, round(draw_x), round(draw_y),
            stroke_width, fill_color, stroke_color, padding=2.0,
        )
        placements.append((tile, paste_x, paste_y))

    outputs = []
    for index in range(batch):
        array = (
            image[index].detach().to(device="cpu", dtype=torch.float32).numpy() * 255.0
        ).round().clip(0, 255).astype(np.uint8)

        if channels == 1:
            canvas = Image.fromarray(array[..., 0], mode="L").convert("RGBA")
        else:
            canvas = Image.fromarray(array, mode="RGBA" if channels == 4 else "RGB").convert("RGBA")

        for tile, paste_x, paste_y in placements:
            canvas.alpha_composite(tile, (paste_x, paste_y))

        if channels == 4:
            rendered = canvas.convert("RGBA")
        elif channels == 1:
            # 原来的亮度 + 新画上的文字（canvas 转灰度即得），保持单通道
            rendered = Image.fromarray(
                np.maximum(array[..., 0], np.asarray(canvas.convert("L"), dtype=np.uint8)),
                mode="L",
            )
        else:
            rendered = canvas.convert("RGB")

        result = np.asarray(rendered, dtype=np.float32) / 255.0
        if result.ndim == 2:                     # 灰度输出补回通道维
            result = result[..., None]
        outputs.append(torch.from_numpy(result.copy()))

    return torch.stack(outputs, dim=0).to(dtype=image.dtype)


class LNTextAdder(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        fonts = _font_names()
        return io.Schema(
            node_id="LNTextAdder",
            display_name="LN-文字添加",
            category="LN/文本",
            description=(
                "把文字渲染到图像上，可调字体、字号、字间距、坐标、最大宽度、对齐方式与描边。\n"
                "字体下拉只列出插件 fonts/ 文件夹中的字体文件，把字体放进该文件夹后重启 ComfyUI 即可选择，不读取系统字体；fonts/ 为空时首次使用会自动下载默认字体（思源黑体-常规）。"
            ),
            search_aliases=["TextAdder", "文字添加", "文字渲染", "Text Render", "字幕", "水印"],
            inputs=[
                io.Image.Input(
                    "image",
                    display_name="图像",
                    tooltip="底图；支持 RGB、RGBA、灰度与图片批次，输出与输入同尺寸。",
                ),
                io.String.Input(
                    "text",
                    display_name="文字",
                    multiline=True,
                    default="",
                    tooltip="要渲染的文字。回车即换行；过长的行会按“最大宽度”自动折行。",
                ),
                io.Combo.Input(
                    "font",
                    display_name="字体",
                    options=fonts,
                    default=fonts[0],
                    tooltip="字体下拉选择，只列出插件 fonts/ 文件夹中的字体；新增字体后重启 ComfyUI 生效。fonts/ 为空时首次使用自动下载默认字体（思源黑体-常规，约 16MB）。",
                ),
                io.Int.Input(
                    "font_size",
                    display_name="字号",
                    default=48,
                    min=1,
                    max=1024,
                    step=1,
                    display_mode=io.NumberDisplay.number,
                    tooltip="字号（像素）。",
                ),
                io.Int.Input(
                    "letter_spacing",
                    display_name="左右间距",
                    default=0,
                    min=-100,
                    max=500,
                    step=1,
                    display_mode=io.NumberDisplay.number,
                    tooltip="相邻两个字之间的额外水平间隙，可为负（挤紧）。",
                ),
                io.Int.Input(
                    "line_spacing",
                    display_name="上下间距",
                    default=0,
                    min=-200,
                    max=1000,
                    step=1,
                    display_mode=io.NumberDisplay.number,
                    tooltip="行高 = 字形实际高度 + 此值；正值拉开行距，负值压紧。",
                ),
                io.Int.Input(
                    "x",
                    display_name="X 坐标",
                    default=50,
                    min=-16384,
                    max=16384,
                    step=1,
                    display_mode=io.NumberDisplay.number,
                    tooltip="文字块左上角 X 坐标；允许负值，便于出血排版。",
                ),
                io.Int.Input(
                    "y",
                    display_name="Y 坐标",
                    default=50,
                    min=-16384,
                    max=16384,
                    step=1,
                    display_mode=io.NumberDisplay.number,
                    tooltip="第一行字形的顶部 Y 坐标；允许负值。",
                ),
                io.Int.Input(
                    "max_width",
                    display_name="最大宽度",
                    default=0,
                    min=0,
                    max=16384,
                    step=1,
                    display_mode=io.NumberDisplay.number,
                    tooltip="超过该宽度自动折行；0 表示不限制。填较小的数（如 12）则按“每行字数”折行。",
                ),
                io.Combo.Input(
                    "align",
                    display_name="对齐方式",
                    options=["left", "center", "right"],
                    default="left",
                    tooltip="文字在最大宽度区域内的对齐：left 靠左、center 居中、right 靠右；最大宽度为 0 时按文字块自身宽度对齐。",
                ),
                io.Color.Input(
                    "color",
                    display_name="文字颜色",
                    default="#ffffff",
                    tooltip="文字填充颜色（取色器）。",
                ),
                io.Color.Input(
                    "outline_color",
                    display_name="描边颜色",
                    default="#000000",
                    tooltip="描边颜色（取色器）；描边宽度为 0 时不生效。",
                ),
                io.Int.Input(
                    "outline_width",
                    display_name="描边宽度",
                    default=0,
                    min=0,
                    max=64,
                    step=1,
                    display_mode=io.NumberDisplay.number,
                    tooltip="描边像素宽度；0 表示不描边。",
                ),
            ],
            outputs=[
                io.Image.Output("IMAGE", display_name="图像"),
            ],
        )

    @classmethod
    def execute(cls, image, text, font, font_size, letter_spacing, line_spacing,
                x, y, max_width, align, color, outline_color, outline_width) -> io.NodeOutput:
        return io.NodeOutput(
            render_text(
                image=image,
                text=text,
                font=font,
                font_size=font_size,
                letter_spacing=letter_spacing,
                line_spacing=line_spacing,
                x=x,
                y=y,
                max_width=max_width,
                align=align,
                color=color,
                outline_color=outline_color,
                outline_width=outline_width,
            )
        )
