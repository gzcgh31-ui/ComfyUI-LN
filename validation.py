from __future__ import annotations


SUPPORTED_MODELS = ("gpt-image-2", "gpt-image-2.5-flare", "gpt-image-2.5-sunburst")
GPT_IMAGE_2_SIZES = (
    "auto",
    "1024x1024",
    "1024x1536",
    "1536x1024",
    "2048x2048",
    "2048x1152",
    "1152x2048",
    "3840x2160",
    "2160x3840",
    "Custom",
)


def _coerce_dimension(value: object, label: str) -> int:
    """把自定义宽高规范化为整数；非整数浮点直接报错，避免误导后续校验。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"自定义{label}必须是整数，当前为 {value}")
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError(f"自定义{label}必须是整数，当前为 {value}")
        return int(value)
    return value


def resolve_size(model: str, size: str, custom_width: int, custom_height: int) -> str:
    if model not in SUPPORTED_MODELS:
        raise ValueError(f"不支持的模型：{model}")

    if size not in GPT_IMAGE_2_SIZES:
        raise ValueError(f"GPT Image 2 不支持尺寸 {size}")
    if size != "Custom":
        return size

    custom_width = _coerce_dimension(custom_width, "宽度")
    custom_height = _coerce_dimension(custom_height, "高度")
    if min(custom_width, custom_height) <= 0:
        raise ValueError(
            f"自定义宽高必须大于 0，当前为 {custom_width}x{custom_height}"
        )
    if custom_width % 16 != 0 or custom_height % 16 != 0:
        raise ValueError(
            f"自定义宽高必须是 16 的倍数，当前为 {custom_width}x{custom_height}"
        )
    if max(custom_width, custom_height) > 3840:
        raise ValueError(
            f"自定义尺寸的最长边不能超过 3840，当前为 {custom_width}x{custom_height}"
        )
    ratio = max(custom_width, custom_height) / min(custom_width, custom_height)
    if ratio > 3:
        raise ValueError(
            f"自定义尺寸的宽高比不能超过 3:1，当前为 {custom_width}x{custom_height}"
        )
    total_pixels = custom_width * custom_height
    if not 655_360 <= total_pixels <= 8_294_400:
        raise ValueError(
            "自定义尺寸总像素必须在 655,360 到 8,294,400 之间，"
            f"当前为 {total_pixels}"
        )
    return f"{custom_width}x{custom_height}"


def output_dimensions(size: str) -> tuple[int, int] | None:
    """Return an exact output size, or None when the upstream chooses it."""
    if size == "auto":
        return None
    try:
        width_text, height_text = size.lower().split("x", 1)
        width, height = int(width_text), int(height_text)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"无法解析输出尺寸：{size}") from exc
    if width <= 0 or height <= 0:
        raise ValueError(f"输出尺寸必须大于 0：{size}")
    return width, height


def validate_background(model: str, background: str) -> None:
    if model not in SUPPORTED_MODELS:
        raise ValueError(f"不支持的模型：{model}")
    allowed = {"auto", "opaque"} if model == "gpt-image-2" else {"auto", "opaque", "transparent"}
    if background not in allowed:
        raise ValueError(f"模型 {model} 不支持背景选项 {background}")


def validate_quality(model: str, quality: str) -> None:
    if model not in SUPPORTED_MODELS:
        raise ValueError(f"不支持的模型：{model}")
    allowed = {"low", "medium", "high"}
    if model != "gpt-image-2":
        allowed.update(("xhigh", "max"))
    if quality not in allowed:
        raise ValueError(f"模型 {model} 不支持质量选项 {quality}")


def validate_prompt(prompt: str) -> None:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("提示词不能为空")
