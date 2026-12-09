from __future__ import annotations

import torch
import torch.nn.functional as F
from comfy_api.latest import io


MAX_COMPARE_EDGE = 2048
PAD_VALUE = 0.05
CHECKER_SIZE = 16


def _checkerboard(height: int, width: int) -> torch.Tensor:
    """生成透明合成用的棋盘格底色，形状 [1,H,W,1]。"""
    rows = torch.arange(height).view(-1, 1) // CHECKER_SIZE
    cols = torch.arange(width).view(1, -1) // CHECKER_SIZE
    pattern = ((rows + cols) % 2).to(torch.float32) * 0.25 + 0.375
    return pattern.view(1, height, width, 1)


def _first_rgb_image(image: torch.Tensor, display_name: str) -> torch.Tensor:
    """校验 IMAGE，并取批次第一张转换为 CPU RGB 图像。

    带 Alpha 的图像（RGBA / 灰度+Alpha）按棋盘格底色合成，
    避免透明区的原始 RGB（常为黑或脏色）直接显形。
    """
    if not isinstance(image, torch.Tensor):
        raise TypeError(f"{display_name}必须是 ComfyUI IMAGE 张量")
    if image.ndim != 4:
        raise ValueError(
            f"{display_name}必须是 [B,H,W,C]，当前维度为 {tuple(image.shape)}"
        )

    batch, height, width, channels = image.shape
    if batch <= 0:
        raise ValueError(f"{display_name}批次不能为空")
    if height <= 0 or width <= 0:
        raise ValueError(f"{display_name}宽高必须大于 0，当前为 {width}x{height}")
    if channels not in (1, 2, 3, 4):
        raise ValueError(f"{display_name}通道数必须为 1、2、3 或 4，当前为 {channels}")

    first = image[:1].detach().to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0)
    if channels == 1:
        return first.repeat(1, 1, 1, 3).contiguous()
    if channels == 3:
        return first.contiguous()

    if channels == 2:
        rgb = first[..., :1].repeat(1, 1, 1, 3)
        alpha = first[..., 1:2]
    else:
        rgb = first[..., :3]
        alpha = first[..., 3:4]
    background = _checkerboard(height, width)
    return (rgb * alpha + background * (1.0 - alpha)).contiguous()


def _comparison_dimensions(image: torch.Tensor) -> tuple[int, int]:
    height, width = image.shape[1:3]
    longest_edge = max(height, width)
    if longest_edge <= MAX_COMPARE_EDGE:
        return width, height

    scale = MAX_COMPARE_EDGE / longest_edge
    return max(1, round(width * scale)), max(1, round(height * scale))


def _resize_exact(image: torch.Tensor, width: int, height: int) -> torch.Tensor:
    if image.shape[1:3] == (height, width):
        return image
    samples = F.interpolate(
        image.movedim(-1, 1),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    return samples.movedim(1, -1).clamp(0.0, 1.0).contiguous()


def _fit_to_canvas(image: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """等比缩放后居中补边到画布尺寸，不裁剪任何画面内容。"""
    source_h, source_w = image.shape[1:3]
    if (source_w, source_h) == (width, height):
        return image
    scale = min(width / source_w, height / source_h)
    new_w = max(1, round(source_w * scale))
    new_h = max(1, round(source_h * scale))
    resized = _resize_exact(image, new_w, new_h)
    pad_left = (width - new_w) // 2
    pad_right = width - new_w - pad_left
    pad_top = (height - new_h) // 2
    pad_bottom = height - new_h - pad_top
    padded = F.pad(
        resized.movedim(-1, 1),
        (pad_left, pad_right, pad_top, pad_bottom),
        mode="constant",
        value=PAD_VALUE,
    )
    return padded.movedim(1, -1).contiguous()


def prepare_comparison_preview(
    image_a: torch.Tensor,
    image_b: torch.Tensor,
) -> torch.Tensor:
    """生成顺序固定为 A、B 的两张 RGB 预览图。

    画布尺寸以图像 A 为准（长边上限 MAX_COMPARE_EDGE）；
    图像 B 等比缩放后居中补边，保证两张图在相同位置可比且不裁剪内容。
    """
    first_a = _first_rgb_image(image_a, "图像 A")
    first_b = _first_rgb_image(image_b, "图像 B")
    width, height = _comparison_dimensions(first_a)
    preview_a = _resize_exact(first_a, width, height)
    preview_b = _fit_to_canvas(first_b, width, height)
    return torch.cat((preview_a, preview_b), dim=0)


def _save_preview(image: torch.Tensor, filename_prefix: str, cls) -> list[dict]:
    """把预览图保存到临时目录，返回前端 /view 可用的文件描述列表。

    优先使用 V3 的 ImageSaveHelper；旧版 ComfyUI 没有该接口时
    回退到核心 PreviewImage 节点的 save_images。
    """
    try:
        from comfy_api.latest import ui as comfy_ui

        results = comfy_ui.ImageSaveHelper.save_images(
            image,
            filename_prefix=filename_prefix,
            folder_type=io.FolderType.temp,
            cls=cls,
            compress_level=1,
        )
        return [dict(result) for result in results]
    except (ImportError, AttributeError):
        pass

    import nodes as comfy_nodes

    preview_node = comfy_nodes.PreviewImage()
    return preview_node.save_images(image, filename_prefix)["ui"]["images"]


class LNImageCompare(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LNImageCompare",
            display_name="LN-图像对比",
            category="LN/图像",
            description="在节点内拖动分割线，对比两张图像的相同位置。",
            search_aliases=["图像对比", "图片对比", "前后对比", "左右对比", "Image Compare"],
            is_output_node=True,
            inputs=[
                io.Image.Input(
                    "image_a",
                    display_name="图像 A",
                    tooltip="分割线左侧显示的图像；输入批次时只比较第一张。",
                ),
                io.Image.Input(
                    "image_b",
                    display_name="图像 B",
                    tooltip=(
                        "分割线右侧显示的图像；输入批次时只比较第一张。"
                        "尺寸不同时会等比缩放并居中补边到图像 A 的画布，不裁剪内容。"
                    ),
                ),
            ],
            outputs=[],
        )

    @classmethod
    def execute(
        cls,
        image_a: torch.Tensor,
        image_b: torch.Tensor,
    ) -> io.NodeOutput:
        preview = prepare_comparison_preview(image_a, image_b)
        result = {
            "a_images": _save_preview(preview[:1], "ln.compare.a", cls),
            "b_images": _save_preview(preview[1:2], "ln.compare.b", cls),
        }
        return io.NodeOutput(ui=result)
