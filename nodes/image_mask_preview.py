from __future__ import annotations

import torch
import torch.nn.functional as F
from comfy_api.latest import io


def parse_color(value: str) -> tuple[float, float, float, float]:
    """解析取色器颜色 #RRGGBB / #RRGGBBAA，返回 0-1 的 RGBA。"""
    text = str(value).strip().lstrip("#")
    if len(text) == 3:
        text = "".join(channel * 2 for channel in text)
    if len(text) == 6:
        text += "FF"
    if len(text) != 8:
        raise ValueError("遮罩颜色必须使用 #RRGGBB 或 #RRGGBBAA 格式")
    try:
        return tuple(int(text[index : index + 2], 16) / 255.0 for index in (0, 2, 4, 6))
    except ValueError as error:
        raise ValueError("遮罩颜色必须使用 #RRGGBB 或 #RRGGBBAA 格式") from error


def _check_image(image: torch.Tensor) -> torch.Tensor:
    if not isinstance(image, torch.Tensor) or image.ndim != 4:
        raise ValueError("图像输入必须是形状为 [B,H,W,C] 的 IMAGE 张量")
    if image.shape[-1] not in (1, 3, 4):
        raise ValueError(f"图像通道数必须为 1、3 或 4，当前为 {image.shape[-1]}")
    return image.detach().to(device="cpu", dtype=torch.float32)


def _check_mask(mask: torch.Tensor) -> torch.Tensor:
    if not isinstance(mask, torch.Tensor) or mask.ndim not in (2, 3):
        raise ValueError("遮罩输入必须是形状为 [B,H,W] 的 MASK 张量")
    result = mask.detach().to(device="cpu", dtype=torch.float32)
    if result.ndim == 2:
        result = result.unsqueeze(0)
    return result.clamp(0.0, 1.0)


def _broadcast_batch(image: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    image_count, mask_count = image.shape[0], mask.shape[0]
    if image_count == mask_count:
        return image, mask
    if image_count == 1:
        return image.expand(mask_count, -1, -1, -1), mask
    if mask_count == 1:
        return image, mask.expand(image_count, -1, -1)
    raise ValueError(
        f"图像批次 {image_count} 与遮罩批次 {mask_count} 不一致，"
        "请让两者数量相同，或其中一个只输入一张"
    )


def compose_image_mask(
    image: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    mask_opacity: float = 1.0,
    mask_color: str = "#ffffff",
) -> torch.Tensor:
    """把遮罩按颜色与不透明度叠到图像上，返回合并图。

    只有遮罩时返回遮罩灰度图；只有图像时原样返回图像；
    遮罩尺寸与图像不一致时先把遮罩双线性缩放到图像尺寸（KJ 原版会报错）。
    批次逐帧处理，单张的一方自动广播到对方批次。
    """
    if image is None and mask is None:
        raise ValueError("图像与遮罩至少需要连接一个输入")
    opacity = min(max(float(mask_opacity), 0.0), 1.0)

    if image is None:
        gray = _check_mask(mask)
        return gray.unsqueeze(-1).expand(-1, -1, -1, 3).contiguous()
    if mask is None:
        return _check_image(image).clamp(0.0, 1.0)

    base = _check_image(image)
    overlay = _check_mask(mask)
    base, overlay = _broadcast_batch(base, overlay)
    if overlay.shape[1:] != base.shape[1:3]:
        overlay = F.interpolate(
            overlay.unsqueeze(1),
            size=(base.shape[1], base.shape[2]),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)

    red, green, blue, alpha = parse_color(mask_color)
    weight = (overlay * opacity * alpha).unsqueeze(-1)
    color = torch.tensor([red, green, blue], dtype=torch.float32)
    if base.shape[-1] == 1:
        rgb = base.expand(-1, -1, -1, 3)
        merged = rgb * (1.0 - weight) + color * weight
        return merged.clamp(0.0, 1.0).contiguous()
    merged = base.clone()
    merged[..., :3] = base[..., :3] * (1.0 - weight) + color * weight
    return merged.clamp(0.0, 1.0).contiguous()


def _save_preview(image: torch.Tensor, cls) -> list[dict]:
    """把预览图保存到临时目录，返回前端 /view 可用的文件描述列表。

    io 模块没有 PreviewImage（在 ui 模块里）；优先 V3 ImageSaveHelper，
    旧版 ComfyUI 回退核心 PreviewImage 节点。
    """
    try:
        from comfy_api.latest import ui as comfy_ui

        results = comfy_ui.ImageSaveHelper.save_images(
            image,
            filename_prefix="LNImageMaskPreview",
            folder_type=io.FolderType.temp,
            cls=cls,
            compress_level=1,
        )
        return [dict(result) for result in results]
    except (ImportError, AttributeError):
        pass

    import nodes as comfy_nodes

    preview_node = comfy_nodes.PreviewImage()
    return preview_node.save_images(image, "LNImageMaskPreview")["ui"]["images"]


class LNImageMaskPreview(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LNImageMaskPreview",
            display_name="LN-图像与遮罩预览",
            category="LN/图像",
            description=(
                "预览图像与遮罩的合并效果，并始终输出合并图：图像和遮罩都连接时，"
                "按遮罩颜色与不透明度把遮罩叠到图像上；只连遮罩时预览遮罩灰度图；"
                "只连图像时预览图像。遮罩颜色用取色器点选。批次逐帧合并，"
                "遮罩尺寸与图像不一致时自动缩放遮罩适配。"
            ),
            search_aliases=["图像遮罩预览", "遮罩预览", "合并预览", "Image Mask Preview"],
            is_output_node=True,
            inputs=[
                io.Image.Input(
                    "image",
                    display_name="图像",
                    optional=True,
                    tooltip="底图。可不连接：只连遮罩时预览遮罩灰度图。",
                ),
                io.Mask.Input(
                    "mask",
                    display_name="遮罩",
                    optional=True,
                    tooltip="要叠到图像上的遮罩。可不连接：只连图像时预览图像。尺寸与图像不一致时自动缩放适配。",
                ),
                io.Float.Input(
                    "mask_opacity",
                    display_name="遮罩不透明度",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    display_mode=io.NumberDisplay.number,
                    tooltip="遮罩叠加的不透明度：1 为完全按遮罩颜色覆盖，0 为不显示遮罩。",
                ),
                io.Color.Input(
                    "mask_color",
                    display_name="遮罩颜色",
                    default="#ffffff",
                    tooltip="遮罩叠加时使用的颜色，点色块用取色器选择。",
                ),
            ],
            outputs=[
                io.Image.Output("composite", display_name="合并图"),
            ],
        )

    @classmethod
    def execute(
        cls,
        image: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        mask_opacity: float = 1.0,
        mask_color: str = "#ffffff",
    ) -> io.NodeOutput:
        composite = compose_image_mask(image, mask, mask_opacity, mask_color)
        return io.NodeOutput(composite, ui={"images": _save_preview(composite, cls)})
