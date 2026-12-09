from __future__ import annotations

import torch
from comfy.utils import common_upscale
from comfy_api.latest import io


MAX_PADDING = 4096
MAX_BLUR = 256


def _normalize_masks(mask: torch.Tensor) -> torch.Tensor:
    """将 MASK 规范化为 [B,H,W] 浮点张量。"""
    if not isinstance(mask, torch.Tensor):
        raise TypeError("遮罩必须是 ComfyUI MASK 张量")
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    if mask.ndim != 3:
        raise ValueError(f"遮罩必须是 [H,W] 或 [B,H,W]，当前维度为 {tuple(mask.shape)}")
    if mask.shape[0] <= 0:
        raise ValueError("遮罩批次不能为空")
    if mask.shape[1] <= 0 or mask.shape[2] <= 0:
        raise ValueError(f"遮罩宽高必须大于 0，当前为 {mask.shape[2]}x{mask.shape[1]}")
    return mask.detach().to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0)


def _normalize_image(image: torch.Tensor) -> torch.Tensor:
    """将 IMAGE 规范化为 [B,H,W,C] 浮点张量。"""
    if not isinstance(image, torch.Tensor):
        raise TypeError("图像必须是 ComfyUI IMAGE 张量")
    if image.ndim != 4:
        raise ValueError(f"图像必须是 [B,H,W,C]，当前维度为 {tuple(image.shape)}")
    if image.shape[0] <= 0:
        raise ValueError("图像批次不能为空")
    if image.shape[1] <= 0 or image.shape[2] <= 0:
        raise ValueError(f"图像宽高必须大于 0，当前为 {image.shape[2]}x{image.shape[1]}")
    return image.detach().to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0)


def _match_batch(image: torch.Tensor, batch: int) -> torch.Tensor:
    """按原节点语义把图像批次对齐到遮罩批次数量。"""
    if image.shape[0] < batch:
        padding = image[-1:].repeat(batch - image.shape[0], 1, 1, 1)
        image = torch.cat((image, padding), dim=0)
    elif image.shape[0] > batch:
        image = image[:batch]
    return image


def _gaussian_blur(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """对 [B,H,W] 遮罩做高斯模糊：kernel = radius（偶数补成奇数），sigma 用 torchvision v2 默认值。

    sigma = kernel * 0.15 + 0.35，所以 radius=1 是 1x1 核（画面不变），
    radius=2 是 3x3 核，模糊只会让非零区域向外扩散几个像素。
    """
    import torchvision.transforms.v2.functional as tv_functional

    amount = radius + 1 if radius % 2 == 0 else radius
    if amount <= 0:
        return mask
    # torchvision 用反射填充，填充量必须小于对应维度：核钳制到不超过
    # min(H,W) 的最大奇数，避免小图 + 大 blur 时抛 RuntimeError。
    smallest = min(int(mask.shape[1]), int(mask.shape[2]))
    if smallest <= 1:
        return mask
    if amount > smallest:
        amount = smallest if smallest % 2 == 1 else smallest - 1
    if amount <= 1:
        return mask
    return tv_functional.gaussian_blur(mask.unsqueeze(1), amount).squeeze(1)


def mask_region(mask: torch.Tensor, padding: int) -> tuple[int, int, int, int] | None:
    """计算单张 [H,W] 遮罩非零区域的 (x, y, width, height)；整张为空时返回 None。"""
    height, width = mask.shape
    # 阈值取 1e-4 而不是 0：缩放/模糊产生的 1e-6 级噪声不该把边界框撑满全图
    rows, columns = torch.where(mask > 1e-4)
    if rows.numel() == 0:
        return None

    x1 = max(0, int(columns.min().item()) - padding)
    x2 = min(width, int(columns.max().item()) + 1 + padding)
    y1 = max(0, int(rows.min().item()) - padding)
    y2 = min(height, int(rows.max().item()) + 1 + padding)
    return x1, y1, x2 - x1, y2 - y1


def _union_region(masks: torch.Tensor, padding: int) -> tuple[int, int, int, int]:
    """合并批次中所有遮罩的非零区域，返回统一的裁剪框。

    整批遮罩都为空时退回整幅画面，避免下游拿到 0x0 的张量。
    """
    height, width = masks.shape[1:3]
    regions = [mask_region(masks[index], padding) for index in range(masks.shape[0])]
    found = [region for region in regions if region is not None]
    if not found:
        return 0, 0, width, height

    x1 = min(region[0] for region in found)
    y1 = min(region[1] for region in found)
    x2 = max(region[0] + region[2] for region in found)
    y2 = max(region[1] + region[3] for region in found)
    return x1, y1, max(0, x2 - x1), max(0, y2 - y1)


def crop_to_bounding_box(
    mask: torch.Tensor,
    padding: int,
    blur: int,
    image: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int, int, int]]:
    """把遮罩（以及可选图像）裁剪到非零像素的外接矩形。

    批次中所有遮罩共同决定一个裁剪框，因此输出批次尺寸保持不变；
    整批遮罩都为空时退回整幅画面而不是抛出异常。
    """
    if not 0 <= int(padding) <= MAX_PADDING:
        raise ValueError(f"边距必须在 0–{MAX_PADDING} 之间")
    if not 0 <= int(blur) <= MAX_BLUR:
        raise ValueError(f"模糊半径必须在 0–{MAX_BLUR} 之间")

    masks = _normalize_masks(mask)
    batch, mask_height, mask_width = masks.shape

    if int(blur) > 0:
        masks = _gaussian_blur(masks, int(blur))

    if image is None:
        # 与输出 MASK 使用同一份（模糊后）遮罩，保证两个输出内容一致
        images = masks.unsqueeze(-1).repeat(1, 1, 1, 3)
    else:
        images = _normalize_image(image)
        if tuple(images.shape[1:3]) != (mask_height, mask_width):
            # 用 "disabled" 拉伸对齐到遮罩坐标系；"center" 会先居中裁剪，
            # 宽高比不同时裁到的内容与遮罩区域错位（与 LN-遮罩裁剪一致）。
            images = common_upscale(
                images.movedim(-1, 1),
                mask_width,
                mask_height,
                "bicubic",
                "disabled",
            ).movedim(1, -1)
        images = _match_batch(images, batch)

    x, y, box_width, box_height = _union_region(masks, int(padding))
    return (
        masks[:, y : y + box_height, x : x + box_width].contiguous(),
        images[:, y : y + box_height, x : x + box_width, :].contiguous(),
        (x, y, box_width, box_height),
    )


class LNMaskBoundingBox(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LNMaskBoundingBox",
            display_name="LN-遮罩边界框",
            category="LN/遮罩",
            description=(
                "计算遮罩中所有非零像素的外接矩形，并按该区域同时裁剪图像与遮罩，"
                "输出左上角坐标和宽高。"
            ),
            search_aliases=[
                "遮罩边界框",
                "边界框",
                "外接矩形",
                "裁剪遮罩",
                "Mask Bounding Box",
                "BBox",
                "Mask Crop",
            ],
            inputs=[
                io.Image.Input(
                    "image",
                    display_name="图像",
                    tooltip="与遮罩一同裁剪的图像；请连接与遮罩对应的画面。",
                ),
                io.Int.Input(
                    "padding",
                    display_name="边距",
                    default=0,
                    min=0,
                    max=MAX_PADDING,
                    step=1,
                    display_mode=io.NumberDisplay.number,
                    tooltip="在非零区域四周额外保留的像素数；超出画面时自动裁剪。",
                ),
                io.Int.Input(
                    "blur",
                    display_name="模糊半径",
                    default=0,
                    min=0,
                    max=MAX_BLUR,
                    step=1,
                    display_mode=io.NumberDisplay.number,
                    tooltip=(
                        "在计算边界框之前对遮罩做的高斯模糊；0 表示不模糊，1 等于原图的 1×1 核（无变化）。"
                        "模糊会让非零像素向外扩散，因此边界框会随之略微变大。"
                    ),
                ),
                io.Mask.Input(
                    "mask",
                    display_name="遮罩",
                    tooltip="需要计算外接矩形的遮罩；支持 [H,W] 与 [B,H,W]，整批共用一个裁剪框。",
                ),
            ],
            outputs=[
                io.Image.Output(
                    "IMAGE",
                    display_name="图像",
                    tooltip=(
                        "裁剪到边界框区域的图像。界面上图像为必填；"
                        "仅当通过 API 直接调用且未传图像时，才由遮罩生成三通道画面。"
                    ),
                ),
                io.Mask.Output(
                    "MASK",
                    display_name="遮罩",
                    tooltip="裁剪到边界框区域的遮罩。",
                ),
                io.Int.Output("x", display_name="X 坐标", tooltip="边界框左边缘坐标。"),
                io.Int.Output("y", display_name="Y 坐标", tooltip="边界框上边缘坐标。"),
                io.Int.Output("width", display_name="宽度", tooltip="边界框宽度（像素）。"),
                io.Int.Output("height", display_name="高度", tooltip="边界框高度（像素）。"),
            ],
        )

    @classmethod
    def execute(
        cls,
        mask: torch.Tensor,
        padding: int,
        blur: int,
        image: torch.Tensor | None = None,
    ) -> io.NodeOutput:
        cropped_mask, cropped_image, box = crop_to_bounding_box(
            mask,
            int(padding),
            int(blur),
            image,
        )
        x, y, width, height = box
        return io.NodeOutput(cropped_image, cropped_mask, x, y, width, height)
