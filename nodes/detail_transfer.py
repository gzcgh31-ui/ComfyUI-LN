"""LN-细节迁移: 把细节图的纹理细节迁移到目标图的颜色光影上。

行为参考 ComfyUI-Easy-Use 的 Image Detail Transfer（频率分离式混合），
混合公式为标准图像合成数学；实现为自写代码，见 THIRD_PARTY_NOTICES.md。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from comfy_api.latest import io

MODE_CHOICES = (
    "相加",
    "正片叠底",
    "滤色",
    "叠加",
    "柔光",
    "强光",
    "颜色减淡",
    "颜色加深",
    "差值",
    "排除",
    "划分",
)

_MODE_KEYS = {
    "相加": "add",
    "正片叠底": "multiply",
    "滤色": "screen",
    "叠加": "overlay",
    "柔光": "soft_light",
    "强光": "hard_light",
    "颜色减淡": "color_dodge",
    "颜色加深": "color_burn",
    "差值": "difference",
    "排除": "exclusion",
    "划分": "divide",
}

_EPS = 1e-6


def _reflect_pad(x: torch.Tensor, pad: int) -> torch.Tensor:
    """四边反射填充（与 torchvision GaussianBlur 相同语义）。

    F.pad 的 reflect 要求填充小于边长，大 sigma 小图会报错；
    这里用镜像索引实现，任意填充都成立，结果与 F.pad reflect 一致。
    """
    if pad == 0:
        return x

    def indices(size: int) -> torch.Tensor:
        if size == 1:
            return torch.zeros(size + 2 * pad, dtype=torch.long, device=x.device)
        period = 2 * (size - 1)
        idx = torch.arange(-pad, size + pad, device=x.device) % period
        return torch.where(idx < size, idx, period - idx)

    x = x.index_select(3, indices(x.shape[3]))
    x = x.index_select(2, indices(x.shape[2]))
    return x


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """高斯模糊 [B,C,H,W]，kernel_size=6*int(sigma)+1、反射填充。

    与 torchvision GaussianBlur 数学等价（可分离卷积），不引入 torchvision 依赖。
    """
    sigma = max(float(sigma), 0.01)
    kernel_size = 6 * int(sigma) + 1
    if kernel_size == 1:
        return x
    radius = kernel_size // 2
    coords = torch.arange(-radius, radius + 1, dtype=torch.float32, device=x.device)
    kernel = torch.exp(-(coords**2) / (2.0 * sigma * sigma))
    kernel = kernel / kernel.sum()
    channels = x.shape[1]
    weight_h = kernel.view(1, 1, 1, -1).expand(channels, 1, 1, -1).contiguous()
    weight_v = kernel.view(1, 1, -1, 1).expand(channels, 1, -1, 1).contiguous()
    padded = _reflect_pad(x, radius)
    blurred = F.conv2d(padded, weight_h, groups=channels)
    blurred = F.conv2d(blurred, weight_v, groups=channels)
    return blurred


def _blend(mode_key: str, source: torch.Tensor, blurred_source: torch.Tensor,
           blurred_target: torch.Tensor) -> torch.Tensor:
    """11 种混合公式：blurred_target 是目标图低频，source 是细节图。"""
    if mode_key == "add":
        return (source - blurred_source) + blurred_target
    if mode_key == "multiply":
        return source * blurred_target
    if mode_key == "screen":
        return 1 - (1 - source) * (1 - blurred_target)
    if mode_key == "overlay":
        return torch.where(
            blurred_target < 0.5,
            2 * source * blurred_target,
            1 - 2 * (1 - source) * (1 - blurred_target),
        )
    if mode_key == "soft_light":
        return (1 - 2 * blurred_target) * source**2 + 2 * blurred_target * source
    if mode_key == "hard_light":
        return torch.where(
            source < 0.5,
            2 * source * blurred_target,
            1 - 2 * (1 - source) * (1 - blurred_target),
        )
    if mode_key == "difference":
        return torch.abs(blurred_target - source)
    if mode_key == "exclusion":
        return 0.5 - 2 * (blurred_target - 0.5) * (source - 0.5)
    if mode_key == "color_dodge":
        return blurred_target / (1 - source + _EPS)
    if mode_key == "color_burn":
        return 1 - (1 - blurred_target) / (source + _EPS)
    if mode_key == "divide":
        return (source / (blurred_source + _EPS)) * blurred_target
    raise ValueError(f"混合模式必须是 {MODE_CHOICES} 之一，当前为 {mode_key!r}")


def _check_image(image: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(image, torch.Tensor) or image.ndim != 4:
        raise ValueError(f"{name}必须是形状为 [B,H,W,C] 的 IMAGE 张量")
    if image.shape[0] <= 0 or image.shape[1] <= 0 or image.shape[2] <= 0:
        raise ValueError(f"{name}尺寸必须大于 0，当前为 {tuple(image.shape)}")
    if image.shape[-1] not in (1, 2, 3, 4):
        raise ValueError(f"{name}通道数必须是 1/2/3/4，当前为 {image.shape[-1]}")
    return image.detach().to(dtype=torch.float32)


def _split_rgb_alpha(image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
    """拆出 RGB [B,H,W,3] 与 Alpha [B,H,W,1]（无 Alpha 时为 None）。"""
    channels = image.shape[-1]
    if channels == 1:
        return image.expand(-1, -1, -1, 3), None
    if channels == 2:
        return image[..., :1].expand(-1, -1, -1, 3), image[..., 1:]
    if channels == 3:
        return image, None
    return image[..., :3], image[..., 3:]


def _broadcast_batch(*tensors: torch.Tensor | None, names: tuple[str, ...]) -> list:
    counts = [t.shape[0] for t in tensors if t is not None]
    batch = max(counts)
    result = []
    for tensor, name in zip(tensors, names):
        if tensor is None:
            result.append(None)
        elif tensor.shape[0] == batch:
            result.append(tensor)
        elif tensor.shape[0] == 1:
            result.append(tensor.expand(batch, *tensor.shape[1:]))
        else:
            raise ValueError(
                f"{name}批次 {tensor.shape[0]} 与其他输入批次 {batch} 不一致，"
                "请让各输入数量相同，或其中一部分只输入一张"
            )
    return result


def detail_transfer(
    target: torch.Tensor,
    source: torch.Tensor,
    mode: str = "相加",
    blur_sigma: float = 1.0,
    blend_factor: float = 1.0,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """细节迁移：输出 = 目标图低频 + 细节图细节（按混合模式合成）。

    输出尺寸与细节图一致（目标图尺寸不同时先缩放）；遮罩限定迁移区域；
    Alpha 原样保留目标图的。批次为 1 的一方自动广播。
    """
    if mode not in _MODE_KEYS:
        raise ValueError(f"混合模式必须是 {MODE_CHOICES} 之一，当前为 {mode!r}")
    target = _check_image(target, "目标图")
    source = _check_image(source, "细节图")
    if mask is not None:
        if not isinstance(mask, torch.Tensor) or mask.ndim not in (2, 3):
            raise ValueError("遮罩必须是形状为 [B,H,W] 的 MASK 张量")
        mask = mask.detach().to(dtype=torch.float32)
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
    target, source, mask = _broadcast_batch(
        target, source, mask, names=("目标图", "细节图", "遮罩")
    )

    # 与 LN-遮罩模糊生长一致：有 GPU 主动上 GPU 算，输出回 CPU。
    device = torch.device("cuda") if torch.cuda.is_available() else source.device
    target = target.to(device)
    source = source.to(device)
    if mask is not None:
        mask = mask.to(device)

    height, width = int(source.shape[1]), int(source.shape[2])
    if target.shape[1:3] != source.shape[1:3]:
        target = F.interpolate(
            target.permute(0, 3, 1, 2),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        ).permute(0, 2, 3, 1)
    if mask is not None and mask.shape[1:] != source.shape[1:3]:
        mask = F.interpolate(
            mask.unsqueeze(1),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)

    target_rgb, target_alpha = _split_rgb_alpha(target)
    source_rgb, _ = _split_rgb_alpha(source)
    target_chw = target_rgb.permute(0, 3, 1, 2).contiguous()
    source_chw = source_rgb.permute(0, 3, 1, 2).contiguous()

    blurred_target = gaussian_blur(target_chw, blur_sigma)
    blurred_source = gaussian_blur(source_chw, blur_sigma)
    merged = _blend(_MODE_KEYS[mode], source_chw, blurred_source, blurred_target)
    merged = torch.lerp(target_chw, merged, float(blend_factor))
    if mask is not None:
        merged = torch.lerp(target_chw, merged, mask.clamp(0.0, 1.0).unsqueeze(1))
    merged = torch.nan_to_num(merged, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    result = merged.permute(0, 2, 3, 1).contiguous()

    if target_alpha is not None:
        result = torch.cat([result, target_alpha.clamp(0.0, 1.0)], dim=-1)
    elif target.shape[-1] == 1 and source.shape[-1] == 1:
        result = result[..., :1]
    return result.cpu().float()


def _save_preview(image: torch.Tensor, cls) -> list[dict]:
    """把预览图保存到临时目录，返回前端 /view 可用的文件描述列表。

    写法抄 LN-图像与遮罩预览（已真机验证）：io 模块没有 PreviewImage，
    优先 V3 ImageSaveHelper，旧版 ComfyUI 回退核心 PreviewImage 节点。
    """
    try:
        from comfy_api.latest import ui as comfy_ui

        results = comfy_ui.ImageSaveHelper.save_images(
            image,
            filename_prefix="LNDetailTransfer",
            folder_type=io.FolderType.temp,
            cls=cls,
            compress_level=1,
        )
        return [dict(result) for result in results]
    except (ImportError, AttributeError):
        pass

    import nodes as comfy_nodes

    preview_node = comfy_nodes.PreviewImage()
    return preview_node.save_images(image, "LNDetailTransfer")["ui"]["images"]


class LNDetailTransfer(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LNDetailTransfer",
            display_name="LN-细节迁移",
            category="LN/图像",
            description="把细节图的纹理细节迁移到目标图上：目标图提供颜色与光影（低频），细节图提供纹理细节，按混合模式合成，效果类似频率分离。输出尺寸与细节图一致，目标图尺寸不同时自动缩放；可连遮罩限定迁移区域。参考 Easy-Use 的 Image Detail Transfer，参数与混合模式一致，节点自带预览。",
            search_aliases=["细节迁移", "Detail Transfer", "频率分离", "纹理迁移"],
            is_output_node=True,
            inputs=[
                io.Image.Input(
                    "target",
                    display_name="目标图",
                    tooltip="提供颜色与光影（低频）的图，如放大/修复后的图。尺寸与细节图不同时自动缩放到细节图尺寸，输出尺寸与细节图一致。Alpha 通道原样保留。",
                ),
                io.Image.Input(
                    "source",
                    display_name="细节图",
                    tooltip="提供纹理细节的图，如原图或高清图。输出尺寸与这张图一致。",
                ),
                io.Combo.Input(
                    "mode",
                    display_name="混合模式",
                    options=list(MODE_CHOICES),
                    default="相加",
                    tooltip="合成方式：相加=目标低频+细节图高频细节（标准细节迁移，最常用）；正片叠底=整体压暗、保留细节图纹理；滤色=整体提亮；叠加=按目标明暗增强对比；柔光=柔和的对比增强；强光=强烈的对比增强；颜色减淡=高光区大幅提亮；颜色加深=暗部大幅压暗；差值=两图差异越大越亮；排除=低对比的反相感混合；划分=按细节图局部明暗比例校正目标图。拿不准就用相加。",
                ),
                io.Float.Input(
                    "blur_sigma",
                    display_name="模糊半径",
                    default=1.0,
                    min=0.1,
                    max=100.0,
                    step=0.01,
                    tooltip="分离低频/细节的模糊半径：小（如 1）只迁移最细的纹理；大则连局部明暗起伏一起迁移。常用 1~3。",
                ),
                io.Float.Input(
                    "blend_factor",
                    display_name="混合强度",
                    default=1.0,
                    min=-10.0,
                    max=10.0,
                    step=0.001,
                    tooltip="迁移强度：1 为完整迁移，0 为原目标图（缩放后），0~1 之间减弱效果，大于 1 加强（可能溢出截断），负数反向迁移（细节取反）。",
                ),
                io.Mask.Input(
                    "mask",
                    display_name="遮罩（可选）",
                    optional=True,
                    tooltip="可选：限定迁移区域，遮罩为 1 的地方完全迁移、0 的地方保留目标图，中间值按比例混合。尺寸与细节图不同时自动缩放。",
                ),
            ],
            outputs=[
                io.Image.Output("image", display_name="图像"),
            ],
        )

    @classmethod
    def execute(
        cls,
        target: torch.Tensor,
        source: torch.Tensor,
        mode: str = "相加",
        blur_sigma: float = 1.0,
        blend_factor: float = 1.0,
        mask: torch.Tensor | None = None,
    ) -> io.NodeOutput:
        result = detail_transfer(target, source, mode, blur_sigma, blend_factor, mask)
        return io.NodeOutput(result, ui={"images": _save_preview(result, cls)})
