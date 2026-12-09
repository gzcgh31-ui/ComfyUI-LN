from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from comfy_api.latest import io
from scipy import ndimage

import numpy as np


_MIN_ALPHA = 1.0 / 255.0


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


def _srgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """将 0–1 sRGB 转换为 D65 CIE Lab。"""
    linear = torch.where(
        rgb <= 0.04045,
        rgb / 12.92,
        ((rgb + 0.055) / 1.055).pow(2.4),
    )
    matrix = rgb.new_tensor(
        (
            (0.4124564, 0.3575761, 0.1804375),
            (0.2126729, 0.7151522, 0.0721750),
            (0.0193339, 0.1191920, 0.9503041),
        )
    )
    xyz = linear @ matrix.transpose(0, 1)
    xyz = xyz / rgb.new_tensor((0.95047, 1.0, 1.08883))

    epsilon = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    transformed = torch.where(
        xyz > epsilon,
        xyz.clamp_min(0.0).pow(1.0 / 3.0),
        (kappa * xyz + 16.0) / 116.0,
    )
    x, y, z = transformed.unbind(dim=-1)
    return torch.stack(
        (116.0 * y - 16.0, 500.0 * (x - y), 200.0 * (y - z)),
        dim=-1,
    )


def _sample_edge_colors(
    rgb: torch.Tensor,
    source_alpha: torch.Tensor,
    sample_step: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    height, width = rgb.shape[:2]
    x_indices = torch.arange(0, width, sample_step, device=rgb.device)
    y_indices = torch.arange(0, height, sample_step, device=rgb.device)

    # 四条边拼成坐标对后去重，避免四角被重复计数、背景估计偏向角部颜色。
    pairs = torch.cat(
        (
            torch.stack((torch.zeros_like(x_indices), x_indices), dim=1),
            torch.stack((torch.full_like(x_indices, height - 1), x_indices), dim=1),
            torch.stack((y_indices, torch.zeros_like(y_indices)), dim=1),
            torch.stack((y_indices, torch.full_like(y_indices, width - 1)), dim=1),
        )
    )
    keys = torch.unique(pairs[:, 0] * width + pairs[:, 1])
    ys, xs = keys // width, keys % width
    colors = rgb[ys, xs]
    alphas = source_alpha[ys, xs]
    visible = alphas > _MIN_ALPHA
    return colors[visible], alphas[visible]


def _estimate_background_color(
    rgb: torch.Tensor,
    source_alpha: torch.Tensor,
    sample_step: int,
) -> torch.Tensor | None:
    samples, sample_weights = _sample_edge_colors(rgb, source_alpha, sample_step)
    if samples.shape[0] == 0:
        return None
    if samples.shape[0] == 1:
        return samples[0]

    sample_lab = _srgb_to_lab(samples)
    distances = torch.cdist(sample_lab, sample_lab) / 100.0
    cluster_radius = 0.03
    neighbors = distances <= cluster_radius
    weighted_neighbors = neighbors * sample_weights[None]
    density = weighted_neighbors.sum(dim=1)
    max_density = density.max()
    local_mean = (distances * weighted_neighbors).sum(dim=1) / density.clamp_min(
        _MIN_ALPHA
    )
    local_mean = torch.where(
        density == max_density,
        local_mean,
        torch.full_like(local_mean, float("inf")),
    )
    center_index = local_mean.argmin()
    cluster_members = neighbors[center_index]
    cluster = samples[cluster_members]
    cluster_weights = sample_weights[cluster_members]
    return (cluster * cluster_weights[:, None]).sum(dim=0) / cluster_weights.sum()


def _disk_dilate(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """真圆盘膨胀：到最近真值的欧氏距离不超过 radius 的像素都纳入。"""
    if radius <= 0:
        return mask
    frames = mask.detach().to(device="cpu").numpy()
    dilated = [
        # EDT 对无真值的帧会给出到边界的距离，必须显式保持全假。
        (ndimage.distance_transform_edt(~frame) <= radius)
        if frame.any()
        else np.zeros_like(frame)
        for frame in frames
    ]
    return torch.from_numpy(np.stack(dilated)).to(device=mask.device)


def _gaussian_blur(alpha: torch.Tensor, radius: float) -> torch.Tensor:
    if radius <= 0.0:
        return alpha
    kernel_radius = max(1, math.ceil(radius * 3.0))
    coordinates = torch.arange(
        -kernel_radius,
        kernel_radius + 1,
        device=alpha.device,
        dtype=torch.float32,
    )
    kernel = torch.exp(-(coordinates * coordinates) / (2.0 * radius * radius))
    kernel = kernel / kernel.sum()

    samples = alpha[:, None].to(torch.float32)
    samples = F.pad(samples, (kernel_radius, kernel_radius, 0, 0), mode="replicate")
    samples = F.conv2d(samples, kernel[None, None, None, :])
    samples = F.pad(samples, (0, 0, kernel_radius, kernel_radius), mode="replicate")
    samples = F.conv2d(samples, kernel[None, None, :, None])
    return samples[:, 0].clamp(0.0, 1.0)


def remove_solid_color_background(
    image: torch.Tensor,
    color_threshold: float,
    edge_sample_density: int,
    removal_expansion: int,
    blur_radius: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, _, _, channels = _validate_image(image)
    if not 0.0 <= float(color_threshold) <= 1.0:
        raise ValueError("颜色阈值必须在 0–1 之间")
    if not 10 <= int(edge_sample_density) <= 100:
        raise ValueError("边缘采样密度必须在 10–100 之间")
    if not 0 <= int(removal_expansion) <= 10:
        raise ValueError("移除扩展必须在 0–10 之间")
    if not 0.0 <= float(blur_radius) <= 5.0:
        raise ValueError("模糊半径必须在 0–5 之间")

    output_dtype = image.dtype
    working = image.detach().to(dtype=torch.float32).clamp(0.0, 1.0)
    if channels == 1:
        rgb = working.repeat(1, 1, 1, 3)
        source_alpha = torch.ones_like(working[..., 0])
    else:
        rgb = working[..., :3]
        source_alpha = working[..., 3] if channels == 4 else torch.ones_like(rgb[..., 0])

    distances: list[torch.Tensor] = []
    backgrounds: list[torch.Tensor | None] = []
    for index in range(batch):
        background = _estimate_background_color(
            rgb[index],
            source_alpha[index],
            int(edge_sample_density),
        )
        backgrounds.append(background)
        if background is None:
            distances.append(torch.full_like(source_alpha[index], float("inf")))
            continue
        # 距离归一化为平均每通道差（0–1），与阈值滑杆量程一致。
        distances.append(torch.abs(rgb[index] - background).sum(dim=-1) / 3.0)

    distance = torch.stack(distances, dim=0)
    effective_threshold = math.floor(float(color_threshold) * 255.0) / 255.0
    core_background = distance <= effective_threshold
    generated_alpha = (~core_background).to(torch.float32)
    if int(removal_expansion) > 0:
        expanded = _disk_dilate(core_background, int(removal_expansion))
        generated_alpha = torch.where(expanded, torch.zeros_like(generated_alpha), generated_alpha)
    if float(blur_radius) > 0.0:
        generated_alpha = _gaussian_blur(generated_alpha, float(blur_radius))
    final_alpha = (source_alpha * generated_alpha).clamp(0.0, 1.0)

    cleaned_rgb = rgb.clone()
    # 半透明边缘去污染：源像素可视为前景色与背景色按 Alpha 的混合，
    # 用背景色反解前景色，避免合成到新背景时出现背景色晕。
    for index, background in enumerate(backgrounds):
        if background is None:
            continue
        alpha = final_alpha[index]
        semi = (alpha > _MIN_ALPHA) & (alpha < 1.0)
        if not bool(semi.any()):
            continue
        foreground = (
            rgb[index] - (1.0 - alpha[..., None]) * background
        ) / alpha[..., None].clamp_min(_MIN_ALPHA)
        cleaned_rgb[index] = torch.where(
            semi[..., None],
            foreground.clamp(0.0, 1.0),
            cleaned_rgb[index],
        )
    cleaned_rgb = torch.where(
        final_alpha[..., None] > _MIN_ALPHA,
        cleaned_rgb,
        torch.zeros_like(cleaned_rgb),
    )
    rgba = torch.cat((cleaned_rgb, final_alpha[..., None]), dim=-1)
    foreground_mask = final_alpha
    # 重绘遮罩遵循 ComfyUI 惯例：白色代表待处理（已移除的背景）区域。
    inpaint_mask = 1.0 - foreground_mask
    return (
        rgba.to(dtype=output_dtype).contiguous(),
        foreground_mask.to(dtype=output_dtype).contiguous(),
        inpaint_mask.to(dtype=output_dtype).contiguous(),
    )


class LNRemoveSolidColorBackground(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LNRemoveSolidColorBackground",
            display_name="LN-移除纯色背景",
            category="LN/图像",
            description=(
                "自动检测画面边缘的主要纯色背景，移除全图中的近似背景色并生成透明图像。"
            ),
            search_aliases=["移除纯色背景", "抠图", "透明背景", "色键", "Remove Background"],
            inputs=[
                io.Image.Input(
                    "image",
                    display_name="图像",
                    tooltip="需要移除纯色背景的图像；支持 RGB、RGBA、灰度和图片批次。",
                ),
                io.Float.Input(
                    "color_threshold",
                    display_name="颜色阈值",
                    default=0.1,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    round=0.001,
                    display_mode=io.NumberDisplay.slider,
                    tooltip=(
                        "与背景色的平均每通道颜色差容许范围（0–1）；"
                        "越大移除的近似背景色越多。"
                    ),
                ),
                io.Int.Input(
                    "edge_sample_density",
                    display_name="边缘采样密度",
                    default=30,
                    min=10,
                    max=100,
                    step=5,
                    display_mode=io.NumberDisplay.number,
                    tooltip="沿四周边缘每隔多少像素采样一次；数值越小，采样越密。",
                ),
                io.Int.Input(
                    "removal_expansion",
                    display_name="移除扩展",
                    default=0,
                    min=0,
                    max=10,
                    step=1,
                    display_mode=io.NumberDisplay.number,
                    tooltip="将透明背景向主体内部扩展的像素数，用于清除残留色边。",
                ),
                io.Float.Input(
                    "blur_radius",
                    display_name="模糊半径",
                    default=0.5,
                    min=0.0,
                    max=5.0,
                    step=0.1,
                    round=0.01,
                    display_mode=io.NumberDisplay.slider,
                    tooltip="对遮罩边缘进行对称高斯羽化的半径；0 表示保持硬边。",
                ),
            ],
            outputs=[
                io.Image.Output("IMAGE", display_name="透明背景图像"),
                io.Mask.Output(
                    "MASK",
                    display_name="前景遮罩",
                    tooltip="白色代表保留的前景，黑色代表已移除的背景。",
                ),
                io.Mask.Output(
                    "INPAINT_MASK",
                    display_name="重绘遮罩",
                    tooltip=(
                        "白色代表已移除的背景区域，遵循 ComfyUI 遮罩惯例，"
                        "可直接接修复/重绘类节点；与前景遮罩互补。"
                    ),
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        color_threshold: float,
        edge_sample_density: int,
        removal_expansion: int,
        blur_radius: float,
    ) -> io.NodeOutput:
        rgba, mask, inpaint_mask = remove_solid_color_background(
            image,
            color_threshold,
            edge_sample_density,
            removal_expansion,
            blur_radius,
        )
        return io.NodeOutput(rgba, mask, inpaint_mask)
