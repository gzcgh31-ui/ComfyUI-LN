from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from comfy_api.latest import io

# 生长/收缩像素数上限：距离变换本身不随 expand 变慢，上限只为防误填超大值。
MAX_EXPAND = 1024
# 软遮罩按灰度层级做形态学，层数越多越精确；二值遮罩只算一层。
_SOFT_LEVELS = 16


def _distance(binary: np.ndarray, tapered_corners: bool) -> np.ndarray:
    """到最近 False 像素的距离（binary 为 True 的区域内部为正距离）。"""
    from scipy import ndimage

    if tapered_corners:
        return ndimage.distance_transform_edt(binary)
    return ndimage.distance_transform_cdt(binary, metric="chessboard").astype(np.float64)


def _morph_binary(binary: np.ndarray, expand: float, tapered_corners: bool) -> np.ndarray:
    """二值遮罩一次算出生长（expand>0）或收缩（expand<0），等价于逐像素迭代膨胀/腐蚀。"""
    amount = abs(round(expand))
    if amount == 0:
        return binary
    if expand > 0:
        if not binary.any():
            return binary
        if binary.all():
            return binary
        # 外部像素到最近前景的距离 <= amount 时被生长覆盖
        return _distance(~binary, tapered_corners) <= amount
    if not binary.any():
        return binary
    # 前景像素到最近背景的距离 > amount 时才保留
    return _distance(binary, tapered_corners) > amount


def _morph_frame(frame: np.ndarray, expand: float, tapered_corners: bool) -> np.ndarray:
    """单帧生长/收缩。软遮罩按灰度层级分别做二值形态学再合成，保留原值渐变。"""
    if round(expand) == 0 or frame.max() <= 0:
        return frame
    unique = np.unique(frame)
    if len(unique) <= 2 and set(unique.tolist()) <= {0.0, 1.0}:
        return _morph_binary(frame > 0.5, expand, tapered_corners).astype(np.float32)
    result = np.zeros_like(frame)
    for level in range(1, _SOFT_LEVELS + 1):
        threshold = level / _SOFT_LEVELS
        grown = _morph_binary(frame >= threshold, expand, tapered_corners)
        result = np.maximum(result, grown.astype(np.float32) * threshold)
    # 与原值取大（生长）/取小（收缩），消除层级量化误差
    if expand > 0:
        result = np.maximum(result, frame)
    else:
        result = np.minimum(result, frame)
    return result.astype(np.float32)


def _gaussian_blur_batch(masks: torch.Tensor, blur_radius: float) -> torch.Tensor:
    """整批遮罩一次高斯模糊（可分离卷积），sigma 取 blur_radius，与 PIL 高斯模糊近似一致。"""
    sigma = float(blur_radius)
    radius = max(1, math.ceil(sigma * 3))
    coords = torch.arange(-radius, radius + 1, dtype=torch.float32, device=masks.device)
    kernel = torch.exp(-(coords**2) / (2 * sigma * sigma))
    kernel = (kernel / kernel.sum()).view(1, 1, 1, -1)
    batch = masks.unsqueeze(1)
    batch = F.pad(batch, (radius, radius, 0, 0), mode="replicate")
    batch = F.conv2d(batch, kernel)
    batch = F.pad(batch, (0, 0, radius, radius), mode="replicate")
    batch = F.conv2d(batch, kernel.transpose(2, 3))
    return batch.squeeze(1).clamp(0.0, 1.0)


def _morph_gpu(frames: torch.Tensor, expand: float, tapered_corners: bool) -> torch.Tensor:
    """灰度膨胀/腐蚀：逐像素迭代 3x3 邻域取大/取小，与 KJ 的 kornia 做法等价。

    在输入张量所在设备上算（通常 GPU），软遮罩直接按灰度处理，
    不需要像 CPU 距离变换那样分 16 层。
    """
    amount = abs(round(expand))
    if amount == 0 or frames.max() <= 0:
        return frames
    grow = expand > 0
    result = frames
    for _ in range(amount):
        padded = F.pad(result, (1, 1, 1, 1), value=0.0 if grow else 1.0)
        center = padded[:, 1:-1, 1:-1]
        neighbors = [
            center,
            padded[:, :-2, 1:-1],
            padded[:, 2:, 1:-1],
            padded[:, 1:-1, :-2],
            padded[:, 1:-1, 2:],
        ]
        if not tapered_corners:
            neighbors += [
                padded[:, :-2, :-2],
                padded[:, :-2, 2:],
                padded[:, 2:, :-2],
                padded[:, 2:, 2:],
            ]
        stacked = torch.stack(neighbors, dim=0)
        result = stacked.amax(dim=0) if grow else stacked.amin(dim=0)
    return result


def grow_mask_blur(
    mask: torch.Tensor,
    expand: int = 0,
    incremental_expandrate: float = 0.0,
    tapered_corners: bool = True,
    flip_input: bool = False,
    blur_radius: float = 0.0,
    lerp_alpha: float = 1.0,
    decay_factor: float = 1.0,
    fill_holes: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """遮罩生长/收缩 + 模糊，参数与时序逻辑（incremental/lerp/decay）与 KJ 版一致。

    生长/收缩在输入设备上逐像素迭代（GPU 上与 KJ 的 kornia 同速，
    软遮罩按灰度直接处理）；纯 CPU 输入时改用 scipy 距离变换一次算出。
    模糊用 torch 可分离高斯卷积整批处理。
    """
    if not isinstance(mask, torch.Tensor) or mask.ndim not in (2, 3):
        raise ValueError("遮罩输入必须是形状为 [B,H,W] 的 MASK 张量")
    if abs(int(expand)) > MAX_EXPAND:
        raise ValueError(f"生长像素 expand 不能超过 ±{MAX_EXPAND}，当前为 {expand}")

    # 与 KJ 一样主动上 GPU 算（输入遮罩通常在 CPU），无 GPU 时才走 CPU 距离变换
    device = torch.device("cuda") if torch.cuda.is_available() else mask.device
    frames = mask.detach().to(device=device, dtype=torch.float32)
    if frames.ndim == 2:
        frames = frames.unsqueeze(0)
    frames = frames.clamp(0.0, 1.0)
    if flip_input:
        frames = 1.0 - frames
    on_gpu = frames.is_cuda

    outputs: list[torch.Tensor] = []
    previous: torch.Tensor | None = None
    current_expand = float(expand)
    for frame in frames:
        if abs(current_expand) > MAX_EXPAND * 2:
            raise ValueError(
                f"逐帧累加后的生长像素 {current_expand:.0f} 过大，"
                "请减小 expand 或 incremental_expandrate"
            )
        if on_gpu:
            result = _morph_gpu(frame.unsqueeze(0), current_expand, tapered_corners)[0]
        else:
            result = torch.from_numpy(
                _morph_frame(frame.numpy(), current_expand, tapered_corners)
            )
        if current_expand < 0:
            current_expand -= abs(float(incremental_expandrate))
        else:
            current_expand += abs(float(incremental_expandrate))

        if fill_holes:
            from scipy import ndimage

            filled = ndimage.binary_fill_holes(result.cpu().numpy() > 0)
            filled_t = torch.from_numpy(filled.astype(np.float32)).to(result.device)
            # 只把孔洞像素填为 1，其余保留软值（KJ 版会整体二值化）
            result = torch.maximum(result, filled_t * (result == 0))
        if lerp_alpha < 1.0 and previous is not None:
            result = lerp_alpha * result + (1 - lerp_alpha) * previous
        if decay_factor < 1.0 and previous is not None:
            result = result + decay_factor * previous
            peak = result.max()
            if peak > 0:
                result = result / peak
        previous = result
        outputs.append(result)

    stacked = torch.stack(outputs, dim=0).clamp(0.0, 1.0)
    if blur_radius:
        stacked = _gaussian_blur_batch(stacked, float(blur_radius))
    stacked = stacked.cpu()
    return stacked, 1.0 - stacked


class LNMaskGrowBlur(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LNMaskGrowBlur",
            display_name="LN-遮罩模糊生长",
            category="LN/遮罩",
            description=(
                "遮罩生长/收缩并可边缘模糊（参考 KJ GrowMaskWithBlur，参数一致，"
                "expand 正值生长、负值收缩；"
                "incremental_expandrate 让每帧生长量逐帧累加（视频遮罩）；"
                "lerp_alpha/decay_factor 做帧间时序平滑；fill_holes 填补孔洞。"
                "输出处理后遮罩与反转遮罩。"
            ),
            search_aliases=["遮罩生长", "遮罩扩张", "遮罩模糊", "Grow Mask", "Mask Blur"],
            inputs=[
                io.Mask.Input(
                    "mask",
                    display_name="遮罩",
                    tooltip="要生长/收缩的遮罩，支持批次（逐帧处理）。",
                ),
                io.Int.Input(
                    "expand",
                    display_name="生长像素",
                    default=0,
                    min=-MAX_EXPAND,
                    max=MAX_EXPAND,
                    step=1,
                    tooltip="生长像素数：正值向外扩张，负值向内收缩，0 不变。",
                ),
                io.Float.Input(
                    "incremental_expandrate",
                    display_name="逐帧累加",
                    default=0.0,
                    min=0.0,
                    max=100.0,
                    step=0.1,
                    tooltip="每帧在上一帧基础上再增加的生长量（收缩时同样逐帧加深），视频遮罩逐帧变大/变小用。",
                ),
                io.Boolean.Input(
                    "tapered_corners",
                    display_name="圆角生长",
                    default=True,
                    tooltip="开启：按欧氏距离生长，拐角圆润；关闭：按方形核生长，拐角保持直角。",
                ),
                io.Boolean.Input(
                    "flip_input",
                    display_name="反转输入",
                    default=False,
                    tooltip="开启后先把输入遮罩黑白反转再处理。",
                ),
                io.Float.Input(
                    "blur_radius",
                    display_name="模糊半径",
                    default=0.0,
                    min=0.0,
                    max=100.0,
                    step=0.1,
                    tooltip="边缘高斯模糊半径，0 不模糊；数值越大边缘越柔和。",
                ),
                io.Float.Input(
                    "lerp_alpha",
                    display_name="帧间插值",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip="与上一帧结果的混合比例：1 只用当前帧，越小越平滑但拖影越明显。",
                ),
                io.Float.Input(
                    "decay_factor",
                    display_name="帧间衰减",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip="上一帧结果按此比例叠加到当前帧再归一化，1 为不叠加；做残影/拖尾效果用。",
                ),
                io.Boolean.Input(
                    "fill_holes",
                    display_name="填补孔洞",
                    default=False,
                    optional=True,
                    tooltip="开启后填补遮罩内部的封闭孔洞。",
                ),
            ],
            outputs=[
                io.Mask.Output("mask", display_name="遮罩"),
                io.Mask.Output("mask_inverted", display_name="反转遮罩"),
            ],
        )

    @classmethod
    def execute(
        cls,
        mask: torch.Tensor,
        expand: int = 0,
        incremental_expandrate: float = 0.0,
        tapered_corners: bool = True,
        flip_input: bool = False,
        blur_radius: float = 0.0,
        lerp_alpha: float = 1.0,
        decay_factor: float = 1.0,
        fill_holes: bool = False,
    ) -> io.NodeOutput:
        result, inverted = grow_mask_blur(
            mask,
            expand=expand,
            incremental_expandrate=incremental_expandrate,
            tapered_corners=tapered_corners,
            flip_input=flip_input,
            blur_radius=blur_radius,
            lerp_alpha=lerp_alpha,
            decay_factor=decay_factor,
            fill_holes=fill_holes,
        )
        return io.NodeOutput(result, inverted)
