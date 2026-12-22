from __future__ import annotations

import numpy as np
import torch
from comfy_api.latest import io

from .face_common import detect_landmarks
from .face_rectify import _pad_to_size, _warp_rotate

# 与 人脸自动矫正 LN的选项保持一致（测试里断言与 face_rectify 的常量相等）。
CENTER_CHOICES = ("人脸中心", "图像中心")
EDGE_CHOICES = ("内接裁剪", "边缘复制", "扩展画布")
SELECT_CHOICES = ("最大人脸", "最靠中心")


def restore_frame(
    image: np.ndarray,
    angle: float,
    *,
    center_mode: str,
    edge_mode: str,
    select_mode: str,
) -> np.ndarray:
    """把单帧 [H,W,C] 浮点图按矫正角度 angle 反向旋转回原角度。

    矫正流程是先 np.rot90(quarter) 再细角度旋转；还原按逆序操作：
    先反向细角度旋转，再反向 rot90。angle 为 0 时原样返回（逐像素不变）。
    """
    total = (float(angle) + 180.0) % 360.0 - 180.0
    if abs(total) < 1e-6:
        return image
    signed_quarter = int(round(total / 90.0))
    fine_roll = total - signed_quarter * 90.0

    height, width = image.shape[:2]
    center = ((width - 1) / 2.0, (height - 1) / 2.0)
    if center_mode == "人脸中心" and abs(fine_roll) >= 1e-6:
        face = detect_landmarks(image, select_mode)
        if face is not None:
            center = (
                (face.left_eye[0] + face.right_eye[0]) / 2.0,
                (face.left_eye[1] + face.right_eye[1]) / 2.0,
            )

    result = image
    if abs(fine_roll) >= 1e-6:
        result = _warp_rotate(result, -fine_roll, center, edge_mode)
    if signed_quarter:
        result = np.rot90(result, -signed_quarter)
    return np.ascontiguousarray(result, dtype=np.float32)


def _first(value, default):
    """is_input_list 模式下控件值以列表到达，取第一个；标量原样返回。"""
    if isinstance(value, (list, tuple)):
        return value[0] if value else default
    return value


def _collect_frames(image) -> tuple[list[torch.Tensor], torch.Tensor | None]:
    """把 image 输入归一化为帧列表。

    is_input_list 模式下 image 以列表到达：上游是普通批次时列表里只有一个
    [B,H,W,C] 张量（引擎为对齐角度列表长度可能把同一张量重复填充，按对象
    去重）；上游是列表输出时每个元素是一帧或一批。直接调用时也接受单个张量。
    返回 (帧列表, 原始单张量或 None)。
    """
    if isinstance(image, torch.Tensor):
        tensors = [image]
        single = image
    elif isinstance(image, (list, tuple)):
        tensors = []
        seen: set[int] = set()
        for item in image:
            if id(item) in seen:
                continue
            seen.add(id(item))
            tensors.append(item)
        single = tensors[0] if len(tensors) == 1 else None
    else:
        raise ValueError(f"图像必须是 [B,H,W,C] 张量，当前为 {type(image).__name__}")
    if not tensors:
        raise ValueError("图像输入为空")

    frames: list[torch.Tensor] = []
    for tensor in tensors:
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 4:
            raise ValueError(f"图像必须是 [B,H,W,C] 张量，当前为 {type(tensor).__name__}")
        if tensor.shape[0] <= 0 or tensor.shape[1] <= 0 or tensor.shape[2] <= 0:
            raise ValueError(f"图像尺寸必须大于 0，当前为 {tuple(tensor.shape)}")
        if tensor.shape[-1] not in (1, 2, 3, 4):
            raise ValueError(f"图像通道数必须是 1/2/3/4，当前为 {tensor.shape[-1]}")
        frames.extend(tensor[index] for index in range(tensor.shape[0]))
    return frames, single


def _collect_angles(angle, count: int) -> list[float]:
    """把 angle 输入归一化为与帧数等长的列表（单值广播，短列表重复末值）。"""
    if isinstance(angle, (list, tuple)):
        values = [float(value) for value in angle]
    elif angle is None:
        values = [0.0]
    else:
        values = [float(angle)]
    if not values:
        values = [0.0]
    if len(values) < count:
        values = values + [values[-1]] * (count - len(values))
    return values[:count]


class LNFaceRestore(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LNFaceRestore",
            display_name="人脸角度还原 LN",
            category="LN/图像",
            description=(
                "与 人脸自动矫正 LN配对：把矫正节点的「矫正角度」输出连到本节点的角度输入，"
                "已扶正的图像会反向旋转回原来的倾斜角度（含 90° 级方向修正），"
                "适合矫正后处理完再贴回原图角度。角度也可手动填写；为 0 时原图直通。"
                "人脸中心模式需要 mediapipe 库（pip install mediapipe）。"
            ),
            search_aliases=[
                "人脸还原",
                "角度还原",
                "反向旋转",
                "转回原角度",
                "Face Restore",
                "Rotate Back",
            ],
            # 接收矫正节点的角度列表输出：所有输入以列表到达，批次逐帧对应角度。
            is_input_list=True,
            inputs=[
                io.Image.Input(
                    "image",
                    display_name="图像",
                    tooltip="已矫正（扶正）的图像；批次逐帧按各自角度还原，输出统一对齐到最大尺寸。",
                ),
                io.Float.Input(
                    "angle",
                    display_name="矫正角度",
                    default=0.0,
                    min=-360.0,
                    max=360.0,
                    step=0.01,
                    display_mode=io.NumberDisplay.number,
                    tooltip=(
                        "矫正时实际应用的旋转角（度）：直接连 人脸自动矫正 LN的「矫正角度」输出，"
                        "批次逐帧对应；也可手动填写单值广播到所有帧。为 0 时原图直通。"
                    ),
                ),
                io.Combo.Input(
                    "center_mode",
                    display_name="旋转中心",
                    options=list(CENTER_CHOICES),
                    default="人脸中心",
                    tooltip=(
                        "人脸中心：先在当前图上重新检测双眼中点作旋转中心（与矫正时一致，检不出人脸时退回图像中心）；"
                        "图像中心：绕画面中心旋转。建议与矫正节点选一致。"
                    ),
                ),
                io.Combo.Input(
                    "edge_mode",
                    display_name="边缘处理",
                    options=list(EDGE_CHOICES),
                    default="内接裁剪",
                    tooltip=(
                        "反向旋转后露出的三角区处理：内接裁剪裁到最大内接矩形（无涂抹、尺寸变小）；"
                        "边缘复制保持原尺寸、三角区用边缘像素拉伸填充；扩展画布扩大画布完整保留画面。"
                        "配对建议：矫正时用扩展画布、还原时用内接裁剪，内容完整保留、尺寸接近原图（角度较大时略有出入）；"
                        "矫正时已内接裁剪掉的边角无法恢复。"
                    ),
                ),
                io.Combo.Input(
                    "select_mode",
                    display_name="人脸选择",
                    options=list(SELECT_CHOICES),
                    default="最大人脸",
                    tooltip="仅人脸中心模式使用：多人脸时用哪张脸的双眼中点作旋转中心，最大人脸取面积最大者，最靠中心取离画面中心最近者。",
                ),
            ],
            outputs=[
                io.Image.Output(
                    "image",
                    display_name="还原图像",
                    tooltip="转回原角度的图像；角度为 0 的帧原样保留。批次输出对齐到最大帧尺寸（边缘补边）。",
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        image,
        angle=0.0,
        center_mode: str = "人脸中心",
        edge_mode: str = "内接裁剪",
        select_mode: str = "最大人脸",
    ) -> io.NodeOutput:
        center_mode = _first(center_mode, "人脸中心")
        edge_mode = _first(edge_mode, "内接裁剪")
        select_mode = _first(select_mode, "最大人脸")
        if center_mode not in CENTER_CHOICES:
            raise ValueError(f"旋转中心必须是 {CENTER_CHOICES} 之一，当前为 {center_mode!r}")
        if edge_mode not in EDGE_CHOICES:
            raise ValueError(f"边缘处理必须是 {EDGE_CHOICES} 之一，当前为 {edge_mode!r}")
        if select_mode not in SELECT_CHOICES:
            raise ValueError(f"人脸选择必须是 {SELECT_CHOICES} 之一，当前为 {select_mode!r}")

        frames, single = _collect_frames(image)
        angles = _collect_angles(angle, len(frames))

        if single is not None and all(abs(value) < 1e-6 for value in angles):
            return io.NodeOutput(single)

        results: list[np.ndarray] = []
        for frame, frame_angle in zip(frames, angles):
            array = frame.detach().to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0).numpy()
            results.append(
                restore_frame(
                    array,
                    frame_angle,
                    center_mode=center_mode,
                    edge_mode=edge_mode,
                    select_mode=select_mode,
                )
            )

        max_h = max(r.shape[0] for r in results)
        max_w = max(r.shape[1] for r in results)
        stacked = np.stack([_pad_to_size(r, max_h, max_w) for r in results], axis=0)
        return io.NodeOutput(torch.from_numpy(np.ascontiguousarray(stacked)))
