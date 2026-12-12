from __future__ import annotations

import math

import numpy as np
import torch
from comfy_api.latest import io

from .face_common import detect_oriented_rgb, rotate_point_ccw, to_rgb_u8, warp_affine

CENTER_CHOICES = ("人脸中心", "图像中心")
EDGE_CHOICES = ("内接裁剪", "边缘复制", "扩展画布")
SELECT_CHOICES = ("最大人脸", "最靠中心")


def _rotation_matrix(angle_degrees: float) -> np.ndarray:
    """内容旋转矩阵：把眼线倾角为 angle 的画面转正（屏幕逆时针为正）。"""
    theta = math.radians(angle_degrees)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    return np.array([[cos_t, sin_t], [-sin_t, cos_t]], dtype=np.float64)


def _inscribed_half_extents(half_w: float, half_h: float, angle_degrees: float) -> tuple[float, float]:
    """旋转后多边形内最大面积的居中轴对齐矩形半宽/半高。

    约束：a·cos+b·sin ≤ half_w 且 a·sin+b·cos ≤ half_h（a、b 为半宽、半高），
    在可行域内最大化面积 a·b；候选为两约束交点与单约束最优点。
    """
    theta = math.radians(abs(angle_degrees) % 90.0)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    if sin_t < 1e-9:
        return half_w, half_h
    candidates: list[tuple[float, float]] = []
    det = cos_t * cos_t - sin_t * sin_t
    if det > 1e-9:
        a = (half_w * cos_t - half_h * sin_t) / det
        b = (half_h * cos_t - half_w * sin_t) / det
        if a > 0 and b > 0:
            candidates.append((a, b))
    a1, b1 = half_w / (2.0 * cos_t), half_w / (2.0 * sin_t)
    if a1 * sin_t + b1 * cos_t <= half_h + 1e-9:
        candidates.append((a1, b1))
    a2, b2 = half_h / (2.0 * sin_t), half_h / (2.0 * cos_t)
    if a2 * cos_t + b2 * sin_t <= half_w + 1e-9:
        candidates.append((a2, b2))
    if not candidates:
        # 退化情形：取满足双约束的等比收缩
        scale = min(half_w / (half_w * cos_t + half_h * sin_t), half_h / (half_w * sin_t + half_h * cos_t))
        return half_w * scale, half_h * scale
    return max(candidates, key=lambda ab: ab[0] * ab[1])


def _warp_rotate(
    image: np.ndarray,
    angle_degrees: float,
    center: tuple[float, float],
    edge_mode: str,
) -> np.ndarray:
    """把 [H,W,C] 浮点图绕 center 旋转 angle 度（屏幕逆时针为正）。"""
    height, width = image.shape[:2]
    matrix = _rotation_matrix(angle_degrees)
    center_vec = np.array(center, dtype=np.float64)

    corners = np.array(
        [[0.0, 0.0], [width - 1.0, 0.0], [0.0, height - 1.0], [width - 1.0, height - 1.0]]
    )
    rotated_corners = (corners - center_vec) @ matrix.T + center_vec

    if edge_mode == "扩展画布":
        min_xy = rotated_corners.min(axis=0)
        max_xy = rotated_corners.max(axis=0)
        shift = -np.floor(min_xy)
        out_center = center_vec + shift
        out_width = int(math.ceil(max_xy[0] + shift[0])) + 1
        out_height = int(math.ceil(max_xy[1] + shift[1])) + 1
    else:
        out_center = center_vec
        out_width, out_height = width, height

    offset = out_center - matrix @ center_vec
    if edge_mode == "扩展画布":
        # 扩出的四角用纯色（带透明通道时透明）填充，不要边缘拉伸拖影，
        # 否则与“边缘复制”选项没有区别。
        rotated = warp_affine(
            image, matrix, offset, out_height, out_width,
            fill_mode="constant", fill_alpha=0.0,
        )
    else:
        rotated = warp_affine(image, matrix, offset, out_height, out_width)

    if edge_mode == "内接裁剪":
        image_center = np.array([(width - 1) / 2.0, (height - 1) / 2.0])
        poly_center = matrix @ (image_center - center_vec) + out_center
        half_a, half_b = _inscribed_half_extents((width - 1) / 2.0, (height - 1) / 2.0, angle_degrees)
        x0 = max(0, int(math.ceil(poly_center[0] - half_a)))
        x1 = min(out_width - 1, int(math.floor(poly_center[0] + half_a)))
        y0 = max(0, int(math.ceil(poly_center[1] - half_b)))
        y1 = min(out_height - 1, int(math.floor(poly_center[1] + half_b)))
        if x1 >= x0 and y1 >= y0:
            rotated = rotated[y0 : y1 + 1, x0 : x1 + 1]
    return np.ascontiguousarray(rotated)


def rectify_frame(
    image: np.ndarray,
    *,
    center_mode: str,
    edge_mode: str,
    select_mode: str,
) -> tuple[np.ndarray, float]:
    """矫正单帧 [H,W,C] 浮点图，返回 (结果, 实际应用的总旋转角)。

    检不出人脸时原样返回（逐像素不变），角度为 0。
    """
    detected = detect_oriented_rgb(to_rgb_u8(image), select_mode)
    if detected is None:
        return image, 0.0
    quarter, face, roll = detected

    total = (quarter * 90.0 + roll + 180.0) % 360.0 - 180.0
    signed_quarter = int(round(total / 90.0))
    quarter_total = signed_quarter % 4
    fine_roll = total - signed_quarter * 90.0

    oriented = np.rot90(image, quarter_total) if quarter_total else image
    oriented = np.ascontiguousarray(oriented)

    # 把关键点从检测方向映射到最终方向，得到旋转中心。
    # 关键点在 np.rot90(frame, quarter) 的坐标系里，quarter 为奇数时宽高已交换。
    frame_shape = image.shape[:2]
    shape = (frame_shape[1], frame_shape[0]) if quarter % 2 else frame_shape
    left, right = face.left_eye, face.right_eye
    steps = (quarter_total - quarter) % 4
    for _ in range(steps):
        left = rotate_point_ccw(left, shape)
        right = rotate_point_ccw(right, shape)
        shape = (shape[1], shape[0])

    height, width = oriented.shape[:2]
    if center_mode == "人脸中心":
        center = ((left[0] + right[0]) / 2.0, (left[1] + right[1]) / 2.0)
    else:
        center = ((width - 1) / 2.0, (height - 1) / 2.0)

    if abs(fine_roll) < 1e-6:
        return oriented.astype(np.float32), float(total)
    return _warp_rotate(oriented, fine_roll, center, edge_mode), float(total)


def _pad_to_size(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """居中用边缘像素补边到目标尺寸（批次对齐用，不裁掉内容）。"""
    h, w = image.shape[:2]
    if (h, w) == (height, width):
        return image
    pad_h, pad_w = height - h, width - w
    top, left = pad_h // 2, pad_w // 2
    return np.pad(image, ((top, pad_h - top), (left, pad_w - left), (0, 0)), mode="edge")


class LNFaceRectify(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LNFaceRectify",
            display_name="LN-人脸自动矫正",
            category="LN/图像",
            description=(
                "自动检测人脸并把整图扶正：用 MediaPipe 478 点网格的多对对称点倾角中位数定角度，"
                "并按 0°/90°/180°/270° 搜索人脸朝向（横置、倒置照片也能扶正）。"
                "检不出人脸时原图直通。需要 mediapipe 库（pip install mediapipe）。"
            ),
            search_aliases=[
                "人脸矫正",
                "人脸扶正",
                "自动扶正",
                "眼线对齐",
                "倾斜矫正",
                "Face Rectify",
                "Face Straighten",
            ],
            inputs=[
                io.Image.Input(
                    "image",
                    display_name="图像",
                    tooltip="需要扶正的画面；批次逐帧独立检测与矫正，输出统一对齐到最大尺寸。",
                ),
                io.Boolean.Input(
                    "enable_fix",
                    display_name="启用矫正",
                    default=True,
                    label_on="启用",
                    label_off="关闭",
                    tooltip="关闭时原样返回输入图像（含透明通道），不做任何处理。",
                ),
                io.Combo.Input(
                    "center_mode",
                    display_name="旋转中心",
                    options=list(CENTER_CHOICES),
                    default="人脸中心",
                    tooltip="人脸中心：绕双眼中点旋转，人脸在画面中的位置不变；图像中心：绕画面中心旋转，整体构图不变。",
                ),
                io.Combo.Input(
                    "edge_mode",
                    display_name="边缘处理",
                    options=list(EDGE_CHOICES),
                    default="内接裁剪",
                    tooltip=(
                        "旋转后露出的三角区处理：内接裁剪裁到几何精确的最大内接矩形（无涂抹、尺寸变小）；"
                        "边缘复制保持原尺寸、三角区用边缘像素拉伸填充；扩展画布扩大画布完整保留画面。"
                    ),
                ),
                io.Combo.Input(
                    "select_mode",
                    display_name="人脸选择",
                    options=list(SELECT_CHOICES),
                    default="最大人脸",
                    tooltip="多人脸时用哪张脸定矫正角度：最大人脸取面积最大者；最靠中心取脸中心离画面中心最近者。整图只旋转一次。",
                ),
            ],
            outputs=[
                io.Image.Output(
                    "image",
                    display_name="矫正图像",
                    tooltip="扶正后的图像；检不出人脸的帧原样保留。批次输出对齐到最大帧尺寸（边缘补边）。",
                ),
                io.Float.Output(
                    "angle",
                    display_name="矫正角度",
                    is_output_list=True,
                    tooltip="每帧实际应用的总旋转角（度，屏幕逆时针为正，含 90° 级方向修正）；未检出人脸的帧为 0。",
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        enable_fix: bool = True,
        center_mode: str = "人脸中心",
        edge_mode: str = "内接裁剪",
        select_mode: str = "最大人脸",
    ) -> io.NodeOutput:
        if center_mode not in CENTER_CHOICES:
            raise ValueError(f"旋转中心必须是 {CENTER_CHOICES} 之一，当前为 {center_mode!r}")
        if edge_mode not in EDGE_CHOICES:
            raise ValueError(f"边缘处理必须是 {EDGE_CHOICES} 之一，当前为 {edge_mode!r}")
        if select_mode not in SELECT_CHOICES:
            raise ValueError(f"人脸选择必须是 {SELECT_CHOICES} 之一，当前为 {select_mode!r}")
        if not isinstance(image, torch.Tensor) or image.ndim != 4:
            raise ValueError(f"图像必须是 [B,H,W,C] 张量，当前为 {type(image).__name__}")
        if image.shape[0] <= 0 or image.shape[1] <= 0 or image.shape[2] <= 0:
            raise ValueError(f"图像尺寸必须大于 0，当前为 {tuple(image.shape)}")
        if image.shape[-1] not in (1, 2, 3, 4):
            raise ValueError(f"图像通道数必须是 1/2/3/4，当前为 {image.shape[-1]}")

        if not enable_fix:
            return io.NodeOutput(image, [0.0] * int(image.shape[0]))

        frames = image.detach().to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0).numpy()
        results: list[np.ndarray] = []
        angles: list[float] = []
        for index in range(frames.shape[0]):
            result, angle = rectify_frame(
                frames[index],
                center_mode=center_mode,
                edge_mode=edge_mode,
                select_mode=select_mode,
            )
            results.append(result)
            angles.append(angle)

        max_h = max(r.shape[0] for r in results)
        max_w = max(r.shape[1] for r in results)
        stacked = np.stack([_pad_to_size(r, max_h, max_w) for r in results], axis=0)
        return io.NodeOutput(torch.from_numpy(np.ascontiguousarray(stacked)), angles)
