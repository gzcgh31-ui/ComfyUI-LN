from __future__ import annotations

import math

import numpy as np
import torch
from comfy_api.latest import io

from .face_common import border_average_color, detect_landmarks, warp_affine

SELECT_CHOICES = ("最大人脸", "最靠中心")
FILL_CHOICES = ("边缘复制", "边框颜色", "自定义颜色")

# 标准脸模板（ArcFace 112 模板的双眼与鼻尖位置，归一化坐标）
TEMPLATE_POINTS = (
    (38.2946 / 112.0, 51.6963 / 112.0),
    (73.5318 / 112.0, 51.5014 / 112.0),
    (56.0252 / 112.0, 71.7366 / 112.0),
)

# 关键点拟合权重（左眼、右眼、鼻尖）：双眼权重更高，保证眼线水平与
# 眼位准确；鼻尖偏离中线是正常解剖差异，等权拟合会把眼睛带歪。
POINT_WEIGHTS = (5.0, 5.0, 1.0)


def similarity_transform(
    src_points: np.ndarray,
    dst_points: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """加权最小二乘相似变换（Umeyama）：返回 (2x2 矩阵, 平移, 缩放, 旋转角)。

    旋转角为屏幕逆时针方向的度数；变换保证是真旋转（行列式为正），
    不会把人脸镜像翻转。weights 为每对点的权重，None 表示等权。
    """
    src = np.asarray(src_points, dtype=np.float64)
    dst = np.asarray(dst_points, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or src.shape[0] < 2:
        raise ValueError("相似变换需要至少 2 对二维点")
    if weights is None:
        w = np.full(src.shape[0], 1.0 / src.shape[0])
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (src.shape[0],) or np.any(w < 0) or float(w.sum()) <= 0:
            raise ValueError("权重必须是与关键点数量一致的非负数且总和大于 0")
        w = w / w.sum()
    src_center = (src * w[:, None]).sum(axis=0)
    dst_center = (dst * w[:, None]).sum(axis=0)
    src_centered = src - src_center
    dst_centered = dst - dst_center
    variance = float((w * (src_centered**2).sum(axis=1)).sum())
    if variance < 1e-9:
        raise ValueError("源关键点退化（重合或共线过近），无法计算相似变换")
    covariance = (dst_centered * w[:, None]).T @ src_centered
    u, singular, vt = np.linalg.svd(covariance)
    sign = float(np.sign(np.linalg.det(u @ vt)))
    if sign == 0:
        sign = 1.0
    d = np.diag([1.0, sign])
    rotation = u @ d @ vt
    scale = float((singular * np.diag(d)).sum() / variance)
    matrix = scale * rotation
    offset = dst_center - matrix @ src_center
    angle = math.degrees(math.atan2(-matrix[1, 0], matrix[0, 0]))
    return matrix, offset, scale, angle


def _parse_hex_color(text: str) -> tuple[float, float, float]:
    value = text.strip().lstrip("#")
    if len(value) != 6:
        raise ValueError(f"自定义填充色必须是 #RRGGBB 格式，当前为 {text!r}")
    try:
        r = int(value[0:2], 16) / 255.0
        g = int(value[2:4], 16) / 255.0
        b = int(value[4:6], 16) / 255.0
    except ValueError as error:
        raise ValueError(f"自定义填充色必须是 #RRGGBB 格式，当前为 {text!r}") from error
    return r, g, b


def _fit_canvas(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """把图像居中裁剪/补边到目标尺寸（未检出人脸时的直通尺寸适配）。"""
    h, w = image.shape[:2]
    if h > height:
        top = (h - height) // 2
        image = image[top : top + height]
        h = height
    if w > width:
        left = (w - width) // 2
        image = image[:, left : left + width]
        w = width
    if h < height or w < width:
        pad_h, pad_w = height - h, width - w
        top, left = pad_h // 2, pad_w // 2
        image = np.pad(image, ((top, pad_h - top), (left, pad_w - left), (0, 0)), mode="edge")
    return np.ascontiguousarray(image)


def _landmark_points(face) -> np.ndarray:
    return np.array([face.left_eye, face.right_eye, face.nose], dtype=np.float64)


def align_frame(
    image: np.ndarray,
    dst_points: np.ndarray,
    out_height: int,
    out_width: int,
    *,
    select_mode: str,
    fill_mode: str,
    fill_color: tuple[float, float, float],
) -> tuple[np.ndarray, float, float]:
    """把单帧人脸对齐到目标关键点位置，返回 (结果, 缩放, 旋转角)。

    未检出人脸（或关键点退化）时不做变换，只把画面居中适配到输出尺寸，
    缩放记 1、角度记 0。
    """
    face = detect_landmarks(image, select_mode)
    if face is not None:
        src_points = _landmark_points(face)
        eye_distance = float(np.linalg.norm(src_points[1] - src_points[0]))
        if eye_distance >= 1.0:
            matrix, offset, scale, angle = similarity_transform(
                src_points, dst_points, weights=np.array(POINT_WEIGHTS)
            )
            if fill_mode == "边缘复制":
                result = warp_affine(image, matrix, offset, out_height, out_width)
            elif fill_mode == "边框颜色":
                result = warp_affine(
                    image,
                    matrix,
                    offset,
                    out_height,
                    out_width,
                    fill_mode="constant",
                    fill_color=border_average_color(image),
                )
            else:
                result = warp_affine(
                    image,
                    matrix,
                    offset,
                    out_height,
                    out_width,
                    fill_mode="constant",
                    fill_color=fill_color,
                )
            return result, scale, angle
    return _fit_canvas(image, out_height, out_width), 1.0, 0.0


class LNFaceAlign(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LNFaceAlign",
            display_name="LN-面部对齐",
            category="LN/图像",
            description=(
                "把目标图的人脸对齐到参考图人脸（或标准脸模板）的位置、大小与角度："
                "用双眼与鼻尖三个关键点求加权最小二乘相似变换（缩放+旋转+平移），双眼权重更高，"
                "保证眼线水平、眼位准确，鼻尖的正常解剖偏移不会把眼睛带歪；变换经抗锯齿重采样完成，"
                "缩小时边缘不锯齿，也不会镜像翻转人脸。连了参考图时输出为参考图尺寸、脸与参考脸重合；"
                "不连参考图时按标准脸模板输出正方形对齐图（适合证件照、换脸预处理）。"
                "目标图检不出人脸时不做变换、只适配输出尺寸。需要 dlib 库（pip install dlib-bin）。"
                "下拉说明：人脸选择「最大人脸」用面积最大的人脸对齐，「最靠中心」用离画面中心最近的人脸"
                "（目标图与参考图都按此选择）；填充方式「边缘复制」用边缘像素填充变换露出的区域，"
                "「边框颜色」用目标图四边平均色填充，「自定义颜色」用下方自定义填充色填充。"
            ),
            search_aliases=[
                "面部对齐",
                "人脸对齐",
                "标准脸",
                "证件照对齐",
                "Face Align",
                "Face Alignment",
            ],
            inputs=[
                io.Image.Input(
                    "image",
                    display_name="目标图像",
                    tooltip="需要对齐人脸的画面；批次逐帧独立对齐。",
                ),
                io.Image.Input(
                    "reference_image",
                    display_name="参考图像",
                    optional=True,
                    tooltip="对齐目标：输出尺寸与人脸位置/大小/角度都与参考图一致。只使用第一帧。留空则按标准脸模板对齐。",
                ),
                io.Int.Input(
                    "align_size",
                    display_name="对齐尺寸",
                    default=512,
                    min=64,
                    max=4096,
                    step=1,
                    tooltip="未连接参考图像时输出正方形的边长（像素）；连接参考图像时以参考图尺寸为准，本参数不生效。",
                ),
                io.Combo.Input(
                    "select_mode",
                    display_name="人脸选择",
                    options=list(SELECT_CHOICES),
                    default="最大人脸",
                    tooltip="多人脸时用哪张脸对齐：最大人脸取面积最大者；最靠中心取脸中心离画面中心最近者。目标图与参考图都按此选择。",
                ),
                io.Combo.Input(
                    "fill_mode",
                    display_name="填充方式",
                    options=list(FILL_CHOICES),
                    default="边缘复制",
                    tooltip="变换后露出的画外区域如何填充：边缘复制用边缘像素拉伸；边框颜色用目标图四边的平均色；自定义颜色用下方颜色。",
                ),
                io.String.Input(
                    "fill_color",
                    display_name="自定义填充色",
                    default="#000000",
                    tooltip="#RRGGBB 格式颜色；仅填充方式为「自定义颜色」时生效。",
                ),
            ],
            outputs=[
                io.Image.Output(
                    "image",
                    display_name="对齐图像",
                    tooltip="对齐后的图像；有参考图时为参考图尺寸，无参考图时为对齐尺寸的正方形。",
                ),
                io.Float.Output(
                    "scale",
                    display_name="缩放比例",
                    is_output_list=True,
                    tooltip="每帧应用的缩放比例；未检出人脸的帧为 1。",
                ),
                io.Float.Output(
                    "angle",
                    display_name="旋转角度",
                    is_output_list=True,
                    tooltip="每帧应用的旋转角（度，屏幕逆时针为正）；未检出人脸的帧为 0。",
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        reference_image: torch.Tensor | None = None,
        align_size: int = 512,
        select_mode: str = "最大人脸",
        fill_mode: str = "边缘复制",
        fill_color: str = "#000000",
    ) -> io.NodeOutput:
        if select_mode not in SELECT_CHOICES:
            raise ValueError(f"人脸选择必须是 {SELECT_CHOICES} 之一，当前为 {select_mode!r}")
        if fill_mode not in FILL_CHOICES:
            raise ValueError(f"填充方式必须是 {FILL_CHOICES} 之一，当前为 {fill_mode!r}")
        if not isinstance(image, torch.Tensor) or image.ndim != 4:
            raise ValueError(f"目标图像必须是 [B,H,W,C] 张量，当前为 {type(image).__name__}")
        if image.shape[0] <= 0 or image.shape[1] <= 0 or image.shape[2] <= 0:
            raise ValueError(f"目标图像尺寸必须大于 0，当前为 {tuple(image.shape)}")
        if image.shape[-1] not in (1, 2, 3, 4):
            raise ValueError(f"目标图像通道数必须是 1/2/3/4，当前为 {image.shape[-1]}")
        parsed_color = _parse_hex_color(fill_color) if fill_mode == "自定义颜色" else (0.0, 0.0, 0.0)

        if reference_image is not None:
            if not isinstance(reference_image, torch.Tensor) or reference_image.ndim != 4:
                raise ValueError("参考图像必须是 [B,H,W,C] 张量")
            if reference_image.shape[0] <= 0 or reference_image.shape[-1] not in (1, 2, 3, 4):
                raise ValueError(f"参考图像形状无效：{tuple(reference_image.shape)}")
            ref_frame = (
                reference_image[0].detach().to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0).numpy()
            )
            ref_face = detect_landmarks(ref_frame, select_mode)
            if ref_face is None:
                raise ValueError("参考图像中未检测到人脸，无法对齐；请换一张带清晰正脸的参考图，或断开参考图像改用标准脸模板")
            dst_points = _landmark_points(ref_face)
            out_height, out_width = int(ref_frame.shape[0]), int(ref_frame.shape[1])
        else:
            if not 64 <= int(align_size) <= 4096:
                raise ValueError(f"对齐尺寸必须在 64-4096 之间，当前为 {align_size}")
            out_height = out_width = int(align_size)
            dst_points = np.array(
                [(x * (out_width - 1), y * (out_height - 1)) for x, y in TEMPLATE_POINTS],
                dtype=np.float64,
            )

        frames = image.detach().to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0).numpy()
        results: list[np.ndarray] = []
        scales: list[float] = []
        angles: list[float] = []
        for index in range(frames.shape[0]):
            result, scale, angle = align_frame(
                frames[index],
                dst_points,
                out_height,
                out_width,
                select_mode=select_mode,
                fill_mode=fill_mode,
                fill_color=parsed_color,
            )
            results.append(result)
            scales.append(scale)
            angles.append(angle)

        stacked = np.stack(results, axis=0)
        return io.NodeOutput(torch.from_numpy(np.ascontiguousarray(stacked)), scales, angles)
