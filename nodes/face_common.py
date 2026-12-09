"""人脸检测与几何变换的共享基础（供 LN-人脸自动矫正、LN-面部对齐共用）。

检测使用 dlib 正脸检测器 + 随包 5 点关键点模型（双眼 4 点 + 鼻尖），
dlib 只在真正执行节点时惰性导入：未安装 dlib 时插件其余节点照常加载，
人脸节点给出明确的安装提示。
"""

from __future__ import annotations

import bz2
import math
import threading
import urllib.request
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy import ndimage

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "shape_predictor_5_face_landmarks.dat"
MODEL_URLS = (
    "https://github.com/davisking/dlib-models/raw/master/shape_predictor_5_face_landmarks.dat.bz2",
    "http://dlib.net/files/shape_predictor_5_face_landmarks.dat.bz2",
)


def download_model(destination: Path = MODEL_PATH) -> Path:
    """从 dlib 官方地址下载 5 点关键点模型并解压到 destination。

    GitHub 仓库不随包分发模型二进制：ComfyUI-Manager 安装时会运行
    install.py 下载；手动安装时本函数在首次使用人脸节点时自动下载。
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for url in MODEL_URLS:
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                compressed = response.read()
            data = bz2.decompress(compressed)
            if len(data) < 1_000_000:
                raise ValueError(f"下载的模型文件异常（{len(data)} 字节）")
            temporary = destination.with_suffix(".dat.tmp")
            temporary.write_bytes(data)
            temporary.replace(destination)
            return destination
        except Exception as error:  # noqa: BLE001 - 汇总各镜像错误后统一报错
            last_error = error
    raise RuntimeError(
        "人脸关键点模型下载失败，请检查网络后重试，或手动下载 "
        "http://dlib.net/files/shape_predictor_5_face_landmarks.dat.bz2 "
        f"解压后放到 {destination}。原始错误：{last_error}"
    )


class FaceLandmarks(NamedTuple):
    """一张脸的关键几何量，坐标均为图像像素坐标 (x, y)，y 向下。"""

    area: float
    center: tuple[float, float]
    left_eye: tuple[float, float]
    right_eye: tuple[float, float]
    nose: tuple[float, float]


_detector_lock = threading.Lock()
_detector_cache: tuple | None = None


def load_detector() -> tuple:
    """惰性加载 dlib 检测器与 5 点关键点模型，进程内只加载一次。"""
    global _detector_cache
    if _detector_cache is not None:
        return _detector_cache
    with _detector_lock:
        if _detector_cache is not None:
            return _detector_cache
        try:
            import dlib
        except ImportError as error:
            raise RuntimeError(
                "LN 人脸节点需要 dlib 库：请在 ComfyUI 的 Python 环境中执行 "
                "pip install dlib-bin（Windows）或 pip install dlib，重启 ComfyUI 后再试"
            ) from error
        if not MODEL_PATH.is_file():
            download_model(MODEL_PATH)
        detector = dlib.get_frontal_face_detector()
        predictor = dlib.shape_predictor(str(MODEL_PATH))
        _detector_cache = (detector, predictor)
        return _detector_cache


def run_detector(gray_u8: np.ndarray, upsample: int) -> list[FaceLandmarks]:
    """在灰度图上检测人脸并取 5 点关键点；眼点按图像左右排序。"""
    detector, predictor = load_detector()
    faces: list[FaceLandmarks] = []
    for rect in detector(gray_u8, upsample):
        shape = predictor(gray_u8, rect)
        points = [(float(shape.part(i).x), float(shape.part(i).y)) for i in range(5)]
        eye_a = ((points[0][0] + points[1][0]) / 2.0, (points[0][1] + points[1][1]) / 2.0)
        eye_b = ((points[2][0] + points[3][0]) / 2.0, (points[2][1] + points[3][1]) / 2.0)
        left, right = (eye_a, eye_b) if eye_a[0] <= eye_b[0] else (eye_b, eye_a)
        faces.append(
            FaceLandmarks(
                area=float(rect.width() * rect.height()),
                center=((rect.left() + rect.right()) / 2.0, (rect.top() + rect.bottom()) / 2.0),
                left_eye=left,
                right_eye=right,
                nose=points[4],
            )
        )
    return faces


def roll_degrees(face: FaceLandmarks) -> float:
    """眼线倾角（度）：右眼相对左眼的下沉为正，范围 (-90, 90)。"""
    dx = face.right_eye[0] - face.left_eye[0]
    dy = face.right_eye[1] - face.left_eye[1]
    return math.degrees(math.atan2(dy, dx))


def is_upright(face: FaceLandmarks) -> bool:
    """鼻尖在眼线中点下方即视为正立，用来区分 90° 级翻转。"""
    eye_y = (face.left_eye[1] + face.right_eye[1]) / 2.0
    return face.nose[1] > eye_y


def select_face(faces: list[FaceLandmarks], shape: tuple[int, int], mode: str) -> FaceLandmarks:
    if mode == "最靠中心":
        height, width = shape
        cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
        return min(faces, key=lambda f: (f.center[0] - cx) ** 2 + (f.center[1] - cy) ** 2)
    return max(faces, key=lambda f: f.area)


def rotate_point_ccw(point: tuple[float, float], shape: tuple[int, int]) -> tuple[float, float]:
    """把点从原方向映射到逆时针旋转 90° 后的坐标（与 np.rot90 一致）。"""
    _, width = shape
    x, y = point
    return y, (width - 1) - x


def rotate_point_cw(point: tuple[float, float], shape: tuple[int, int]) -> tuple[float, float]:
    """rotate_point_ccw 的逆映射：把旋转后坐标系的点映射回旋转前。"""
    height, _ = shape
    x, y = point
    return (height - 1) - y, x


def detect_oriented(
    gray_u8: np.ndarray, select_mode: str
) -> tuple[int, FaceLandmarks, float] | None:
    """四方向搜索人脸朝向，返回 (逆时针旋转次数, 旋转后坐标系关键点, 眼线倾角)。

    先查 0°：正立即采用（绝大多数照片在此命中，省三次检测）；
    否则比较 90°/180°/270°，正立优先、倾角绝对值最小、转角最小。
    四个方向都检不出时再放大一倍重试（小脸）。
    """
    for upsample in (0, 1):
        candidates: list[tuple[int, FaceLandmarks, float, bool]] = []
        for quarter in range(4):
            oriented = np.rot90(gray_u8, quarter) if quarter else gray_u8
            faces = run_detector(np.ascontiguousarray(oriented), upsample)
            if not faces:
                continue
            face = select_face(faces, oriented.shape, select_mode)
            roll = roll_degrees(face)
            upright = is_upright(face)
            if quarter == 0 and upright:
                return 0, face, roll
            candidates.append((quarter, face, roll, upright))
        if candidates:
            candidates.sort(key=lambda c: (not c[3], abs(c[2]), c[0]))
            quarter, face, roll, _ = candidates[0]
            return quarter, face, roll
    return None


def to_gray_u8(image: np.ndarray) -> np.ndarray:
    """[H,W,C] 浮点图转检测用灰度 uint8；透明区按中灰合成。"""
    channels = image.shape[-1]
    if channels == 1:
        gray = image[..., 0]
    elif channels == 2:
        alpha = image[..., 1]
        gray = image[..., 0] * alpha + 0.5 * (1.0 - alpha)
    else:
        gray = 0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]
        if channels == 4:
            alpha = image[..., 3]
            gray = gray * alpha + 0.5 * (1.0 - alpha)
    return np.round(np.clip(gray, 0.0, 1.0) * 255.0).astype(np.uint8)


def detect_landmarks(image: np.ndarray, select_mode: str) -> FaceLandmarks | None:
    """检测人脸关键点并映射回原图坐标系（横置/倒置人脸也能检出）。"""
    gray = to_gray_u8(image)
    detected = detect_oriented(gray, select_mode)
    if detected is None:
        return None
    quarter, face, _ = detected
    shape = (gray.shape[1], gray.shape[0]) if quarter % 2 else gray.shape
    points = [face.left_eye, face.right_eye, face.nose, face.center]
    for _ in range(quarter):
        points = [rotate_point_cw(p, shape) for p in points]
        shape = (shape[1], shape[0])
    eyes = sorted(points[:2], key=lambda p: p[0])
    return FaceLandmarks(
        area=face.area, center=points[3], left_eye=eyes[0], right_eye=eyes[1], nose=points[2]
    )


def border_average_color(image: np.ndarray) -> tuple[float, float, float]:
    """图像四边像素的平均颜色（RGB，0-1），用作纯色填充时的边框色。"""
    channels = image.shape[-1]
    if channels in (2, 4):
        alpha = image[..., -1:]
        colors = image[..., :-1] * alpha + 0.5 * (1.0 - alpha)
    elif channels == 1:
        colors = np.repeat(image, 3, axis=-1)
    else:
        colors = image
    border = np.concatenate(
        [colors[0].reshape(-1, 3), colors[-1].reshape(-1, 3), colors[:, 0], colors[:, -1]], axis=0
    )
    mean = border.mean(axis=0)
    return float(mean[0]), float(mean[1]), float(mean[2])


def warp_affine(
    image: np.ndarray,
    forward_matrix: np.ndarray,
    forward_offset: np.ndarray,
    out_height: int,
    out_width: int,
    *,
    fill_mode: str = "replicate",
    fill_color: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """按正向仿射变换 p_out = M·p_in + t 重采样 [H,W,C] 浮点图。

    RGBA 先预乘 alpha 再变换、变换后除回，避免透明区颜色渗入边缘。
    fill_mode="replicate" 用边缘像素填充画外区域；"constant" 用 fill_color
    不透明填充（灰度图取其亮度）。
    """
    channels = image.shape[-1]
    work = image
    if channels in (2, 4):
        alpha = image[..., -1:]
        work = np.concatenate([image[..., :-1] * alpha, alpha], axis=-1)

    inverse = np.linalg.inv(forward_matrix)
    swap = np.array([[0.0, 1.0], [1.0, 0.0]])
    matrix_yx = swap @ inverse @ swap
    offset_xy = -inverse @ forward_offset
    offset_yx = np.array([offset_xy[1], offset_xy[0]])

    if fill_mode == "constant":
        luminance = 0.299 * fill_color[0] + 0.587 * fill_color[1] + 0.114 * fill_color[2]
        if channels == 1:
            cvals = [luminance]
        elif channels == 2:
            cvals = [luminance, 1.0]
        elif channels == 3:
            cvals = list(fill_color)
        else:
            cvals = [*fill_color, 1.0]
        warped = np.stack(
            [
                ndimage.affine_transform(
                    work[..., c],
                    matrix_yx,
                    offset=offset_yx,
                    output_shape=(out_height, out_width),
                    order=3,
                    mode="constant",
                    cval=cvals[c],
                )
                for c in range(channels)
            ],
            axis=-1,
        )
    else:
        warped = np.stack(
            [
                ndimage.affine_transform(
                    work[..., c],
                    matrix_yx,
                    offset=offset_yx,
                    output_shape=(out_height, out_width),
                    order=3,
                    mode="nearest",
                )
                for c in range(channels)
            ],
            axis=-1,
        )

    if channels in (2, 4):
        alpha = np.clip(warped[..., -1:], 0.0, 1.0)
        colors = warped[..., :-1] / np.maximum(alpha, np.finfo(np.float32).tiny)
        colors = np.where(alpha > 0, colors, 0.0)
        warped = np.concatenate([np.clip(colors, 0.0, 1.0), alpha], axis=-1)
    return np.ascontiguousarray(np.clip(warped, 0.0, 1.0).astype(np.float32))
