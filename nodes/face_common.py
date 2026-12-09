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
    box: tuple[float, float, float, float] | None = None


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
                box=(float(rect.left()), float(rect.top()), float(rect.right()), float(rect.bottom())),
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


def _refine_landmarks(gray_u8: np.ndarray, face: FaceLandmarks) -> FaceLandmarks:
    """在人脸局部放大图上重检关键点，提高定位精度。

    dlib 关键点精度受检测框影响：把人脸区域裁出并放大到约 384px 后
    重新检测+定位，再映射回原坐标，能明显减小关键点抖动。任何失败
    （裁剪区检不出脸、结果异常）都原样返回首次结果，绝不让精修
    把已检出的脸弄丢。
    """
    try:
        height, width = gray_u8.shape
        if face.box is not None:
            box_w = max(face.box[2] - face.box[0], 1.0)
            box_h = max(face.box[3] - face.box[1], 1.0)
        else:
            box_w = box_h = max(math.sqrt(max(face.area, 1.0)), 1.0)
        side = max(box_w, box_h)
        crop_size = side * 2.2
        cx, cy = face.center
        x0 = int(max(0, round(cx - crop_size / 2.0)))
        y0 = int(max(0, round(cy - crop_size / 2.0)))
        x1 = int(min(width, round(cx + crop_size / 2.0)))
        y1 = int(min(height, round(cy + crop_size / 2.0)))
        if x1 - x0 < 32 or y1 - y0 < 32:
            return face
        crop = gray_u8[y0:y1, x0:x1]
        scale = 1.0
        target = 384
        longest = max(crop.shape)
        if longest < target:
            scale = target / float(longest)
            crop = np.clip(
                ndimage.zoom(crop.astype(np.float32), scale, order=1), 0.0, 255.0
            ).astype(np.uint8)
        faces = run_detector(np.ascontiguousarray(crop), 0)
        if not faces:
            return face
        expect = ((cx - x0) * scale, (cy - y0) * scale)
        refined = min(
            faces,
            key=lambda f: (f.center[0] - expect[0]) ** 2 + (f.center[1] - expect[1]) ** 2,
        )

        def back(point: tuple[float, float]) -> tuple[float, float]:
            return (x0 + point[0] / scale, y0 + point[1] / scale)

        eyes = sorted([back(refined.left_eye), back(refined.right_eye)], key=lambda p: p[0])
        center = back(refined.center)
        eye_distance_new = math.dist(eyes[0], eyes[1])
        eye_distance_old = math.dist(face.left_eye, face.right_eye)
        if eye_distance_old < 1.0 or not (0.6 <= eye_distance_new / eye_distance_old <= 1.67):
            return face
        if math.dist(center, face.center) > side * 0.6:
            return face
        box = None
        if refined.box is not None:
            box = (
                x0 + refined.box[0] / scale,
                y0 + refined.box[1] / scale,
                x0 + refined.box[2] / scale,
                y0 + refined.box[3] / scale,
            )
        return FaceLandmarks(
            area=refined.area / (scale * scale),
            center=center,
            left_eye=eyes[0],
            right_eye=eyes[1],
            nose=back(refined.nose),
            box=box,
        )
    except Exception:  # noqa: BLE001 - 精修失败时回退到首次检测结果
        return face


def detect_oriented(
    gray_u8: np.ndarray, select_mode: str
) -> tuple[int, FaceLandmarks, float] | None:
    """四方向搜索人脸朝向，返回 (逆时针旋转次数, 旋转后坐标系关键点, 眼线倾角)。

    先查 0°：正立即采用（绝大多数照片在此命中，省三次检测）；
    否则比较 90°/180°/270°，正立优先、倾角绝对值最小、转角最小。
    四个方向都检不出时再放大一倍重试（小脸）。
    选定人脸后做一次局部放大精修，提高关键点精度。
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
                face = _refine_landmarks(np.ascontiguousarray(oriented), face)
                return 0, face, roll_degrees(face)
            candidates.append((quarter, face, roll, upright))
        if candidates:
            candidates.sort(key=lambda c: (not c[3], abs(c[2]), c[0]))
            quarter, face, _, _ = candidates[0]
            oriented = np.rot90(gray_u8, quarter) if quarter else gray_u8
            face = _refine_landmarks(np.ascontiguousarray(oriented), face)
            return quarter, face, roll_degrees(face)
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


def _halve(image: np.ndarray, fill_mode: str, cvals: list[float]) -> np.ndarray:
    """2x2 区域平均把图像缩小一半（抗锯齿预缩小的一步）。

    奇数尺寸先补边到偶数：replicate 补边缘像素，constant 补填充色，
    与后续变换的画外填充方式保持一致。
    """
    height, width = image.shape[:2]
    pad_h, pad_w = height % 2, width % 2
    if pad_h or pad_w:
        if fill_mode == "constant":
            padded = np.empty((height + pad_h, width + pad_w, image.shape[-1]), dtype=image.dtype)
            for c, value in enumerate(cvals):
                padded[..., c] = value
            padded[:height, :width] = image
            image = padded
        else:
            image = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    h2, w2 = image.shape[0] // 2, image.shape[1] // 2
    return np.ascontiguousarray(
        image.reshape(h2, 2, w2, 2, image.shape[-1]).mean(axis=(1, 3)).astype(np.float32)
    )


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

    抗锯齿：点采样在缩小时会产生锯齿，因此先把源图按 2x2 区域平均
    预缩小到接近输出尺度，再在 2-4 倍超采样网格上变换并区域平均
    缩回，使每个输出像素都是其覆盖区域的平均值。
    """
    channels = image.shape[-1]
    work = image
    if channels in (2, 4):
        alpha = image[..., -1:]
        work = np.concatenate([image[..., :-1] * alpha, alpha], axis=-1)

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
    else:
        cvals = [0.0] * channels

    matrix = np.asarray(forward_matrix, dtype=np.float64)
    offset = np.asarray(forward_offset, dtype=np.float64)
    scale = float(np.linalg.svd(matrix, compute_uv=False).min())
    if scale < 1e-9:
        raise ValueError("仿射变换矩阵退化（缩放为 0），无法重采样")

    # 预缩小：p = 2p' + 0.5（2x2 块中心），同步修正矩阵与平移
    while scale < 0.3 and min(work.shape[:2]) >= 4:
        work = _halve(work, fill_mode, cvals)
        offset = offset + matrix @ np.array([0.5, 0.5])
        matrix = 2.0 * matrix
        scale *= 2.0

    supersample = 1
    if scale < 1.6:
        supersample = int(min(4, max(2, math.ceil(1.6 / scale))))
    while supersample > 1 and (out_height * supersample) * (out_width * supersample) > 33_554_432:
        supersample -= 1

    if scale * supersample < 1.0:
        sigma = 0.5 * math.sqrt(1.0 / (scale * supersample) ** 2 - 1.0)
        blurred = np.empty_like(work)
        for c in range(channels):
            if fill_mode == "constant":
                blurred[..., c] = ndimage.gaussian_filter(
                    work[..., c], sigma, mode="constant", cval=cvals[c]
                )
            else:
                blurred[..., c] = ndimage.gaussian_filter(work[..., c], sigma, mode="nearest")
        work = blurred

    big_matrix = supersample * matrix
    big_offset = supersample * offset + (supersample - 1) / 2.0
    inverse = np.linalg.inv(big_matrix)
    swap = np.array([[0.0, 1.0], [1.0, 0.0]])
    matrix_yx = swap @ inverse @ swap
    offset_xy = -inverse @ big_offset
    offset_yx = np.array([offset_xy[1], offset_xy[0]])
    big_height, big_width = out_height * supersample, out_width * supersample

    warped_big = np.empty((big_height, big_width, channels), dtype=np.float32)
    for c in range(channels):
        if fill_mode == "constant":
            warped_big[..., c] = ndimage.affine_transform(
                work[..., c],
                matrix_yx,
                offset=offset_yx,
                output_shape=(big_height, big_width),
                order=3,
                mode="constant",
                cval=cvals[c],
            )
        else:
            warped_big[..., c] = ndimage.affine_transform(
                work[..., c],
                matrix_yx,
                offset=offset_yx,
                output_shape=(big_height, big_width),
                order=3,
                mode="nearest",
            )
    if supersample > 1:
        warped = warped_big.reshape(out_height, supersample, out_width, supersample, channels).mean(
            axis=(1, 3)
        )
    else:
        warped = warped_big

    if channels in (2, 4):
        alpha = np.clip(warped[..., -1:], 0.0, 1.0)
        colors = warped[..., :-1] / np.maximum(alpha, np.finfo(np.float32).tiny)
        colors = np.where(alpha > 0, colors, 0.0)
        warped = np.concatenate([np.clip(colors, 0.0, 1.0), alpha], axis=-1)
    return np.ascontiguousarray(np.clip(warped, 0.0, 1.0).astype(np.float32))
