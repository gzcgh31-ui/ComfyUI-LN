"""Shared detection / segmentation machinery for the LN detector nodes.

Behavior follows the ComfyUI-Impact-Pack / ComfyUI-Impact-Subpack design:
YOLO detectors produce Impact-style SEGS, SAM refines masks from SEGS, and
the custom types (BBOX_DETECTOR / SEGM_DETECTOR / SAM_MODEL / SEGS) match
Impact Pack so LN nodes and Impact nodes can be mixed in one workflow.
The implementation here is written for LN; only the public data contract
(SEG fields, detector methods, model folders) mirrors Impact's.
"""

from __future__ import annotations

import hashlib
import logging
import os
import urllib.request
from collections import namedtuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# Impact Pack's SEGS contract: ((height, width), [SEG, ...]).
SEG = namedtuple(
    "SEG",
    ["cropped_image", "cropped_mask", "confidence", "crop_region", "bbox", "label", "control_net_wrapper"],
    defaults=[None],
)

# ---------------------------------------------------------------------------
# Model folders and default downloads
# ---------------------------------------------------------------------------

YOLO_FOLDER_KEYS = ("ultralytics_bbox", "ultralytics_segm", "ultralytics")
SAM_FOLDER_KEY = "sams"

# Default weights fetched on first use when the folders are empty (same
# sources Impact Subpack / Impact Pack use for their defaults).
# (下载地址, sha256)：下载后校验，不匹配即丢弃报错，避免拿到损坏/被替换的文件。
YOLO_DEFAULT_DOWNLOADS = {
    "bbox/face_yolov8m.pt": (
        "https://huggingface.co/Bingsu/adetailer/resolve/main/face_yolov8m.pt",
        "717923c19b3f4bbf5250b728f1fa6b2cb72a33aed1d236ea9caf0e21ad943e5f",
    ),
    "bbox/hand_yolov8s.pt": (
        "https://huggingface.co/Bingsu/adetailer/resolve/main/hand_yolov8s.pt",
        "70b540063fbc385736d8258970744a4afbc4cbf7932134bae3b24cdadeadec06",
    ),
    "segm/person_yolov8m-seg.pt": (
        "https://huggingface.co/Bingsu/adetailer/resolve/main/person_yolov8m-seg.pt",
        "c8ab26f517173b1fe8342d336a09f443eb61cb08dcbfc78d53fff4c2547ae81e",
    ),
}
SAM_DEFAULT_NAME = "sam_vit_b_01ec64.pth"
SAM_DEFAULT_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
SAM_DEFAULT_SHA256 = "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912"

SAM2_CONFIG_TABLE = {
    "sam2.1_hiera_base_plus.pt": "configs/sam2.1/sam2.1_hiera_b+.yaml",
    "sam2.1_hiera_large.pt": "configs/sam2.1/sam2.1_hiera_l.yaml",
    "sam2.1_hiera_small.pt": "configs/sam2.1/sam2.1_hiera_s.yaml",
    "sam2.1_hiera_tiny.pt": "configs/sam2.1/sam2.1_hiera_t.yaml",
    "sam2_hiera_tiny.pt": "configs/sam2/sam2_hiera_t.yaml",
    "sam2_hiera_small.pt": "configs/sam2/sam2_hiera_s.yaml",
    "sam2_hiera_base_plus.pt": "configs/sam2/sam2_hiera_b+.yaml",
    "sam2_hiera_large.pt": "configs/sam2/sam2_hiera_l.yaml",
}

_paths_registered = False


def _folder_paths():
    import folder_paths

    return folder_paths


def register_model_paths() -> None:
    """Register ultralytics/sams model folders the way Impact does."""
    global _paths_registered
    if _paths_registered:
        return
    try:
        folder_paths = _folder_paths()
    except Exception:
        return
    try:
        models_dir = folder_paths.models_dir
        exts = folder_paths.supported_pt_extensions
        folder_paths.add_model_folder_path("ultralytics_bbox", os.path.join(models_dir, "ultralytics", "bbox"))
        folder_paths.add_model_folder_path("ultralytics_segm", os.path.join(models_dir, "ultralytics", "segm"))
        folder_paths.add_model_folder_path("ultralytics", os.path.join(models_dir, "ultralytics"))
        folder_paths.add_model_folder_path("sams", os.path.join(models_dir, "sams"))
        for key in (*YOLO_FOLDER_KEYS, SAM_FOLDER_KEY):
            if key in folder_paths.folder_names_and_paths:
                paths, current = folder_paths.folder_names_and_paths[key]
                folder_paths.folder_names_and_paths[key] = (paths, set(current) | set(exts))
        _paths_registered = True
    except Exception as exc:  # pragma: no cover - host dependent
        logging.warning(f"[ComfyUI-LN] 注册检测模型目录失败：{exc}")


def yolo_model_choices() -> list[str]:
    register_model_paths()
    folder_paths = _folder_paths()
    choices = ["bbox/" + name for name in folder_paths.get_filename_list("ultralytics_bbox")]
    choices += ["segm/" + name for name in folder_paths.get_filename_list("ultralytics_segm")]
    if not choices:
        choices = list(YOLO_DEFAULT_DOWNLOADS)
    return choices


def is_sam3(model_name: str) -> bool:
    return os.path.basename(model_name).lower().startswith("sam3")


def sam_model_choices() -> list[str]:
    register_model_paths()
    folder_paths = _folder_paths()
    models = [
        name
        for name in folder_paths.get_filename_list("sams")
        if "hq" not in name and name.endswith((".pt", ".pth", ".safetensors"))
    ]
    models += [name for name in folder_paths.get_filename_list("checkpoints") if is_sam3(name) and name not in models]
    try:
        import nodes as comfy_nodes

        if "ESAM_ModelLoader_Zho" in comfy_nodes.NODE_CLASS_MAPPINGS:
            models.append("ESAM")
    except Exception:
        pass
    if not models:
        models = [SAM_DEFAULT_NAME]
    return models


def _download_file(url: str, dest: str, label: str, sha256: str | None = None) -> str:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".tmp"
    print(f"[ComfyUI-LN] 正在下载{label}：{url}")
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, timeout=600) as response, open(tmp, "wb") as fh:
            total = int(response.headers.get("Content-Length") or 0)
            done = 0
            last_report = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if done - last_report >= 32 * 1024 * 1024:
                    last_report = done
                    if total:
                        print(f"[ComfyUI-LN] {label}下载中：{done // (1024 * 1024)}MB / {total // (1024 * 1024)}MB")
        if os.path.getsize(tmp) < 1024 * 1024:
            raise RuntimeError(f"下载的{label}文件太小，可能下载失败")
        if sha256 and digest.hexdigest() != sha256:
            raise RuntimeError(f"下载的{label}校验失败（sha256 不匹配），已丢弃；请重试或手动下载放到 {dest}")
        os.replace(tmp, dest)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    print(f"[ComfyUI-LN] {label}已下载到 {dest}")
    return dest


def resolve_yolo_model_path(model_name: str) -> str:
    register_model_paths()
    folder_paths = _folder_paths()
    path = folder_paths.get_full_path("ultralytics", model_name)
    if path is None and model_name.startswith("bbox/"):
        path = folder_paths.get_full_path("ultralytics_bbox", model_name[5:])
    elif path is None and model_name.startswith("segm/"):
        path = folder_paths.get_full_path("ultralytics_segm", model_name[5:])
    if path is not None:
        return path
    if model_name in YOLO_DEFAULT_DOWNLOADS:
        kind, filename = model_name.split("/", 1)
        dest = os.path.join(folder_paths.models_dir, "ultralytics", kind, filename)
        url, sha256 = YOLO_DEFAULT_DOWNLOADS[model_name]
        return _download_file(url, dest, f"YOLO 模型 {filename}", sha256)
    dirs = []
    for key in YOLO_FOLDER_KEYS:
        try:
            dirs.extend(folder_paths.get_folder_paths(key))
        except Exception:
            pass
    raise ValueError(
        f"[ComfyUI-LN] 找不到 YOLO 模型 '{model_name}'。请把模型文件放进以下目录之一：\n\t" + "\n\t".join(dirs)
    )


def resolve_sam_model_path(model_name: str) -> str:
    register_model_paths()
    folder_paths = _folder_paths()
    path = folder_paths.get_full_path("sams", model_name)
    if path is None and is_sam3(model_name):
        path = folder_paths.get_full_path("checkpoints", model_name)
    if path is not None:
        return path
    if model_name == SAM_DEFAULT_NAME:
        dest = os.path.join(folder_paths.models_dir, "sams", SAM_DEFAULT_NAME)
        return _download_file(SAM_DEFAULT_URL, dest, "SAM 模型 sam_vit_b（约 375MB）", SAM_DEFAULT_SHA256)
    dirs = []
    try:
        dirs.extend(folder_paths.get_folder_paths("sams"))
    except Exception:
        pass
    raise ValueError(f"[ComfyUI-LN] 找不到 SAM 模型 '{model_name}'。请把模型文件放进：\n\t" + "\n\t".join(dirs))


def model_file_signature(path: str) -> str:
    try:
        stat = os.stat(path)
        return f"{path}:{stat.st_mtime_ns}:{stat.st_size}"
    except OSError:
        return f"{path}:missing"


# ---------------------------------------------------------------------------
# Image / mask helpers
# ---------------------------------------------------------------------------


def tensor_to_pil(image: torch.Tensor) -> Image.Image:
    if image.ndim != 4:
        raise ValueError(f"期望 NHWC 图像张量，实际维度为 {image.ndim}")
    if image.shape[-1] not in (1, 3, 4):
        raise ValueError(f"期望 1、3 或 4 通道图像，实际通道数为 {image.shape[-1]}")
    array = np.clip(255.0 * image.detach().cpu().numpy()[0], 0, 255).astype(np.uint8)
    return Image.fromarray(array)


def image_to_u8(image: torch.Tensor) -> np.ndarray:
    array = np.clip(255.0 * image.detach().cpu().numpy()[0], 0, 255).astype(np.uint8)
    if array.ndim == 2:
        array = np.stack([array] * 3, axis=-1)
    elif array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    elif array.shape[-1] == 4:
        array = array[:, :, :3]
    return np.ascontiguousarray(array)


def dilate_mask_np(mask: np.ndarray, dilation: int) -> np.ndarray:
    """Square-kernel dilation/erosion matching Impact's dilate_mask.

    Impact uses a ones((|d|, |d|)) kernel, so the mask grows by roughly
    |d|/2 pixels per side. Negative values erode.
    """
    mask = np.asarray(mask)
    if mask.ndim == 3:
        mask = mask[0] if mask.shape[0] == 1 else mask.max(axis=0)
    mask = mask.astype(np.float32)
    if dilation == 0:
        return mask
    size = abs(int(dilation))
    try:
        import cv2

        kernel = np.ones((size, size), np.uint8)
        if dilation > 0:
            return cv2.dilate(mask, kernel, iterations=1).astype(np.float32)
        return cv2.erode(mask, kernel, iterations=1).astype(np.float32)
    except Exception:
        from scipy import ndimage

        footprint = np.ones((size, size), dtype=bool)
        # cv2 anchors an even kernel at (size//2, size//2); origin shifts
        # scipy's footprint the same way.
        origin = -(size // 2) + (size - 1) // 2 if size % 2 == 0 else 0
        # grey 形态学保留软遮罩灰度，与 cv2 路径结果一致（不要二值化）。
        if dilation > 0:
            out = ndimage.grey_dilation(mask, footprint=footprint, origin=origin)
        else:
            out = ndimage.grey_erosion(mask, footprint=footprint, origin=origin)
        return out.astype(np.float32)


def combine_masks_np(masks: list[np.ndarray]) -> torch.Tensor | None:
    if not masks:
        return None
    combined = np.asarray(masks[0]).astype(np.float32)
    for mask in masks[1:]:
        mask = np.asarray(mask).astype(np.float32)
        if mask.shape == combined.shape:
            combined = np.maximum(combined, mask)
    return torch.from_numpy(combined)


def normalize_region(limit: int, start: float, size: float) -> tuple[int, int]:
    if start < 0:
        new_end = min(limit, size)
        new_start = 0
    elif start + size > limit:
        new_start = max(0, limit - size)
        new_end = limit
    else:
        new_start = start
        new_end = min(limit, start + size)
    return int(new_start), int(new_end)


def make_crop_region(w: int, h: int, bbox, crop_factor: float) -> list[int]:
    x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    bbox_w = x2 - x1
    bbox_h = y2 - y1
    crop_w = bbox_w * crop_factor
    crop_h = bbox_h * crop_factor
    kernel_x = x1 + bbox_w / 2
    kernel_y = y1 + bbox_h / 2
    new_x1 = int(kernel_x - crop_w / 2)
    new_y1 = int(kernel_y - crop_h / 2)
    new_x1, new_x2 = normalize_region(w, new_x1, crop_w)
    new_y1, new_y2 = normalize_region(h, new_y1, crop_h)
    return [new_x1, new_y1, new_x2, new_y2]


def crop_image_tensor(image: torch.Tensor, crop_region) -> torch.Tensor:
    x1, y1, x2, y2 = (int(v) for v in crop_region[:4])
    return image[:, y1:y2, x1:x2, :]


def crop_mask_np(mask: np.ndarray, crop_region) -> np.ndarray:
    x1, y1, x2, y2 = (int(v) for v in crop_region[:4])
    return mask[y1:y2, x1:x2]


def center_of_bbox(bbox) -> tuple[float, float]:
    return bbox[0] + (bbox[2] - bbox[0]) / 2, bbox[1] + (bbox[3] - bbox[1]) / 2


# ---------------------------------------------------------------------------
# YOLO detectors (Impact Subpack behavior)
# ---------------------------------------------------------------------------


def load_yolo(model_path: str):
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "LN 检测节点需要 ultralytics 库：请在 ComfyUI 的 Python 环境中执行 pip install ultralytics，重启 ComfyUI 后再试"
        ) from exc
    # ultralytics sets CUBLAS_WORKSPACE_CONFIG when building a model; restore
    # the previous value so later cuBLAS calls keep a consistent workspace.
    workspace_config = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    try:
        return YOLO(model_path)
    finally:
        if workspace_config is None:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        else:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = workspace_config


def _predict_yolo(model, image: Image.Image, confidence: float, retina_masks: bool = False):
    threads = torch.get_num_threads()
    try:
        return model(image, conf=confidence, device="", verbose=False, retina_masks=retina_masks)
    finally:
        torch.set_num_threads(threads)


def _empty_results():
    return [], [], [], []


def inference_bbox(model, image: Image.Image, confidence: float = 0.3):
    """Returns (labels, bboxes, rectangle masks, confidences)."""
    pred = _predict_yolo(model, image, confidence)
    result = pred[0]
    bboxes = result.boxes.xyxy.cpu().numpy()
    if len(bboxes) == 0:
        return _empty_results()
    height, width = image.size[1], image.size[0]
    labels, boxes, masks, confs = [], [], [], []
    for i in range(len(bboxes)):
        x0, y0, x1, y1 = (float(v) for v in bboxes[i])
        mask = np.zeros((height, width), dtype=np.float32)
        mask[max(int(y0), 0) : min(int(y1) + 1, height), max(int(x0), 0) : min(int(x1) + 1, width)] = 1.0
        labels.append(result.names[int(result.boxes[i].cls.item())])
        boxes.append(bboxes[i])
        masks.append(mask)
        confs.append(float(result.boxes[i].conf.item()))
    return labels, boxes, masks, confs


def inference_segm(model, image: Image.Image, confidence: float = 0.3):
    """Returns (labels, bboxes, instance masks, confidences)."""
    # retina_masks=True 让 ultralytics 把遮罩按原图尺寸、letterbox 感知地还原，
    # 避免默认 letterbox 画布遮罩还要自己裁 padding（Impact 的裁剪公式会多裁一倍）。
    pred = _predict_yolo(model, image, confidence, retina_masks=True)
    result = pred[0]
    bboxes = result.boxes.xyxy.cpu().numpy()
    if len(bboxes) == 0:
        return _empty_results()
    if result.masks is None:
        raise ValueError("当前模型不是分割模型（没有输出分割遮罩）：请把分割模型（文件名带 -seg）放进 models/ultralytics/segm 文件夹")
    segms = result.masks.data.cpu().numpy()
    h_segms, w_segms = segms.shape[1], segms.shape[2]
    h_orig, w_orig = image.size[1], image.size[0]
    ratio_segms = h_segms / w_segms
    ratio_orig = h_orig / w_orig
    if ratio_segms == ratio_orig:
        h_gap = w_gap = 0
    elif ratio_segms > ratio_orig:
        # 每边 padding = (画布高 - 内容高) / 2；旧公式算的是总量却从两边各扣一次。
        h_gap = max(0, round((h_segms - w_segms * ratio_orig) / 2))
        w_gap = 0
    else:
        h_gap = 0
        w_gap = max(0, round((w_segms - h_segms / ratio_orig) / 2))
    labels, boxes, masks, confs = [], [], [], []
    for i in range(len(bboxes)):
        mask = torch.from_numpy(segms[i])
        mask = mask[h_gap : mask.shape[0] - h_gap, w_gap : mask.shape[1] - w_gap]
        scaled = F.interpolate(
            mask.unsqueeze(0).unsqueeze(0).float(), size=(h_orig, w_orig), mode="bilinear", align_corners=False
        )
        labels.append(result.names[int(result.boxes[i].cls.item())])
        boxes.append(bboxes[i])
        masks.append(scaled.squeeze().numpy().astype(np.float32))
        confs.append(float(result.boxes[i].conf.item()))
    return labels, boxes, masks, confs


def _build_segs(image, results, dilation, crop_factor, drop_size, detailer_hook):
    labels, boxes, masks, confs = results
    if dilation != 0:
        masks = [dilate_mask_np(mask, dilation) for mask in masks]
    h, w = int(image.shape[1]), int(image.shape[2])
    drop_size = max(int(drop_size), 1)
    items = []
    for bbox, mask, conf, label in zip(boxes, masks, confs, labels):
        x1, y1, x2, y2 = (float(v) for v in bbox[:4])
        if x2 - x1 > drop_size and y2 - y1 > drop_size:
            crop_region = make_crop_region(w, h, bbox, crop_factor)
            if detailer_hook is not None and hasattr(detailer_hook, "post_crop_region"):
                crop_region = detailer_hook.post_crop_region(w, h, bbox, crop_region)
            items.append(
                SEG(
                    crop_image_tensor(image, crop_region),
                    crop_mask_np(np.asarray(mask, dtype=np.float32), crop_region),
                    float(conf),
                    crop_region,
                    bbox,
                    label,
                    None,
                )
            )
    segs = ((h, w), items)
    if detailer_hook is not None and hasattr(detailer_hook, "post_detection"):
        segs = detailer_hook.post_detection(segs)
    return segs


class LNBBoxDetector:
    """YOLO bbox detector with the Impact BBOX_DETECTOR interface."""

    def __init__(self, model):
        self.bbox_model = model
        self.bbox_detector = self

    def detect(self, image, threshold, dilation, crop_factor, drop_size=1, detailer_hook=None):
        results = inference_bbox(self.bbox_model, tensor_to_pil(image), threshold)
        return _build_segs(image, results, dilation, crop_factor, drop_size, detailer_hook)

    def detect_combined(self, image, threshold, dilation):
        results = inference_bbox(self.bbox_model, tensor_to_pil(image), threshold)
        masks = results[2]
        if dilation != 0:
            masks = [dilate_mask_np(mask, dilation) for mask in masks]
        return combine_masks_np(masks)

    def setAux(self, x):  # Impact compatibility no-op
        pass


class LNSegmDetector:
    """YOLO segmentation detector with the Impact SEGM_DETECTOR interface."""

    def __init__(self, model, bbox_detector=None):
        self.bbox_model = model
        self.bbox_detector = bbox_detector if bbox_detector is not None else LNBBoxDetector(model)

    def detect(self, image, threshold, dilation, crop_factor, drop_size=1, detailer_hook=None):
        results = inference_segm(self.bbox_model, tensor_to_pil(image), threshold)
        return _build_segs(image, results, dilation, crop_factor, drop_size, detailer_hook)

    def detect_combined(self, image, threshold, dilation):
        results = inference_segm(self.bbox_model, tensor_to_pil(image), threshold)
        masks = results[2]
        if dilation != 0:
            masks = [dilate_mask_np(mask, dilation) for mask in masks]
        return combine_masks_np(masks)

    def setAux(self, x):
        pass


class LNNoSegmDetector:
    """Placeholder SEGM_DETECTOR for bbox-only models."""

    ln_no_segm = True

    def detect(self, image, threshold, dilation, crop_factor, drop_size=1, detailer_hook=None):
        return ((int(image.shape[1]), int(image.shape[2])), [])

    def detect_combined(self, image, threshold, dilation):
        return None

    def setAux(self, x):
        pass


def is_real_segm_detector(detector) -> bool:
    if detector is None or getattr(detector, "ln_no_segm", False):
        return False
    return callable(getattr(detector, "detect", None))


# ---------------------------------------------------------------------------
# SAM (Impact Pack behavior)
# ---------------------------------------------------------------------------


def sam_vit_kind(model_name: str) -> str:
    if "vit_h" in model_name:
        return "vit_h"
    if "vit_l" in model_name:
        return "vit_l"
    return "vit_b"


def _load_state_dict(path: str):
    try:
        import comfy.utils

        return comfy.utils.load_torch_file(path, safe_load=True)
    except ImportError:
        return torch.load(path, map_location="cpu", weights_only=True)


def build_mobile_sam():
    try:
        from kornia.contrib import TinyViT
        from segment_anything.modeling import (
            MaskDecoder,
            PromptEncoder,
            Sam,
            TwoWayTransformer,
        )
    except ImportError as exc:
        raise RuntimeError(
            "加载 MobileSAM 模型需要 kornia 和 segment-anything 库：请在 ComfyUI 的 Python 环境中执行 pip install kornia segment-anything 后重启"
        ) from exc
    return Sam(
        image_encoder=TinyViT.from_config("5m", img_size=1024, mobile_sam=True),
        prompt_encoder=PromptEncoder(
            embed_dim=256, image_embedding_size=(64, 64), input_image_size=(1024, 1024), mask_in_chans=16
        ),
        mask_decoder=MaskDecoder(
            num_multimask_outputs=3,
            transformer=TwoWayTransformer(depth=2, embedding_dim=256, mlp_dim=2048, num_heads=8),
            transformer_dim=256,
            iou_head_depth=3,
            iou_head_hidden_dim=256,
        ),
    )


def load_sam_model(model_kind: str, model_path: str):
    try:
        from segment_anything import sam_model_registry
    except ImportError as exc:
        raise RuntimeError(
            "LN SAM 节点需要 segment-anything 库：请在 ComfyUI 的 Python 环境中执行 pip install segment-anything，重启 ComfyUI 后再试"
        ) from exc
    state_dict = _load_state_dict(model_path)
    # A MobileSAM checkpoint is recognized by its TinyViT encoder keys.
    if "image_encoder.patch_embed.seq.0.c.weight" in state_dict:
        sam = build_mobile_sam()
    else:
        sam = sam_model_registry[model_kind]()
    sam.load_state_dict(state_dict)
    return sam


class SafeToGPU:
    def __init__(self, size: int):
        self.size = size

    def to_device(self, obj, device):
        try:
            from comfy import model_management

            if str(device) == "cpu":
                obj.to(device)
                return
            current = next(obj.parameters()).device if hasattr(obj, "parameters") else None
            if current is not None and str(current) != "cpu":
                return
            model_management.free_memory(self.size * 1.3, device)
            if model_management.get_free_memory(device) > self.size * 1.3:
                try:
                    obj.to(device)
                except Exception:
                    logging.warning(f"[ComfyUI-LN] 显存不足，模型未能移动到 {device}")
            else:
                logging.warning(f"[ComfyUI-LN] 显存不足，模型未能移动到 {device}")
        except ImportError:
            obj.to(device)


def sam_predict(predictor, points, plabs, bbox, threshold):
    point_coords = None if not points else np.array(points)
    point_labels = None if not plabs else np.array(plabs)
    box = np.array([bbox]) if bbox is not None else None
    cur_masks, scores, _ = predictor.predict(point_coords=point_coords, point_labels=point_labels, box=box)
    selected_masks = []
    max_score = 0
    max_mask = None
    for idx in range(len(scores)):
        if scores[idx] > max_score:
            max_score = scores[idx]
            max_mask = cur_masks[idx]
        if scores[idx] >= threshold:
            selected_masks.append(cur_masks[idx])
    if not selected_masks and max_mask is not None:
        selected_masks.append(max_mask)
    return selected_masks


def _torch_device():
    try:
        from comfy import model_management

        return model_management.get_torch_device()
    except ImportError:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class LNSamWrapper:
    def __init__(self, model, is_auto_mode: bool, safe_to_gpu=None):
        self.model = model
        self.is_auto_mode = is_auto_mode
        self.safe_to_gpu = safe_to_gpu

    def prepare_device(self):
        if self.is_auto_mode and self.safe_to_gpu is not None:
            self.safe_to_gpu.to_device(self.model, _torch_device())

    def release_device(self):
        if self.is_auto_mode:
            self.model.to(device="cpu")

    def predict(self, image, points, plabs, bbox, threshold):
        from segment_anything import SamPredictor

        predictor = SamPredictor(self.model)
        predictor.set_image(image, "RGB")
        return sam_predict(predictor, points, plabs, bbox, threshold)


class LNSam2Wrapper:
    def __init__(self, config, modelname, is_auto_mode: bool, safe_to_gpu=None, device_mode="AUTO"):
        self.config = config
        self.modelname = modelname
        self.image_predictor = None
        self.is_auto_mode = is_auto_mode
        self.safe_to_gpu = safe_to_gpu
        self.device_mode = device_mode

    def prepare_device(self):
        pass

    def _build(self):
        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as exc:
            raise RuntimeError(
                "使用 SAM2 模型需要 sam2 库：请在 ComfyUI 的 Python 环境中执行 pip install git+https://github.com/facebookresearch/sam2.git 后重启"
            ) from exc
        model = build_sam2(self.config, self.modelname, device="cpu")
        if self.device_mode == "Prefer GPU" and self.safe_to_gpu is not None:
            self.safe_to_gpu.to_device(model, _torch_device())
        return SAM2ImagePredictor(model)

    def release_device(self):
        if self.is_auto_mode and self.image_predictor is not None:
            self.image_predictor.model.to(device="cpu")

    def predict(self, image, points, plabs, bbox, threshold):
        if self.image_predictor is None:
            self.image_predictor = self._build()
        if self.is_auto_mode and self.safe_to_gpu is not None:
            self.safe_to_gpu.to_device(self.image_predictor.model, _torch_device())
        self.image_predictor.set_image(image)
        return sam_predict(self.image_predictor, points, plabs, bbox, threshold)


class LNSam3Wrapper:
    """SAM3 through ComfyUI's own implementation (no device mode)."""

    image_size = 1008

    def __init__(self, model):
        import inspect

        required_calls = {
            "forward_segment": ("point_inputs", "box_inputs"),
            "forward_video": ("images", "initial_masks", "pbar", "target_device", "target_dtype"),
        }
        sam3 = model.model.diffusion_model
        for name, arguments in required_calls.items():
            if not hasattr(sam3, name) or not set(arguments) <= set(inspect.signature(getattr(sam3, name)).parameters):
                raise RuntimeError("当前 ComfyUI 版本不支持 SAM3，需要 ComfyUI v0.21.0 或更高版本")
        self.model = model

    def prepare_device(self):
        from comfy import model_management

        model_management.load_model_gpu(self.model)

    def release_device(self):
        pass

    def predict(self, image, points, plabs, bbox, threshold):
        if not points and bbox is None:
            return []
        import comfy.utils

        device = _torch_device()
        dtype = self.model.model.get_dtype()
        height, width = image.shape[:2]
        scale = torch.tensor([self.image_size / width, self.image_size / height], device=device, dtype=dtype)
        frame = torch.from_numpy(np.ascontiguousarray(image)).movedim(-1, 0).unsqueeze(0).float() / 255
        frame = comfy.utils.common_upscale(frame, self.image_size, self.image_size, "bilinear", crop="disabled").to(
            device=device, dtype=dtype
        )
        point_inputs = None
        if points:
            point_inputs = {
                "point_coords": torch.tensor([points], device=device, dtype=dtype) * scale,
                "point_labels": torch.tensor([plabs], device=device, dtype=torch.int32),
            }
        box_inputs = None
        if bbox is not None:
            box_inputs = torch.tensor(bbox, device=device, dtype=dtype).view(1, 2, 2) * scale
        logits = self.model.model.diffusion_model.forward_segment(
            frame, point_inputs=point_inputs, box_inputs=box_inputs
        )
        mask = F.interpolate(logits.float(), size=(height, width), mode="bilinear", align_corners=False)[0, 0] > 0
        # SAM3 returns its best mask without a score, so threshold does not apply.
        return [mask.cpu().numpy()]


class LNEsamWrapper:
    def __init__(self, model, device):
        import nodes as comfy_nodes

        self.model = model
        self.func_inference = comfy_nodes.NODE_CLASS_MAPPINGS["Yoloworld_ESAM_Zho"]
        self.device = device

    def prepare_device(self):
        pass

    def release_device(self):
        pass

    def predict(self, image, points, plabs, bbox, threshold):
        device = "cpu" if self.device == "CPU" else "cuda"
        masks = self.func_inference.inference_sam_with_boxes(image=image, xyxy=[bbox], model=self.model, device=device)
        return [masks.squeeze(0)]


def sam_wrapper_of(sam):
    if isinstance(sam, (LNSamWrapper, LNSam2Wrapper, LNSam3Wrapper, LNEsamWrapper)):
        return sam
    wrapper = getattr(sam, "sam_wrapper", None)
    if wrapper is not None:
        return wrapper
    if callable(getattr(sam, "predict", None)) and callable(getattr(sam, "prepare_device", None)):
        return sam
    raise ValueError("连接的 SAM 模型无效：请使用 LN-SAM加载器（或 Impact Pack 的 SAMLoader）输出的 SAM 模型")


def gen_hints_from_mask_area(x, y, mask, threshold, use_negative):
    mask = np.asarray(mask)
    if mask.ndim == 3:
        mask = mask[0] if mask.shape[0] == 1 else mask.max(axis=0)
    points, plabs = [], []
    y_step = max(3, int(mask.shape[0] / 20))
    x_step = max(3, int(mask.shape[1] / 20))
    for i in range(0, mask.shape[0], y_step):
        for j in range(0, mask.shape[1], x_step):
            if mask[i][j] > threshold:
                points.append((x + j, y + i))
                plabs.append(1)
            elif use_negative and mask[i][j] == 0:
                points.append((x + j, y + i))
                plabs.append(0)
    return points, plabs


def gen_negative_hints(w, h, x1, y1, x2, y2):
    points, plabs = [], []
    y_step = max(3, int(h / 20))
    x_step = max(3, int(w / 20))
    for i in range(10, h - 10, y_step):
        for j in range(10, w - 10, x_step):
            if not (x1 - 10 <= j <= x2 + 10 and y1 - 10 <= i <= y2 + 10):
                points.append((j, i))
                plabs.append(0)
    return points, plabs


def generate_detection_hints(image_shape, seg, detection_hint, dilated_bbox, mask_hint_threshold, use_small_negative, mask_hint_use_negative):
    x1, y1, x2, y2 = dilated_bbox
    center = center_of_bbox(seg.bbox)
    points, plabs = [], []
    if detection_hint == "center-1":
        points, plabs = [center], [1]
    elif detection_hint == "horizontal-2":
        gap = (x2 - x1) / 3
        points, plabs = [(x1 + gap, center[1]), (x1 + gap * 2, center[1])], [1, 1]
    elif detection_hint == "vertical-2":
        gap = (y2 - y1) / 3
        points, plabs = [(center[0], y1 + gap), (center[0], y1 + gap * 2)], [1, 1]
    elif detection_hint == "rect-4":
        x_gap, y_gap = (x2 - x1) / 3, (y2 - y1) / 3
        points = [(x1 + x_gap, center[1]), (x1 + x_gap * 2, center[1]), (center[0], y1 + y_gap), (center[0], y1 + y_gap * 2)]
        plabs = [1, 1, 1, 1]
    elif detection_hint == "diamond-4":
        x_gap, y_gap = (x2 - x1) / 3, (y2 - y1) / 3
        points = [(x1 + x_gap, y1 + y_gap), (x1 + x_gap * 2, y1 + y_gap), (x1 + x_gap, y1 + y_gap * 2), (x1 + x_gap * 2, y1 + y_gap * 2)]
        plabs = [1, 1, 1, 1]
    elif detection_hint == "mask-point-bbox":
        points, plabs = [center], [1]
    elif detection_hint == "mask-area":
        points, plabs = gen_hints_from_mask_area(
            seg.crop_region[0], seg.crop_region[1], seg.cropped_mask, mask_hint_threshold, use_small_negative
        )
    if mask_hint_use_negative == "Outter":
        npoints, nplabs = gen_negative_hints(
            image_shape[1], image_shape[0], seg.crop_region[0], seg.crop_region[1], seg.crop_region[2], seg.crop_region[3]
        )
        points += npoints
        plabs += nplabs
    return points, plabs


def make_sam_mask(sam, segs, image, detection_hint, dilation, threshold, bbox_expansion, mask_hint_threshold, mask_hint_use_negative):
    """Combined SAM mask for SEGS, returned as a [1, H, W] float tensor."""
    sam_obj = sam_wrapper_of(sam)
    sam_obj.prepare_device()
    try:
        image_u8 = image_to_u8(image)
        use_small_negative = mask_hint_use_negative == "Small"
        seg_list = segs[1]
        total_masks = []
        if detection_hint == "mask-points":
            points, plabs = [], []
            for seg in seg_list:
                points.append(center_of_bbox(seg.bbox))
                if use_small_negative and seg.bbox[2] - seg.bbox[0] < 10:
                    plabs.append(0)
                else:
                    plabs.append(1)
            total_masks += sam_obj.predict(image_u8, points, plabs, None, threshold)
        else:
            for seg in seg_list:
                bbox = seg.bbox
                x1 = max(bbox[0] - bbox_expansion, 0)
                y1 = max(bbox[1] - bbox_expansion, 0)
                x2 = min(bbox[2] + bbox_expansion, image_u8.shape[1])
                y2 = min(bbox[3] + bbox_expansion, image_u8.shape[0])
                dilated_bbox = [x1, y1, x2, y2]
                points, plabs = generate_detection_hints(
                    image_u8.shape, seg, detection_hint, dilated_bbox, mask_hint_threshold, use_small_negative, mask_hint_use_negative
                )
                total_masks += sam_obj.predict(image_u8, points, plabs, dilated_bbox, threshold)
        mask = combine_masks_np([np.asarray(m).astype(np.float32) for m in total_masks])
    finally:
        sam_obj.release_device()
    if mask is None:
        mask = torch.zeros((image_u8.shape[0], image_u8.shape[1]), dtype=torch.float32)
    else:
        mask = torch.from_numpy(dilate_mask_np(mask.numpy(), dilation))
    return mask.unsqueeze(0)


# ---------------------------------------------------------------------------
# SEGS post-processing (Impact behavior)
# ---------------------------------------------------------------------------


def _mask_2d(mask) -> np.ndarray:
    array = mask.detach().cpu().numpy() if isinstance(mask, torch.Tensor) else np.asarray(mask)
    if array.ndim == 3:
        array = array[0] if array.shape[0] == 1 else array.max(axis=0)
    return array.astype(np.float32)


def segs_bitwise_and_mask(segs, mask):
    mask_np = _mask_2d(mask)
    mask_u8 = (np.clip(mask_np, 0, 1) * 255).astype(np.uint8)
    items = []
    for seg in segs[1]:
        cropped = (np.clip(_mask_2d(seg.cropped_mask), 0, 1) * 255).astype(np.uint8)
        x1, y1, x2, y2 = (int(v) for v in seg.crop_region[:4])
        region = mask_u8[y1:y2, x1:x2]
        new_mask = np.bitwise_and(cropped, region).astype(np.float32) / 255.0
        items.append(SEG(seg.cropped_image, new_mask, seg.confidence, seg.crop_region, seg.bbox, seg.label, None))
    return segs[0], items


def dilate_segs(segs, factor):
    if factor == 0:
        return segs
    items = [
        SEG(
            seg.cropped_image,
            dilate_mask_np(_mask_2d(seg.cropped_mask), factor),
            seg.confidence,
            seg.crop_region,
            seg.bbox,
            seg.label,
            seg.control_net_wrapper,
        )
        for seg in segs[1]
    ]
    return segs[0], items


def segs_to_combined_mask(segs) -> torch.Tensor:
    h, w = int(segs[0][0]), int(segs[0][1])
    mask = np.zeros((h, w), dtype=np.uint8)
    for seg in segs[1]:
        cropped = (np.clip(_mask_2d(seg.cropped_mask), 0, 1) * 255).astype(np.uint8)
        x1, y1, x2, y2 = (int(v) for v in seg.crop_region[:4])
        mask[y1:y2, x1:x2] |= cropped
    return torch.from_numpy(mask.astype(np.float32) / 255.0).unsqueeze(0)


def segs_to_mask_batch(segs) -> torch.Tensor:
    h, w = int(segs[0][0]), int(segs[0][1])
    if not segs[1]:
        return torch.zeros((0, h, w), dtype=torch.float32)
    masks = []
    for seg in segs[1]:
        full = np.zeros((h, w), dtype=np.float32)
        x1, y1, x2, y2 = (int(v) for v in seg.crop_region[:4])
        full[y1:y2, x1:x2] = np.maximum(full[y1:y2, x1:x2], _mask_2d(seg.cropped_mask))
        masks.append(full)
    return torch.from_numpy(np.stack(masks)).float()


def segs_to_mask_list(segs) -> list[torch.Tensor]:
    """每个 SEG 一张全图尺寸遮罩 [1,H,W]，组成列表（下游逐个处理用）。"""
    batch = segs_to_mask_batch(segs)
    return [batch[i : i + 1] for i in range(batch.shape[0])]
