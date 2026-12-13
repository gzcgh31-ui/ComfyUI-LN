"""LN-桥接预览的共享状态与工具。

行为参考 Impact Pack 的 PreviewBridge（遮罩编辑器集成、预览图注册、
恢复遮罩、空遮罩阻断），代码为 LN 自行实现，不依赖 Impact Pack。
服务端路由统一使用 /ln/ 前缀。
"""

from __future__ import annotations

import logging
import os
import uuid

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

# pb_id -> (文件路径, 前端文件描述)
preview_bridge_image_id_map: dict = {}
# unique_id -> 上次执行的缓存元组（图像版与 Latent 版结构不同，见 preview_bridge.py）
preview_bridge_cache: dict = {}
# unique_id -> 上次非空遮罩（restore_mask 用）
preview_bridge_last_mask_cache: dict = {}

LANCZOS = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS


def is_execution_model_version_supported() -> bool:
    try:
        import comfy_execution  # noqa: F401

        return True
    except Exception:
        return False


def set_previewbridge_image(node_id, file, item):
    """登记一张预览图，返回带节点 id 的唯一 pb_id，并缓存其遮罩。"""
    pb_id = f"${node_id}-{uuid.uuid4().hex}"
    preview_bridge_image_id_map[pb_id] = (file, item)
    mask = get_previewbridge_mask(pb_id)
    if mask is not None:
        preview_bridge_last_mask_cache[node_id] = mask
    return pb_id


def get_previewbridge_mask(pb_id):
    """从登记的预览图 alpha 通道读回遮罩（alpha 反转为遮罩），无 alpha 返回 None。"""
    registered = preview_bridge_image_id_map.get(pb_id)
    if registered is None or not os.path.isfile(registered[0]):
        return None
    with Image.open(registered[0]) as image:
        image = ImageOps.exif_transpose(image)
        if "A" not in image.getbands():
            return None
        alpha = np.array(image.getchannel("A")).astype(np.float32) / 255.0
    return (1.0 - torch.from_numpy(alpha)).unsqueeze(0)


# ---- 图像/遮罩工具（自实现） ----

def empty_pil_tensor(width=64, height=64):
    return torch.zeros((1, height, width, 3), dtype=torch.float32)


def _check_image(image):
    if image.ndim != 4 or image.shape[-1] not in (1, 3, 4):
        raise ValueError(f"期望 [B,H,W,C] 图像张量（C 为 1/3/4），实际形状 {tuple(image.shape)}")


def tensor_convert_rgba(image):
    """把 1/3 通道图像转成 RGBA（补不透明 alpha），4 通道原样复制。"""
    _check_image(image)
    channels = image.shape[-1]
    if channels == 4:
        return image.clone()
    if channels == 3:
        alpha = torch.ones((*image.shape[:-1], 1), dtype=image.dtype, device=image.device)
        return torch.cat((image, alpha), dim=-1)
    return image.repeat(1, 1, 1, 4).clone()


def tensor_putalpha(image, mask):
    """把 [B,H,W,1] 遮罩写入 RGBA 图像的 alpha 通道（原地）。"""
    _check_image(image)
    image[..., -1] = mask[..., 0]


def resize_mask(mask, size):
    """把遮罩双线性缩放到 (H, W)，输入 [H,W]/[B,H,W]，输出 [B,H,W]。"""
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    resized = F.interpolate(
        mask.unsqueeze(1).to(torch.float32), size=size, mode="bilinear", align_corners=False
    )
    return resized.squeeze(1)


def tensor_to_pil(image):
    """[1,H,W,C] 张量转 PIL 图。"""
    _check_image(image)
    array = np.clip(255.0 * image.detach().cpu().numpy().squeeze(0), 0, 255).astype(np.uint8)
    return Image.fromarray(array)


def pil_to_tensor(image):
    """PIL 图转 [H,W,C] 0-1 张量（不带批次维，与 Impact to_tensor 一致）。"""
    return torch.from_numpy(np.array(image).astype(np.float32) / 255.0)


def apply_mask_alpha_to_pil(pil_image, mask):
    """把 [B,H,W] 遮罩作为 alpha 写入 PIL 图，返回 RGBA 图。"""
    rgba = pil_image.convert("RGBA")
    alpha = Image.fromarray(
        np.clip(255.0 * mask.detach().cpu().numpy().squeeze(0), 0, 255).astype(np.uint8)
    )
    rgba.putalpha(alpha)
    return rgba


# ---- 服务端路由（/ln/ 前缀） ----

_routes_registered = False


def register_routes():
    """注册桥接预览的 HTTP 路由与 prompt 缓存清理；无 ComfyUI 服务端时静默跳过。"""
    global _routes_registered
    if _routes_registered:
        return
    try:
        import folder_paths
        from aiohttp import web
        from server import PromptServer
    except Exception:
        return
    _routes_registered = True
    routes = PromptServer.instance.routes

    @routes.get("/ln/validate/pb_id_image")
    async def validate_pb_id_image(request):
        pb_id = request.rel_url.query.get("id")
        registered = preview_bridge_image_id_map.get(pb_id) if pb_id else None
        if registered is not None and os.path.isfile(registered[0]):
            return web.Response(status=200)
        return web.Response(status=400)

    @routes.get("/ln/set/pb_id_image")
    async def set_pb_id_image(request):
        try:
            query = request.rel_url.query
            if "filename" not in query:
                return web.Response(status=400)
            node_id = query["node_id"]
            filename, output_dir = folder_paths.annotated_filepath(query["filename"])
            path_type = query["type"]
            subfolder = query["subfolder"]
            if filename == "" or filename[0] == "/" or ".." in filename:
                return web.Response(status=400)
            if output_dir is None:
                if path_type == "input":
                    output_dir = folder_paths.get_input_directory()
                elif path_type == "output":
                    output_dir = folder_paths.get_output_directory()
                else:
                    output_dir = folder_paths.get_temp_directory()
            output_dir = os.path.abspath(output_dir)
            file = os.path.abspath(os.path.join(output_dir, subfolder, filename))
            if os.path.commonpath((output_dir, file)) != output_dir:
                return web.Response(status=400)
            item = {"filename": filename, "type": path_type, "subfolder": subfolder}
            pb_id = set_previewbridge_image(node_id, file, item)
            return web.Response(status=200, text=pb_id)
        except Exception:
            logging.exception("[ComfyUI-LN] 桥接预览图片登记失败")

        return web.Response(status=400)

    @routes.get("/ln/get/pb_id_image")
    async def get_pb_id_image(request):
        pb_id = request.rel_url.query.get("id")
        registered = preview_bridge_image_id_map.get(pb_id) if pb_id else None
        if registered is not None:
            return web.json_response(registered[1])
        return web.Response(status=400)

    @routes.get("/ln/view/pb_alpha_preview")
    async def view_pb_alpha_preview(request):
        from io import BytesIO

        from .preview_bridge import LNPreviewBridge

        query = request.rel_url.query
        try:
            picture = LNPreviewBridge.alpha_preview(
                query["node_id"], query["alpha_as_mask"] == "true", int(query.get("index", 0))
            )
        except (KeyError, ValueError):
            return web.Response(status=400)
        if picture is None:
            return web.Response(status=404)
        data = BytesIO()
        Image.fromarray(
            np.clip(255.0 * picture[0].cpu().numpy(), 0, 255).astype(np.uint8)
        ).save(data, "PNG", compress_level=1)
        return web.Response(
            body=data.getvalue(),
            content_type="image/png",
            headers={"Cache-Control": "no-store"},
        )

    @routes.get("/ln/view/pb_id_image")
    async def view_pb_id_image(request):
        pb_id = request.rel_url.query.get("id")
        registered = preview_bridge_image_id_map.get(pb_id) if pb_id else None
        if registered is not None and os.path.isfile(registered[0]):
            filename = os.path.basename(registered[0])
            return web.FileResponse(
                registered[0], headers={"Content-Disposition": f'filename="{filename}"'}
            )
        return web.Response(status=400)

    def gc_preview_bridge_cache(json_data):
        if "prompt" not in json_data:
            return json_data
        prompt_keys = json_data["prompt"].keys()
        for cache in (preview_bridge_cache, preview_bridge_last_mask_cache):
            for key in list(cache.keys()):
                if key not in prompt_keys:
                    del cache[key]
        return json_data

    PromptServer.instance.add_on_prompt_handler(gc_preview_bridge_cache)
