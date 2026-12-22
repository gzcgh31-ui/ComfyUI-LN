"""模型下拉悬停预览的服务端接口（LoRA / Checkpoint / 扩散模型）。

前端 web/model_hover_preview.js 在任意模型下拉列表里悬停时调用这里：
- GET /ln/model_preview_list：三类模型相对路径按类别分组的 JSON 对象
  {"loras": [...], "checkpoints": [...], "diffusion_models": [...]}，
  前端据此判断下拉项是不是模型文件、属于哪个类别。
- GET /ln/model_preview?kind=<类别>&name=<相对路径>：返回与该模型同目录、
  同名的预览图，找不到返回 404。kind 只允许 loras / checkpoints /
  diffusion_models / auto；auto 按 loras > checkpoints > diffusion_models
  顺序取第一个有预览图的（同名文件跨类别冲突时用，前端拿不到下拉所在
  节点类型，只能这样兜底）。

行为参考 ComfyUI-LoRA-Preview（MIT）的同名图查找，路由改走 LN 的 /ln/ 前缀，
并补了路径穿越防护与列表缓存。注册失败静默跳过，不拖垮插件加载。
"""

from __future__ import annotations

import logging
import os
import time

# 支持的 folder_paths 类别（均为 ComfyUI 标准类别；UNETLoader 用
# diffusion_models）。顺序即 kind=auto 时的查找优先级。
KINDS = ("loras", "checkpoints", "diffusion_models")

# 预览图后缀，按优先级排列：先 .preview. 变体，再同名图，最后带完整文件名的变体。
# 每个候选都是拼在「去掉扩展名的模型路径」或「完整模型路径」后面。
_STEM_SUFFIXES = (
    ".preview.png",
    ".preview.jpg",
    ".preview.jpeg",
    ".preview.webp",
    ".preview.gif",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".gif",
)
_FULLNAME_SUFFIXES = (
    ".preview.png",
    ".preview.jpg",
    ".preview.jpeg",
    ".preview.webp",
    ".preview.gif",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".gif",
)

_LIST_CACHE_TTL = 30.0
_list_cache: dict = {"at": 0.0, "names": None}


def _is_within(directory: str, path: str) -> bool:
    directory = os.path.abspath(directory)
    path = os.path.abspath(path)
    try:
        return os.path.commonpath((directory, path)) == directory
    except ValueError:
        return False


def _load_folder_paths(folder_paths_module):
    if folder_paths_module is not None:
        return folder_paths_module
    try:
        import folder_paths

        return folder_paths
    except Exception:
        return None


def _find_in_kind(name, kind, folder_paths_module):
    """在单个类别目录内按相对路径找同目录同名预览图，找不到/非法返回 None。

    解析结果（含预览图本身）一旦落到该类别目录之外一律拒绝，
    防 ../ 穿越与符号链接逃逸。
    """
    try:
        full_path = folder_paths_module.get_full_path(kind, name)
        model_dirs = folder_paths_module.get_folder_paths(kind)
    except Exception:
        return None
    if not full_path or not model_dirs:
        return None
    if not any(_is_within(d, full_path) for d in model_dirs):
        return None

    stem = os.path.splitext(full_path)[0]
    candidates = [stem + suffix for suffix in _STEM_SUFFIXES]
    candidates += [full_path + suffix for suffix in _FULLNAME_SUFFIXES]
    for candidate in candidates:
        if os.path.isfile(candidate) and any(
            _is_within(d, candidate) for d in model_dirs
        ):
            return candidate
    return None


def find_preview_path(name, kind="auto", folder_paths_module=None):
    """按相对路径找同目录同名预览图，找不到/非法返回 None。

    kind 必须是 KINDS 之一或 "auto"（按 KINDS 顺序取第一个有预览图的，
    处理同名文件跨类别冲突）；其余 kind 一律拒绝。
    """
    if not name or not isinstance(name, str):
        return None
    if kind != "auto" and kind not in KINDS:
        return None
    folder_paths_module = _load_folder_paths(folder_paths_module)
    if folder_paths_module is None:
        return None
    kinds = KINDS if kind == "auto" else (kind,)
    for one_kind in kinds:
        path = _find_in_kind(name, one_kind, folder_paths_module)
        if path is not None:
            return path
    return None


def list_model_names(folder_paths_module=None, now=None):
    """三类模型相对路径按类别分组，30 秒缓存，避免每次开下拉全扫目录。"""
    if now is None:
        now = time.monotonic()
    if _list_cache["names"] is not None and now - _list_cache["at"] < _LIST_CACHE_TTL:
        return {kind: list(names) for kind, names in _list_cache["names"].items()}
    folder_paths_module = _load_folder_paths(folder_paths_module)
    if folder_paths_module is None:
        return {kind: [] for kind in KINDS}
    grouped = {}
    for kind in KINDS:
        try:
            grouped[kind] = list(folder_paths_module.get_filename_list(kind))
        except Exception:
            grouped[kind] = []
    _list_cache["at"] = now
    _list_cache["names"] = grouped
    return {kind: list(names) for kind, names in grouped.items()}


_routes_registered = False


def register_routes():
    """注册 /ln/model_preview* 路由；无 ComfyUI 服务端时静默跳过，幂等。"""
    global _routes_registered
    if _routes_registered:
        return
    try:
        from aiohttp import web
        from server import PromptServer
    except Exception:
        return
    try:
        routes = PromptServer.instance.routes

        @routes.get("/ln/model_preview_list")
        async def model_preview_list(request):
            return web.json_response(list_model_names())

        @routes.get("/ln/model_preview")
        async def model_preview(request):
            name = request.rel_url.query.get("name", "")
            kind = request.rel_url.query.get("kind", "auto")
            path = find_preview_path(name, kind)
            if path is None:
                return web.Response(status=404)
            return web.FileResponse(
                path, headers={"Cache-Control": "private, max-age=3600"}
            )
    except Exception:
        logging.exception("[ComfyUI-LN] 模型悬停预览路由注册失败，功能关闭")
        return
    _routes_registered = True


try:
    register_routes()
except Exception:
    pass
