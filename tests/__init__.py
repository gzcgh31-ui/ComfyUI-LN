"""测试期引导。

ComfyUI 的节点模块在导入阶段就会 `from comfy_api.latest import io`，有些还会
导入 `comfy.utils`。单元测试不应该依赖正在运行的 ComfyUI，于是这里分成两层：

1. **优先使用真实实现**：在 `COMFYUI_PATH` 环境变量、仓库同级目录以及本机
   ComfyUI 安装目录中寻找 ComfyUI 根目录，找到就把真实的 `comfy_api` /
   `comfy.utils` 装进 `sys.modules`——此时 schema 自省类测试也会运行。
2. **没有 ComfyUI 时退回占位实现**：只保证节点模块能被导入、`execute` 能被直接
   调用；依赖真实 schema 自省（`define_schema().inputs[0].id` 之类）的测试会
   自行跳过，见 `skip_if_stubbed`。

无论哪种情况，单独运行某个测试文件或整个 `tests` 目录都得到一致结果。
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys
from types import ModuleType
from typing import Any
import unittest

import torch


# 常见的 ComfyUI 安装位置；命中的第一个会被加入 sys.path
_CANDIDATE_ROOTS = (
    "D:/Comfy-Desktop/ComfyUI-Installs/ComfyUi-1/ComfyUI",
    "C:/ComfyUI",
    "C:/ComfyUI_windows_portable/ComfyUI",
)

_state: dict[str, Any] = {"real": False, "installed": False}


class _StubMeta(type):
    """占位基类的元类：属性访问、实例化、被继承都不报错。"""

    def __getattr__(cls, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return _Stub


class _Stub(metaclass=_StubMeta):
    """通用占位类，可当作基类（io.ComfyNode）使用。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __call__(self, *args: Any, **kwargs: Any) -> "_Stub":
        return _Stub()

    def __getattr__(self, name: str) -> "_Stub":
        return _Stub()


class _NodeOutput:
    """io.NodeOutput 的最小实现：只保留位置参数，便于按端口顺序取结果。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args = args
        self.ui = kwargs.get("ui")
        self.expand = kwargs.get("expand")

    def __getitem__(self, index: int) -> Any:
        return self.args[index]


class _StubIo(ModuleType):
    """io 命名空间：已知名字返回可用的占位实现，其余返回 _Stub。"""

    def __getattr__(self, name: str) -> Any:
        if name == "ComfyNode":
            return _Stub
        if name == "NodeOutput":
            return _NodeOutput
        return _Stub


def _make_module(name: str) -> ModuleType:
    module = ModuleType(name)
    sys.modules[name] = module
    return module


def _common_upscale_stub(samples, width, height, upscale_method=None, crop=None):
    """comfy.utils.common_upscale 的测试替代：双线性缩放到目标尺寸。"""
    return torch.nn.functional.interpolate(
        samples,
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )


def _candidate_roots() -> list[Path]:
    roots: list[Path] = []
    env = os.environ.get("COMFYUI_PATH")
    if env:
        roots.append(Path(env))
    workspace = Path(__file__).resolve().parents[1]
    roots.extend([workspace.parent, *workspace.parents])
    roots.extend(Path(candidate) for candidate in _CANDIDATE_ROOTS)
    return roots


def _find_comfyui_root() -> Path | None:
    for root in _candidate_roots():
        if (root / "comfy_api" / "latest").is_dir():
            return root
    return None


def _install_real() -> bool:
    """尝试装载真实的 ComfyUI 模块，失败则什么都不做。"""
    root = _find_comfyui_root()
    if root is None:
        return False
    if str(root) not in sys.path:
        sys.path.append(str(root))
    try:
        importlib.import_module("comfy_api.latest")
        importlib.import_module("comfy.utils")
    except Exception:
        return False
    return True


def install() -> None:
    """准备 ComfyUI 依赖，可重复调用。"""
    if _state["installed"]:
        return
    _state["installed"] = True
    if _install_real():
        _state["real"] = True
        return

    comfy_api = _make_module("comfy_api")
    latest = _make_module("comfy_api.latest")
    latest.io = _StubIo("comfy_api.latest.io")

    class _StubImageSaveHelper:
        """ui.ImageSaveHelper 的占位实现：只返回文件描述，不落盘。"""

        @staticmethod
        def save_images(images, filename_prefix="ComfyUI", folder_type=None, cls=None, compress_level=4):
            return [
                {
                    "filename": f"{filename_prefix}_{index:05}_.png",
                    "subfolder": "",
                    "type": "temp",
                }
                for index in range(len(images))
            ]

    ui_module = _make_module("comfy_api.latest.ui")
    ui_module.ImageSaveHelper = _StubImageSaveHelper
    latest.ui = ui_module
    comfy_api.latest = latest

    comfy = sys.modules.get("comfy")
    if comfy is None:
        comfy = _make_module("comfy")
    utils = _make_module("comfy.utils")
    utils.common_upscale = _common_upscale_stub
    comfy.utils = utils


def using_real_comfy() -> bool:
    """当前是否装载了真实的 ComfyUI 模块。"""
    install()
    return bool(_state["real"])


def skip_if_stubbed(case: unittest.TestCase, reason: str = "需要真实 comfy_api 才能自省 schema") -> None:
    """占位模式下跳过依赖真实 ComfyUI schema 的测试。"""
    if not using_real_comfy():
        case.skipTest(reason)
