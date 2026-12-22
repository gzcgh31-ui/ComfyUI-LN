"""模型下拉悬停预览后端测试：三类查找、同名冲突、kind 校验、路径穿越、列表缓存。"""

from __future__ import annotations

import importlib
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tests as _tests

_tests.install()

PACKAGE = "ln_nodes_model_preview_tests"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(ROOT / "nodes")]
    sys.modules[PACKAGE] = package

model_preview = importlib.import_module(f"{PACKAGE}.model_preview")


class FakeFolderPaths:
    """folder_paths 的最小替身：三类目录，get_full_path 按目录拼接
    （不做穿越过滤，与真实 folder_paths 一样把防护留给调用方）。"""

    def __init__(self, dirs):
        self.dirs = {kind: str(path) for kind, path in dirs.items()}
        self.list_calls = 0

    def get_folder_paths(self, folder_name):
        return [self.dirs[folder_name]]

    def get_full_path(self, folder_name, filename):
        path = os.path.join(self.dirs[folder_name], filename)
        return path if os.path.isfile(path) else None

    def get_filename_list(self, folder_name):
        self.list_calls += 1
        base = self.dirs[folder_name]
        names = []
        for dirpath, _dirs, files in os.walk(base):
            for filename in files:
                if filename.endswith(".safetensors"):
                    names.append(os.path.relpath(os.path.join(dirpath, filename), base))
        return sorted(names)


class ModelPreviewTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dirs = {}
        for kind in model_preview.KINDS:
            path = Path(self.tmp.name) / kind
            path.mkdir(parents=True)
            self.dirs[kind] = path
        (self.dirs["loras"] / "style").mkdir()
        self.fake = FakeFolderPaths(self.dirs)
        model_preview._list_cache.update({"at": 0.0, "names": None})

    def touch(self, kind, relative):
        path = self.dirs[kind] / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
        return str(path)

    def find(self, name, kind="auto"):
        return model_preview.find_preview_path(name, kind, self.fake)

    def test_preview_suffix_wins_over_plain(self):
        self.touch("loras", "style/a.safetensors")
        self.touch("loras", "style/a.png")
        expected = self.touch("loras", "style/a.preview.jpg")
        self.assertEqual(self.find("style/a.safetensors", "loras"), expected)

    def test_plain_same_name_and_gif(self):
        self.touch("loras", "b.safetensors")
        expected = self.touch("loras", "b.gif")
        self.assertEqual(self.find("b.safetensors"), expected)

    def test_fullname_variant(self):
        self.touch("loras", "c.safetensors")
        expected = self.touch("loras", "c.safetensors.preview.png")
        self.assertEqual(self.find("c.safetensors"), expected)

    def test_checkpoint_and_diffusion_kinds(self):
        self.touch("checkpoints", "base.safetensors")
        ckpt = self.touch("checkpoints", "base.png")
        self.assertEqual(self.find("base.safetensors", "checkpoints"), ckpt)
        self.touch("diffusion_models", "unet.safetensors")
        unet = self.touch("diffusion_models", "unet.preview.webp")
        self.assertEqual(self.find("unet.safetensors", "diffusion_models"), unet)
        # 指定类别时不串到别的类别
        self.assertIsNone(self.find("base.safetensors", "loras"))

    def test_same_name_conflict_auto_priority(self):
        # 同名文件三类都有：auto 按 loras > checkpoints > diffusion_models
        # 取第一个有预览图的
        for kind in model_preview.KINDS:
            self.touch(kind, "dup.safetensors")
        ckpt = self.touch("checkpoints", "dup.png")
        self.touch("diffusion_models", "dup.png")
        self.assertEqual(self.find("dup.safetensors", "auto"), ckpt)
        lora = self.touch("loras", "dup.jpg")
        self.assertEqual(self.find("dup.safetensors", "auto"), lora)
        # 明确指定类别则只看该类别
        self.assertEqual(
            self.find("dup.safetensors", "diffusion_models"),
            str(self.dirs["diffusion_models"] / "dup.png"),
        )

    def test_illegal_kind_rejected(self):
        self.touch("loras", "b.safetensors")
        self.touch("loras", "b.png")
        for kind in ("vae", "clip", "../loras", "", None):
            self.assertIsNone(self.find("b.safetensors", kind))

    def test_no_preview_returns_none(self):
        self.touch("checkpoints", "d.safetensors")
        self.assertIsNone(self.find("d.safetensors", "checkpoints"))
        self.assertIsNone(self.find("d.safetensors", "auto"))

    def test_missing_or_illegal_name(self):
        self.assertIsNone(self.find(""))
        self.assertIsNone(self.find(None))
        self.assertIsNone(self.find("不存在.safetensors"))

    def test_path_traversal_rejected(self):
        outside = Path(self.tmp.name) / "secret.safetensors"
        outside.write_bytes(b"x")
        (Path(self.tmp.name) / "secret.png").write_bytes(b"x")
        for kind in (*model_preview.KINDS, "auto"):
            self.assertIsNone(self.find("../secret.safetensors", kind))

    def test_list_grouped_and_cache(self):
        self.touch("loras", "style/a.safetensors")
        self.touch("loras", "b.safetensors")
        self.touch("loras", "b.png")
        self.touch("checkpoints", "base.safetensors")
        self.touch("diffusion_models", "unet.safetensors")
        grouped = model_preview.list_model_names(self.fake, now=1000.0)
        self.assertEqual(
            grouped["loras"], ["b.safetensors", os.path.join("style", "a.safetensors")]
        )
        self.assertEqual(grouped["checkpoints"], ["base.safetensors"])
        self.assertEqual(grouped["diffusion_models"], ["unet.safetensors"])
        calls = self.fake.list_calls
        again = model_preview.list_model_names(self.fake, now=1010.0)
        self.assertEqual(again, grouped)
        self.assertEqual(self.fake.list_calls, calls)  # 30 秒内走缓存
        model_preview.list_model_names(self.fake, now=1040.0)
        self.assertGreater(self.fake.list_calls, calls)  # 过期重扫

    def test_register_routes_idempotent_without_server(self):
        # 测试环境没有 ComfyUI 服务端：注册应静默跳过且可重复调用
        model_preview.register_routes()
        model_preview.register_routes()


if __name__ == "__main__":
    unittest.main()
