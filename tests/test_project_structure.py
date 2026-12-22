import ast
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ProjectStructureTests(unittest.TestCase):
    def test_nodes_are_organized_in_package(self):
        self.assertTrue((ROOT / "nodes" / "__init__.py").is_file())
        self.assertTrue((ROOT / "nodes" / "gpt_image.py").is_file())
        self.assertTrue((ROOT / "nodes" / "image_compare.py").is_file())
        self.assertTrue((ROOT / "nodes" / "image_title.py").is_file())
        self.assertTrue((ROOT / "nodes" / "mask_area_condition.py").is_file())
        self.assertTrue((ROOT / "nodes" / "mask_bounding_box.py").is_file())
        self.assertTrue((ROOT / "nodes" / "mask_crop.py").is_file())
        self.assertTrue((ROOT / "nodes" / "random_seed.py").is_file())
        self.assertTrue((ROOT / "nodes" / "remove_solid_color_background.py").is_file())
        self.assertTrue((ROOT / "nodes" / "stitcher.py").is_file())
        self.assertTrue((ROOT / "nodes" / "stitcher_bounding_box.py").is_file())
        self.assertFalse((ROOT / "nodes.py").exists())
        self.assertFalse((ROOT / "image_compare.py").exists())

    def test_examples_directory_is_placeholder_only(self):
        examples = ROOT / "examples"
        self.assertTrue(examples.is_dir())
        self.assertEqual({path.name for path in examples.iterdir()}, {".gitkeep"})

    def test_image_compare_node_is_registered(self):
        entrypoint = (ROOT / "__init__.py").read_text(encoding="utf-8")
        node_package = (ROOT / "nodes" / "__init__.py").read_text(encoding="utf-8")
        self.assertIn("from .nodes import NODE_CLASSES", entrypoint)
        self.assertIn("return list(NODE_CLASSES)", entrypoint)
        self.assertIn("from .gpt_image import LNGPTImage2", node_package)
        self.assertIn("from .image_compare import LNImageCompare", node_package)
        self.assertIn("from .image_title import LNImageTitle", node_package)
        self.assertIn("from .mask_area_condition import LNMaskAreaCondition", node_package)
        self.assertIn("from .mask_bounding_box import LNMaskBoundingBox", node_package)
        self.assertIn("from .mask_crop import LNMaskCrop", node_package)
        self.assertIn("from .random_seed import LNRandomSeed", node_package)
        self.assertIn(
            "from .remove_solid_color_background import LNRemoveSolidColorBackground",
            node_package,
        )
        self.assertIn("from .stitcher_bounding_box import LNStitcherBoundingBox", node_package)
        self.assertIn("from .stitcher import LNStitcher", node_package)
        self.assertIn("LNGPTImage2,", node_package)
        self.assertIn("LNImageCompare,", node_package)
        self.assertIn("LNImageTitle,", node_package)
        self.assertIn("LNMaskAreaCondition,", node_package)
        self.assertIn("LNMaskBoundingBox,", node_package)
        self.assertIn("LNMaskCrop,", node_package)
        self.assertIn("LNRandomSeed,", node_package)
        self.assertIn("LNRemoveSolidColorBackground,", node_package)
        self.assertIn("LNStitcher,", node_package)
        self.assertIn("LNStitcherBoundingBox,", node_package)
        self.assertIn('WEB_DIRECTORY = "./web"', entrypoint)

    def test_all_imported_node_classes_are_registered(self):
        # 回归：v3.8.0 五个新节点只 import 未加入 NODE_CLASSES，用户端只看到浮点数。
        tree = ast.parse((ROOT / "nodes" / "__init__.py").read_text(encoding="utf-8"))
        imported = set()
        registered = set()
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                imported.update(alias.name for alias in node.names)
            if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "NODE_CLASSES":
                registered.update(elt.id for elt in node.value.elts if isinstance(elt, ast.Name))
        self.assertEqual(imported, registered)

    def test_remove_solid_color_background_schema_is_localized(self):
        source = (ROOT / "nodes" / "remove_solid_color_background.py").read_text(
            encoding="utf-8"
        )
        tree = ast.parse(source)
        self.assertTrue(
            any(
                isinstance(node, ast.ClassDef)
                and node.name == "LNRemoveSolidColorBackground"
                for node in tree.body
            )
        )
        self.assertIn('node_id="LNRemoveSolidColorBackground"', source)
        self.assertIn('display_name="移除纯色背景 LN"', source)
        self.assertIn('category="LN/图像"', source)
        for label in ("图像", "颜色阈值", "边缘采样密度", "移除扩展", "模糊半径"):
            self.assertIn(f'display_name="{label}"', source)
        self.assertIn('io.Image.Output("IMAGE", display_name="透明背景图像")', source)
        self.assertIn('display_name="前景遮罩"', source)
        self.assertIn("白色代表保留的前景", source)

    def test_image_compare_schema_is_localized(self):
        source = (ROOT / "nodes" / "image_compare.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        self.assertTrue(
            any(
                isinstance(node, ast.ClassDef) and node.name == "LNImageCompare"
                for node in tree.body
            )
        )
        self.assertIn('node_id="LNImageCompare"', source)
        self.assertIn('display_name="图像对比 LN"', source)
        self.assertIn('category="LN/图像"', source)
        self.assertIn('display_name="图像 A"', source)
        self.assertIn('display_name="图像 B"', source)
        self.assertIn('"a_images"', source)
        self.assertIn('"b_images"', source)
        self.assertNotIn("ui.PreviewImage", source)

    def test_image_title_schema_is_localized(self):
        source = (ROOT / "nodes" / "image_title.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        self.assertTrue(
            any(
                isinstance(node, ast.ClassDef) and node.name == "LNImageTitle"
                for node in tree.body
            )
        )
        self.assertIn('node_id="LNImageTitle"', source)
        self.assertIn('display_name="图片标题 LN"', source)
        self.assertIn('category="LN/文本"', source)
        for label in (
            "图片",
            "独立标题（每行一个）",
            "标题位置",
            "标题底色",
            "底色透明度",
            "标题色条高度",
            "标题字号",
            "标题间距",
            "标题颜色",
            "标题对齐",
            "图像尺寸",
        ):
            self.assertIn(f'display_name="{label}"', source)
        self.assertIn("options=LNTitlePosition", source)
        self.assertIn("options=LNTitleAlign", source)
        self.assertIn("options=LNOutputSize", source)
        self.assertIn('io.Image.Output("IMAGE", display_name="图片")', source)
        self.assertIn('extra_dict={"suffix": "%"}', source)

    def test_combo_inputs_document_options_in_tooltips(self):
        # 下拉选项说明放在各输入自己的悬浮提示（tooltip）里，
        # 不再堆在节点说明中：每个 Combo 输入必须带非空 tooltip，
        # 且节点源码不得再出现「下拉说明」段落。
        import ast

        def _is_nonempty_string(node):
            if isinstance(node, ast.Constant):
                return isinstance(node.value, str) and bool(node.value.strip())
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
                return _is_nonempty_string(node.left) and _is_nonempty_string(node.right)
            return False

        for path in sorted((ROOT / "nodes").glob("*.py")):
            source = path.read_text(encoding="utf-8")
            self.assertNotIn("下拉说明", source, path.name)
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                if (
                    isinstance(func, ast.Attribute)
                    and func.attr == "Input"
                    and isinstance(func.value, ast.Attribute)
                    and func.value.attr == "Combo"
                ):
                    tooltips = [kw.value for kw in node.keywords if kw.arg == "tooltip"]
                    self.assertTrue(
                        tooltips and _is_nonempty_string(tooltips[0]),
                        f"{path.name}: Combo 输入缺少 tooltip 说明",
                    )

    def test_image_concat_frontend_moves_autogrow_slots_first(self):
        source = (ROOT / "web" / "image_concat.js").read_text(encoding="utf-8")
        self.assertIn('name: "ComfyUI-LN.ImageConcat"', source)
        self.assertIn("moveAutogrowSlotsToFront", source)
        self.assertIn("target_slot = index", source)

    def test_frontend_uses_safe_dom_construction(self):
        source = (ROOT / "web" / "image_compare.js").read_text(encoding="utf-8")
        self.assertIn('name: "ComfyUI-LN.ImageCompare"', source)
        self.assertIn("左右拖动以对比两张图像", source)
        self.assertIn(".ln-image-compare__status[hidden]", source)
        self.assertIn("output?.a_images", source)
        self.assertIn("output?.b_images", source)
        self.assertNotIn("output?.images", source)
        self.assertIn("originalOnExecuted?.apply(this, arguments)", source)
        self.assertNotIn("nodeType.prototype.onResize", source)
        self.assertIn("hideOnZoom: false", source)
        self.assertIn("margin: 4", source)
        self.assertIn("width: 1px", source)
        self.assertIn("divider.hidden = true", source)
        self.assertIn("divider.hidden = false", source)
        self.assertIn(".ln-image-compare__divider[hidden]", source)
        self.assertIn("const width = root.clientWidth", source)
        self.assertIn("const clamped = Math.min(Math.max(position, 0), 100)", source)
        self.assertIn("const edge = Math.round((clamped / 100) * width)", source)
        # 图 A 必须用 clip-path 裁剪而非改容器宽度：ComfyUI 全局样式给 img 设了
        # max-width:100%，旧做法会让图 A 随分割线缩小（已在真实浏览器复现）。
        self.assertIn("reveal.style.clipPath = `inset(0 ${100 - clamped}% 0 0)`", source)
        self.assertIn("max-width: none", source)
        self.assertNotIn("reveal.style.width", source)
        self.assertNotIn("imageA.style.width", source)
        self.assertIn("divider.style.left = `${dividerLeft}px`", source)
        self.assertIn("new ResizeObserver(updatePosition)", source)
        self.assertIn("resizeObserver?.observe(root)", source)
        self.assertIn("resizeObserver?.disconnect()", source)
        divider_style = source.split(".ln-image-compare__divider {", 1)[1].split("}", 1)[0]
        self.assertNotIn("transform:", divider_style)
        self.assertNotIn("box-shadow:", divider_style)
        self.assertNotIn("divider.style.left = `${position}%`", source)
        self.assertNotIn("root.style.width", source)
        self.assertNotIn("root.style.height", source)
        self.assertIn("const canvas = app.canvas?.canvas", source)
        self.assertIn('canvas.dispatchEvent(new WheelEvent("wheel"', source)
        self.assertNotIn("processMouseWheel", source)
        self.assertIn('root.addEventListener("wheel", forwardWheelToCanvas', source)
        self.assertIn('root.removeEventListener("wheel", forwardWheelToCanvas, true)', source)
        self.assertIn("cursor: crosshair", source)
        self.assertNotIn("cursor: ew-resize", source)
        self.assertNotIn("selectOn:", source)
        self.assertNotIn("stopWidgetClick", source)
        self.assertIn("function syncWidgetWidth(widget, node)", source)
        self.assertIn("widget.width = width", source)
        self.assertIn("onDraw(widget)", source)
        self.assertIn("syncWidgetWidth(widget, widget.node)", source)
        self.assertIn("afterResize(node)", source)
        self.assertIn("syncWidgetWidth(this, node)", source)
        self.assertIn("widget.node?.lnImageCompare?.updatePosition()", source)
        self.assertIn("node?.lnImageCompare?.updatePosition()", source)
        self.assertIn("syncWidgetWidth(comparisonWidget, this)", source)
        self.assertNotIn("onExecutionStart", source)
        self.assertNotIn("生成中…", source)
        self.assertNotIn("ln-image-compare__handle", source)
        self.assertNotIn("连接两张图像并运行工作流后", source)
        self.assertNotIn("innerHTML", source)

    def test_gpt_image_schema_is_generic_and_localized(self):
        source = (ROOT / "nodes" / "gpt_image.py").read_text(encoding="utf-8")
        self.assertIn('node_id="LNGPTImage2"', source)
        self.assertIn('category="LN/API"', source)
        self.assertNotIn("EasyCLIProxyAPI", source)
        self.assertNotIn("is_api_node=True", source)
        self.assertNotIn("io.DynamicCombo.Input", source)
        for label in ("尺寸", "背景", "质量"):
            self.assertIn(f'display_name="{label}"', source)
        self.assertIn('options=["自动", "不透明", "透明"]', source)
        self.assertIn('options=list(QUALITY_TO_API)', source)
        self.assertNotIn("io.Mask.Output", source)

    def test_gpt_image_controls_follow_selected_model(self):
        source = (ROOT / "web" / "gpt_image_controls.js").read_text(encoding="utf-8")
        self.assertIn('name: "ComfyUI-LN.GPTImageControls"', source)
        self.assertIn("GPT_IMAGE_2_SIZES", source)
        self.assertIn("GPT_IMAGE_2_BACKGROUNDS", source)
        self.assertIn("GPT_IMAGE_25_BACKGROUNDS", source)
        self.assertIn("GPT_IMAGE_2_QUALITIES", source)
        self.assertIn("GPT_IMAGE_25_QUALITIES", source)
        self.assertIn("widget.hidden = !visible", source)
        self.assertIn('const showCustomSize = size.value === "自定义"', source)
        self.assertIn("removeLegacyMaskOutput", source)
        self.assertIn("node.removeOutput(index)", source)
        self.assertIn("afterConfigureGraph", source)

    def test_gpt_image_node_has_custom_style(self):
        source = (ROOT / "web" / "node_style.js").read_text(encoding="utf-8")
        self.assertIn('const GPT_IMAGE_NODE_ID = "LNGPTImage2"', source)
        self.assertIn("BRANDED_NODE_IDS", source)
        self.assertIn('"LNImageCompare"', source)
        self.assertIn('"LNRandomSeed"', source)
        self.assertIn('"LNRemoveSolidColorBackground"', source)
        self.assertIn('const SHORT_PACKAGE_BADGE_NAME = "LN"', source)
        self.assertNotIn("PACKAGE_BADGE_NAME = \"ComfyUI-LN\"", source)
        self.assertIn('name: "ComfyUI-LN.NodeStyle"', source)
        self.assertIn('node.color = "#28506f"', source)
        # 标题「中文名 + 紧跟 LN 徽章」：画布 onDrawTitle 画徽章、
        # drawBadges 抑制原生来源 LN、Vue 注入 span 并隐藏 core LN
        self.assertIn("stripLnTitleSuffix(node)", source)
        self.assertIn("removeOwnGoldBadge(node)", source)
        self.assertIn("installCanvasTitleBadge(node)", source)
        self.assertIn("drawLnTitleBadge(this, ctx)", source)
        self.assertIn("processVueNodeRoot", source)
        self.assertIn("ln-title-badge", source)

    def test_random_seed_reproduces_rgthree_contract(self):
        backend = (ROOT / "nodes" / "random_seed.py").read_text(encoding="utf-8")
        frontend = (ROOT / "web" / "random_seed.js").read_text(encoding="utf-8")

        tree = ast.parse(backend)
        self.assertTrue(
            any(
                isinstance(node, ast.ClassDef) and node.name == "LNRandomSeed"
                for node in tree.body
            )
        )
        self.assertIn('node_id="LNRandomSeed"', backend)
        self.assertIn('display_name="随机种 LN"', backend)
        self.assertIn('category="LN/工具"', backend)
        self.assertIn("MAX_SEED = 1125899906842624", backend)
        self.assertIn("SPECIAL_SEEDS = frozenset((-1, -2, -3))", backend)
        self.assertIn("control_after_generate=False", backend)
        self.assertIn('io.Int.Output("SEED", display_name="随机种")', backend)

        self.assertIn('name: "ComfyUI-LN.RandomSeed"', frontend)
        self.assertIn('const SPECIAL_SEED_RANDOM = -1', frontend)
        self.assertIn('const SPECIAL_SEED_INCREMENT = -2', frontend)
        self.assertIn('const SPECIAL_SEED_DECREMENT = -3', frontend)
        self.assertIn('"🎲 每次随机"', frontend)
        self.assertIn('"🎲 新建固定随机种"', frontend)
        self.assertIn("seedWidget.beforeQueued", frontend)
        self.assertIn("node.onSerialize", frontend)
        self.assertIn("seedWidget.serializeValue", frontend)
        self.assertIn("seedInput.linkId != null", frontend)
        self.assertIn("nodeCreated(node)", frontend)
        self.assertIn("loadedGraphNode(node)", frontend)
        self.assertIn("growNodeToWidgets(this);", frontend)
        self.assertIn("widget.options.serialize = false", frontend)
        self.assertNotIn("api.queuePrompt =", frontend)

        notice = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
        self.assertIn("Copyright (c) 2023 Regis Gaughan, III (rgthree)", notice)
        self.assertIn("MIT License", notice)

    def test_text_files_use_github_format(self):
        paths = [
            ROOT / "nodes" / "__init__.py",
            ROOT / "nodes" / "gpt_image.py",
            ROOT / "nodes" / "image_compare.py",
            ROOT / "nodes" / "image_title.py",
            ROOT / "nodes" / "mask_bounding_box.py",
            ROOT / "nodes" / "mask_crop.py",
            ROOT / "nodes" / "random_seed.py",
            ROOT / "nodes" / "remove_solid_color_background.py",
            ROOT / "nodes" / "stitcher.py",
            ROOT / "nodes" / "text_adder.py",
            ROOT / "tests" / "test_mask_crop.py",
            ROOT / "tests" / "test_stitcher.py",
            ROOT / "tests" / "test_text_adder.py",
            ROOT / "_download_fonts.py",
            ROOT / "fonts" / "README.md",
            ROOT / "web" / "image_compare.js",
            ROOT / "web" / "node_style.js",
            ROOT / "web" / "gpt_image_controls.js",
            ROOT / "web" / "random_seed.js",
            ROOT / "THIRD_PARTY_NOTICES.md",
        ]
        for path in paths:
            data = path.read_bytes()
            self.assertFalse(data.startswith(b"\xef\xbb\xbf"), path)
            self.assertNotIn(b"\r\n", data, path)
            self.assertTrue(data.endswith(b"\n"), path)


if __name__ == "__main__":
    unittest.main()
