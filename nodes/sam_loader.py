"""LN-SAM加载器: SAM model loader (Impact Pack SAMLoader behavior)."""

from __future__ import annotations

import logging
import os

from comfy_api.latest import io

from .detect_common import (
    SAM2_CONFIG_TABLE,
    LNEsamWrapper,
    LNSam2Wrapper,
    LNSam3Wrapper,
    LNSamWrapper,
    SafeToGPU,
    is_sam3,
    load_sam_model,
    model_file_signature,
    resolve_sam_model_path,
    sam_model_choices,
    sam_vit_kind,
)

SamModelType = io.Custom("SAM_MODEL")


class LNSamLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LNSamLoader",
            display_name="LN-SAM加载器",
            category="LN/检测分割",
            description=(
                "加载 SAM（Segment Anything）模型（与 Impact Pack 的 SAMLoader 相同用法）："
                "模型放在 ComfyUI/models/sams。支持 SAM1（vit_b/vit_l/vit_h 按文件名识别）、MobileSAM、"
                "SAM2/SAM2.1（需要 sam2 库）和 SAM3（文件名以 sam3 开头，需要新版 ComfyUI）。"
                "输出与 Impact Pack 的 SAM_MODEL 类型一致，可接 Impact 的 SAMDetector 等节点。"
                "文件夹为空时首次运行会自动下载 sam_vit_b（约 375MB）。"
            ),
            search_aliases=["SAM加载器", "SAMLoader", "Segment Anything"],
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=sam_model_choices(),
                    display_name="模型",
                    tooltip="SAM 模型文件，放在 ComfyUI/models/sams：文件名含 vit_h 为 vit_h、含 vit_l 为 vit_l、其余按 vit_b 加载；MobileSAM 权重按内容自动识别；sam2 开头的 8 个官方文件名按 SAM2 加载；文件名以 sam3 开头的按 SAM3 加载（也可放在 models/checkpoints）。放入新模型后重启 ComfyUI 刷新列表。",
                ),
                io.Combo.Input(
                    "device_mode",
                    options=["AUTO", "Prefer GPU", "CPU"],
                    default="AUTO",
                    display_name="设备模式",
                    tooltip="AUTO：检测时才临时把模型放进显存，用完释放，适合显存紧张时；Prefer GPU：尽量常驻 GPU，速度快但占显存；CPU：只用 CPU，慢但不占显存。SAM3 由 ComfyUI 自己管理设备，此选项对它不生效。",
                ),
            ],
            outputs=[
                SamModelType.Output("sam_model", display_name="SAM模型"),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, model_name: str, device_mode: str = "AUTO") -> str:
        if model_name == "ESAM":
            return f"ESAM:{device_mode}"
        try:
            return model_file_signature(resolve_sam_model_path(model_name)) + f":{device_mode}"
        except Exception:
            return f"{model_name}:{device_mode}"

    @classmethod
    def execute(cls, model_name: str, device_mode: str = "AUTO"):
        if model_name == "ESAM":
            return io.NodeOutput(cls._load_esam(device_mode))
        if is_sam3(model_name):
            return io.NodeOutput(cls._load_sam3(model_name))
        model_path = resolve_sam_model_path(model_name)
        # 权重文件多为 fp16，载入后按 fp32 运行，显存需求约为文件大小 2 倍。
        safe_to = SafeToGPU(os.path.getsize(model_path) * 2)
        is_auto_mode = device_mode == "AUTO"
        if model_name in SAM2_CONFIG_TABLE:
            wrapper = LNSam2Wrapper(
                config=SAM2_CONFIG_TABLE[model_name],
                modelname=model_path,
                is_auto_mode=is_auto_mode,
                safe_to_gpu=safe_to,
                device_mode=device_mode,
            )
            logging.info(f"[ComfyUI-LN] 已加载 SAM2 模型：{model_path}（设备模式：{device_mode}）")
            return io.NodeOutput(wrapper)
        sam = load_sam_model(sam_vit_kind(model_name), model_path)
        if device_mode == "Prefer GPU":
            from .detect_common import _torch_device

            safe_to.to_device(sam, _torch_device())
        wrapper = LNSamWrapper(sam, is_auto_mode=is_auto_mode, safe_to_gpu=safe_to)
        # Impact contract: SAM_MODEL is the model object carrying its wrapper.
        sam.sam_wrapper = wrapper
        logging.info(f"[ComfyUI-LN] 已加载 SAM 模型：{model_path}（设备模式：{device_mode}）")
        return io.NodeOutput(sam)

    @classmethod
    def _load_esam(cls, device_mode: str):
        try:
            import nodes as comfy_nodes
        except ImportError as exc:
            raise RuntimeError("ESAM 需要 ComfyUI-YoloWorld-EfficientSAM 插件") from exc
        if "ESAM_ModelLoader_Zho" not in comfy_nodes.NODE_CLASS_MAPPINGS:
            raise RuntimeError("使用 ESAM 需要先安装 ComfyUI-YoloWorld-EfficientSAM 插件")
        loader = comfy_nodes.NODE_CLASS_MAPPINGS["ESAM_ModelLoader_Zho"]()
        esam = loader.load_esam_model("CPU" if device_mode == "CPU" else "CUDA")[0]
        wrapper = LNEsamWrapper(esam, device_mode)
        esam.sam_wrapper = wrapper
        logging.info(f"[ComfyUI-LN] 已加载 EfficientSAM 模型（设备模式：{device_mode}）")
        return esam

    @classmethod
    def _load_sam3(cls, model_name: str):
        try:
            import comfy.model_base
            import comfy.sd
        except ImportError as exc:
            raise RuntimeError("当前 ComfyUI 版本不支持 SAM3，需要 ComfyUI v0.21.0 或更高版本") from exc
        if not hasattr(comfy.model_base, "SAM3"):
            raise RuntimeError("当前 ComfyUI 版本不支持 SAM3，需要 ComfyUI v0.21.0 或更高版本")
        model_path = resolve_sam_model_path(model_name)
        wrapper = LNSam3Wrapper(comfy.sd.load_checkpoint_guess_config_model_only(model_path))
        logging.info(f"[ComfyUI-LN] 已加载 SAM3 模型：{model_path}")
        return wrapper
