from __future__ import annotations

import base64
from io import BytesIO
import re
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from comfy.utils import common_upscale
from comfy_api.latest import Input, io

from ..api_client import (
    DEFAULT_API_BASE,
    ImageAPIError,
    MAX_IMAGE_DOWNLOAD_BYTES,
    UploadFile,
    download_image,
    request_image_batch,
)
from ..validation import (
    GPT_IMAGE_2_SIZES,
    SUPPORTED_MODELS,
    output_dimensions,
    resolve_size,
    validate_background,
    validate_prompt,
    validate_quality,
)


MAX_REFERENCE_PIXELS = 2048 * 2048
MAX_RETURNED_IMAGE_PIXELS = 64 * 1024 * 1024
MAX_IMAGE_BASE64_CHARS = ((MAX_IMAGE_DOWNLOAD_BYTES + 2) // 3) * 4 + 4
MODEL_OPTIONS = list(SUPPORTED_MODELS)
SIZE_OPTIONS = [
    "自动",
    *[value for value in GPT_IMAGE_2_SIZES if value not in {"auto", "Custom"}],
    "自定义",
]
BACKGROUND_TO_API = {"自动": "auto", "不透明": "opaque", "透明": "transparent"}
QUALITY_TO_API = {"低": "low", "中": "medium", "高": "high", "超高": "xhigh", "最高": "max"}
SIZE_TO_API = {"自动": "auto", "自定义": "Custom"}
CLIENT_SPOOF_OPTIONS = ["自动", "强制", "关闭"]


def _mapped_option(value: str, mapping: dict[str, str], display_name: str) -> str:
    try:
        return mapping[value]
    except KeyError as exc:
        raise ValueError(f"不支持的{display_name}选项：{value}") from exc


def _downscale_image_tensor(image: torch.Tensor, total_pixels: int = MAX_REFERENCE_PIXELS) -> torch.Tensor:
    image = image.detach().to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0)
    if image.ndim != 4:
        raise ValueError(f"参考图必须是 [B,H,W,C]，当前维度为 {tuple(image.shape)}")
    batch, height, width, channels = image.shape
    if batch != 1:
        raise ValueError(f"单次图片编码只接受 1 张图片，当前批次为 {batch}")
    if height <= 0 or width <= 0:
        raise ValueError(f"参考图宽高必须大于 0，当前为 {width}x{height}")
    if channels not in (1, 3, 4):
        raise ValueError(f"参考图通道数必须为 1、3 或 4，当前为 {channels}")
    current_pixels = height * width
    if current_pixels <= total_pixels:
        return image

    scale = (total_pixels / current_pixels) ** 0.5
    target_width = max(1, int(width * scale))
    target_height = max(1, int(height * scale))
    samples = image.movedim(-1, 1)
    samples = common_upscale(samples, target_width, target_height, "lanczos", "center")
    return samples.movedim(1, -1)


def _tensor_to_png(image: torch.Tensor) -> bytes:
    image = _downscale_image_tensor(image).squeeze(0)
    array = np.clip(image.contiguous().numpy() * 255.0, 0, 255).astype(np.uint8)
    channels = array.shape[-1]
    if channels == 1:
        array = array[..., 0]
    elif channels not in (3, 4):
        raise ValueError(f"参考图通道数必须为 1、3 或 4，当前为 {channels}")
    buffer = BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


def _single_mask(mask: torch.Tensor) -> torch.Tensor:
    """将 ComfyUI MASK 规范化为单张二维遮罩。"""
    normalized = mask.detach().to(device="cpu", dtype=torch.float32)
    if normalized.ndim == 3 and normalized.shape[0] == 1:
        normalized = normalized[0]
    if normalized.ndim != 2:
        raise ValueError(
            f"遮罩必须是 [H,W] 或批次为 1 的 [B,H,W]，当前维度为 {tuple(mask.shape)}"
        )
    if normalized.shape[0] <= 0 or normalized.shape[1] <= 0:
        raise ValueError("遮罩宽高必须大于 0")
    return normalized.clamp(0.0, 1.0)


def _mask_to_png(mask: torch.Tensor) -> bytes:
    mask = _single_mask(mask)
    height, width = mask.shape
    rgba = torch.zeros(height, width, 4, dtype=torch.float32)
    rgba[:, :, 3] = 1.0 - mask.clamp(0.0, 1.0)
    rgba = _downscale_image_tensor(rgba.unsqueeze(0)).squeeze(0)
    array = np.clip(rgba.contiguous().numpy() * 255.0, 0, 255).astype(np.uint8)
    buffer = BytesIO()
    Image.fromarray(array, mode="RGBA").save(buffer, format="PNG")
    return buffer.getvalue()


def _reference_sort_key(item: tuple[str, Any]) -> tuple[int, int, str]:
    """按输入名数字后缀排序（参考图_2 在 参考图_10 前），无后缀的排后。"""
    name = str(item[0])
    match = re.search(r"(\d+)\s*$", name)
    if match:
        return (0, int(match.group(1)), name)
    return (1, 0, name)


def _flatten_images(images_dict: dict[str, Input.Image] | None) -> list[torch.Tensor]:
    flat: list[torch.Tensor] = []
    for _name, tensor in sorted(
        (images_dict or {}).items(), key=_reference_sort_key
    ):
        if tensor is None:
            continue
        if tensor.ndim == 4:
            if tensor.shape[0] <= 0:
                raise ValueError("参考图批次不能为空")
            flat.extend(tensor[index : index + 1] for index in range(tensor.shape[0]))
        elif tensor.ndim == 3:
            flat.append(tensor.unsqueeze(0))
        else:
            raise ValueError(f"参考图维度无效：{tuple(tensor.shape)}")
    if len(flat) > 16:
        raise ValueError(f"参考图最多 16 张，当前为 {len(flat)} 张")
    return flat


def _prepare_uploads(flat_images: list[torch.Tensor], mask: torch.Tensor | None) -> list[UploadFile]:
    uploads: list[UploadFile] = []
    field_name = "image" if len(flat_images) == 1 else "image[]"
    for index, image in enumerate(flat_images):
        uploads.append(
            UploadFile(
                field_name=field_name,
                filename=f"image_{index}.png",
                data=_tensor_to_png(image),
            )
        )

    if mask is not None:
        if len(flat_images) != 1:
            raise ValueError("遮罩只能搭配一张参考图")
        normalized_mask = _single_mask(mask)
        image_height, image_width = flat_images[0].shape[1:3]
        if tuple(normalized_mask.shape) != (image_height, image_width):
            raise ValueError(
                "遮罩与参考图尺寸必须一致："
                f"图像 {image_width}x{image_height}，"
                f"遮罩 {normalized_mask.shape[1]}x{normalized_mask.shape[0]}"
            )
        uploads.append(
            UploadFile(
                field_name="mask",
                filename="mask.png",
                data=_mask_to_png(normalized_mask),
            )
        )
    return uploads


async def _response_to_outputs(
    payload: dict[str, Any],
    *,
    api_base: str,
    auth_token: str = "",
    requested_size: str = "auto",
    requested_background: str = "auto",
    client_spoof: str = "自动",
) -> torch.Tensor:
    """将接口图片转换为 IMAGE；透明背景请求保留 Alpha 通道。"""
    data = payload.get("data")
    if not isinstance(data, list) or not data:
        raise ImageAPIError("接口没有返回任何图片")

    images: list[torch.Tensor] = []
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise ImageAPIError(f"第 {index + 1} 个图片响应格式无效")
        if item.get("b64_json"):
            encoded = item["b64_json"]
            if not isinstance(encoded, str):
                raise ImageAPIError(f"第 {index + 1} 张图片的 base64 数据无效")
            # 部分中转站会返回 data: 前缀或带换行分段的 base64，先规范化再严格校验。
            encoded = "".join(encoded.split())
            if encoded.lower().startswith("data:"):
                comma = encoded.find(",")
                if comma < 0:
                    raise ImageAPIError(f"第 {index + 1} 张图片的 base64 数据无效")
                encoded = encoded[comma + 1 :]
            if len(encoded) > MAX_IMAGE_BASE64_CHARS:
                raise ImageAPIError(
                    f"第 {index + 1} 张图片的 base64 数据超过 64 MiB 安全限制"
                )
            try:
                raw = base64.b64decode(encoded, validate=True)
            except (ValueError, TypeError) as exc:
                raise ImageAPIError(f"第 {index + 1} 张图片的 base64 数据无效") from exc
            if len(raw) > MAX_IMAGE_DOWNLOAD_BYTES:
                raise ImageAPIError(
                    f"第 {index + 1} 张图片超过 64 MiB 安全限制"
                )
        elif item.get("url"):
            raw = await download_image(
                str(item["url"]),
                trusted_api_base=api_base,
                auth_token=auth_token,
                client_spoof=client_spoof,
            )
        else:
            raise ImageAPIError(f"第 {index + 1} 张图片既没有 b64_json 也没有 URL")

        try:
            with Image.open(BytesIO(raw)) as image:
                width, height = image.size
                if width <= 0 or height <= 0 or width * height > MAX_RETURNED_IMAGE_PIXELS:
                    raise ImageAPIError(
                        f"第 {index + 1} 张图片尺寸超出安全范围：{width}x{height}"
                    )
                image.load()

                rgba = image.convert("RGBA")
                rgba_array = np.array(rgba, dtype=np.float32, copy=True) / 255.0
                # Alpha 直接取数组视图，避免再整图拷贝一份。
                alpha_array = rgba_array[..., 3]
        except ImageAPIError:
            raise
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
            raise ImageAPIError(f"第 {index + 1} 张返回图片无法解码") from exc
        if requested_background == "transparent" and not np.any(alpha_array < 1.0):
            raise ImageAPIError(
                "已请求透明背景，但接口返回的图片没有有效透明通道；"
                "请检查所选模型及中转接口是否支持并保留 Alpha 通道"
            )
        if requested_background == "transparent":
            images.append(torch.from_numpy(rgba_array))
        else:
            # 不透明输出先按白色合成，避免透明区的原始 RGB（常为黑/脏色）直接显形。
            alpha = rgba_array[..., 3:4]
            rgb_array = rgba_array[..., :3] * alpha + (1.0 - alpha)
            images.append(torch.from_numpy(np.ascontiguousarray(rgb_array)))

    dimensions = output_dimensions(requested_size)
    if dimensions is not None:
        ref_width, ref_height = dimensions
    else:
        ref_height, ref_width = images[0].shape[:2]
    for index, image_tensor in enumerate(images):
        current_height, current_width = image_tensor.shape[:2]
        if (current_height, current_width) == (ref_height, ref_width):
            continue
        image_samples = image_tensor.unsqueeze(0).movedim(-1, 1)
        current_ratio = current_width / current_height
        target_ratio = ref_width / ref_height
        if abs(current_ratio - target_ratio) / target_ratio <= 0.01:
            image_samples = common_upscale(
                image_samples, ref_width, ref_height, "lanczos", "disabled"
            )
            print(
                f"[LNGPTImage2] 第 {index + 1} 张返回尺寸 {current_width}x{current_height} "
                f"与请求 {ref_width}x{ref_height} 不一致，宽高比相同，已等比缩放"
            )
        else:
            # 宽高比不同时不裁剪画面：等比缩放后用边缘复制填充到请求尺寸。
            scale = min(ref_width / current_width, ref_height / current_height)
            new_width = max(1, round(current_width * scale))
            new_height = max(1, round(current_height * scale))
            image_samples = common_upscale(
                image_samples, new_width, new_height, "lanczos", "disabled"
            )
            pad_width = ref_width - new_width
            pad_height = ref_height - new_height
            image_samples = F.pad(
                image_samples,
                (
                    pad_width // 2,
                    pad_width - pad_width // 2,
                    pad_height // 2,
                    pad_height - pad_height // 2,
                ),
                mode="replicate",
            )
            print(
                f"[LNGPTImage2] 第 {index + 1} 张返回尺寸 {current_width}x{current_height} "
                f"与请求 {ref_width}x{ref_height} 宽高比不同，"
                "已等比缩放并用边缘复制填充（不裁剪画面）"
            )
        images[index] = image_samples.movedim(1, -1).squeeze(0)
    return torch.stack(images, dim=0)


class LNGPTImage2(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LNGPTImage2",
            display_name="LN-GPT图像2",
            category="LN/API",
            description=(
                "通过兼容 OpenAI 图像接口的自定义服务生成或编辑 GPT Image 图像。"
                "请求可能消耗外部服务额度。"
                "下拉说明：模型为要调用的 GPT Image 模型；尺寸选「自动」由服务决定、选具体像素为固定输出尺寸、"
                "选「自定义」时使用下方自定义宽高（仅支持自定义尺寸的模型有效，宽高须为 16 的倍数）；背景「自动」由模型决定、"
                "「不透明」输出实底图、「透明」保留 Alpha 通道（取决于模型支持）；质量从低到最高，越高越慢、消耗额度越多；"
                "客户端伪装「自动」仅对已知受限域名启用、「强制」始终伪装、「关闭」从不伪装。"
            ),
            search_aliases=["GPT图像", "图像生成", "图片编辑", "GPT Image 2", "中转 API"],
            inputs=[
                io.String.Input(
                    "prompt",
                    display_name="提示词",
                    default="",
                    multiline=True,
                    dynamic_prompts=True,
                    tooltip="描述希望生成的画面；连接参考图时用于说明需要保留和修改的内容。",
                ),
                io.String.Input(
                    "api_base",
                    display_name="接口地址",
                    default=DEFAULT_API_BASE,
                    tooltip="兼容 OpenAI 图像接口的服务根地址；末尾缺少 /v1 时自动补充。",
                ),
                io.String.Input(
                    "auth_token",
                    display_name="访问密钥",
                    default="",
                    tooltip=(
                        "用于接口鉴权的访问密钥。密钥会随工作流保存；"
                        "留空时不发送鉴权头，分享工作流前请清空。"
                    ),
                ),
                io.Combo.Input(
                    "model",
                    display_name="模型",
                    default="gpt-image-2",
                    options=MODEL_OPTIONS,
                    tooltip="选择执行图像生成或编辑的模型。",
                ),
                io.Combo.Input(
                    "size",
                    display_name="尺寸",
                    default="自动",
                    options=SIZE_OPTIONS,
                    tooltip="选择输出尺寸；自定义仅适用于支持自定义宽高的模型。",
                ),
                io.Int.Input(
                    "custom_width",
                    display_name="自定义宽度",
                    default=1024,
                    min=16,
                    max=3840,
                    step=16,
                    tooltip="尺寸选择自定义时使用的宽度，必须是 16 的倍数。",
                ),
                io.Int.Input(
                    "custom_height",
                    display_name="自定义高度",
                    default=1024,
                    min=16,
                    max=3840,
                    step=16,
                    tooltip="尺寸选择自定义时使用的高度，必须是 16 的倍数。",
                ),
                io.Combo.Input(
                    "background",
                    display_name="背景",
                    default="自动",
                    options=["自动", "不透明", "透明"],
                    tooltip="选择自动、不透明或透明背景；可用选项取决于模型。",
                ),
                io.Combo.Input(
                    "quality",
                    display_name="质量",
                    default="低",
                    options=list(QUALITY_TO_API),
                    tooltip="选择生成质量；质量越高，通常耗时和额度消耗越大。",
                ),
                io.Autogrow.Input(
                    "images",
                    display_name="参考图",
                    template=io.Autogrow.TemplateNames(
                        input=io.Image.Input(
                            "image",
                            display_name="参考图",
                            tooltip="用于图像编辑或风格参考的输入图片。",
                        ),
                        names=[f"参考图_{index}" for index in range(1, 17)],
                        min=0,
                    ),
                    tooltip="可选参考图，支持图片批次，展平后最多 16 张。",
                ),
                io.Mask.Input(
                    "mask",
                    display_name="遮罩",
                    optional=True,
                    tooltip="白色区域重新生成，黑色区域保留；只能搭配一张同尺寸参考图。",
                ),
                io.Int.Input(
                    "n",
                    display_name="图片数量",
                    default=1,
                    min=1,
                    max=8,
                    step=1,
                    display_mode=io.NumberDisplay.number,
                    tooltip="本次需要返回的图片数量（1–8）。若代理只返回一张，节点会自动补发请求并合并为 IMAGE 批次。",
                ),
                io.Int.Input(
                    "seed",
                    display_name="种子",
                    default=0,
                    min=0,
                    max=2**31 - 1,
                    step=1,
                    display_mode=io.NumberDisplay.number,
                    control_after_generate=True,
                    tooltip="仅用于控制 ComfyUI 是否重新执行以及生成后变化；不会发送给图像接口。",
                ),
                io.Combo.Input(
                    "client_spoof",
                    display_name="客户端伪装",
                    default="自动",
                    options=CLIENT_SPOOF_OPTIONS,
                    tooltip=(
                        "部分中转站（如 agentrouter.org）只允许指定编程工具调用，"
                        "会拒绝普通客户端。自动：接口地址命中已知限制站点时伪装请求头；"
                        "强制：所有请求都伪装；关闭：从不伪装。"
                    ),
                ),
            ],
            outputs=[
                io.Image.Output("IMAGE", display_name="图像"),
            ],
        )

    @classmethod
    async def execute(
        cls,
        prompt: str,
        api_base: str,
        auth_token: str,
        client_spoof: str,
        model: str,
        size: str,
        custom_width: int,
        custom_height: int,
        background: str,
        quality: str,
        images: dict[str, Input.Image] | None,
        n: int,
        seed: int,
        mask: torch.Tensor | None = None,
    ) -> io.NodeOutput:
        del seed
        validate_prompt(prompt)

        model_id = str(model)
        api_size = resolve_size(
            model_id,
            SIZE_TO_API.get(str(size), str(size)),
            int(custom_width),
            int(custom_height),
        )
        api_background = _mapped_option(str(background), BACKGROUND_TO_API, "背景")
        api_quality = _mapped_option(str(quality), QUALITY_TO_API, "质量")
        validate_background(model_id, api_background)
        validate_quality(model_id, api_quality)

        flat_images = _flatten_images(images)
        if mask is not None and not flat_images:
            raise ValueError("不能在没有参考图时使用遮罩")

        request_data = {
            "model": model_id,
            "prompt": prompt,
            "quality": api_quality,
            "background": api_background,
            "n": int(n),
            "size": api_size,
            "moderation": "low",
        }
        if api_background == "transparent":
            request_data["output_format"] = "png"
        if flat_images:
            # edits 接口不支持 moderation 参数，严格校验的中转站会返回 400。
            edit_data = {
                key: value for key, value in request_data.items() if key != "moderation"
            }
            payload = await request_image_batch(
                api_base=api_base,
                auth_token=auth_token,
                endpoint="/images/edits",
                desired_count=int(n),
                form_fields=edit_data,
                files=_prepare_uploads(flat_images, mask),
                client_spoof=str(client_spoof),
            )
        else:
            payload = await request_image_batch(
                api_base=api_base,
                auth_token=auth_token,
                endpoint="/images/generations",
                desired_count=int(n),
                json_payload=request_data,
                client_spoof=str(client_spoof),
            )
        image = await _response_to_outputs(
            payload,
            api_base=api_base,
            auth_token=auth_token,
            requested_size=api_size,
            requested_background=api_background,
            client_spoof=str(client_spoof),
        )
        return io.NodeOutput(image)
