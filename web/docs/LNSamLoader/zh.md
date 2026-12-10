# LN-SAM加载器

加载 SAM（Segment Anything）模型（与 Impact Pack 的 SAMLoader 相同用法）：模型放在 ComfyUI/models/sams。支持 SAM1（vit_b/vit_l/vit_h 按文件名识别）、MobileSAM、SAM2/SAM2.1（需要 sam2 库）和 SAM3（文件名以 sam3 开头，需要新版 ComfyUI）。输出与 Impact Pack 的 SAM_MODEL 类型一致，可接 Impact 的 SAMDetector 等节点。文件夹为空时首次运行会自动下载 sam_vit_b（约 375MB）。

## 输入（从上到下）

| 输入 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `模型` | COMBO | 第一个 | **必填**。SAM 模型文件，放在 ComfyUI/models/sams：文件名含 vit_h 为 vit_h、含 vit_l 为 vit_l、其余按 vit_b 加载；MobileSAM 权重按内容自动识别；sam2 开头的 8 个官方文件名按 SAM2 加载；文件名以 sam3 开头的按 SAM3 加载（也可放在 models/checkpoints）。放入新模型后重启 ComfyUI 刷新列表。 |
| `设备模式` | COMBO | `AUTO` | **必填**。AUTO：检测时才临时把模型放进显存，用完释放，适合显存紧张时；Prefer GPU：尽量常驻 GPU，速度快但占显存；CPU：只用 CPU，慢但不占显存。SAM3 由 ComfyUI 自己管理设备，此选项对它不生效。 |

## 输出（从上到下）

| 输出 | 类型 | 说明 |
| --- | --- | --- |
| `SAM模型` | SAM_MODEL | SAM 模型，接 LN-简易Seg检测的 SAM 输入或 Impact 的 SAMDetector 等节点。 |

## 说明

- SAM2 需要另外安装 sam2 库（pip install git+https://github.com/facebookresearch/sam2.git），未安装时使用 SAM2 模型会给出安装提示。
- SAM3 需要 ComfyUI v0.21.0 或更高版本。
- 需要 segment-anything 库（已在插件 requirements 中声明）；MobileSAM 还需要 kornia（ComfyUI 官方自带）。
