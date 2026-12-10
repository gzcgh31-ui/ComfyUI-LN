# LN-检测加载器

加载 YOLO 检测模型（与 Impact Pack 的 UltralyticsDetectorProvider 相同用法）：模型放在 ComfyUI/models/ultralytics/bbox（检测模型）或 models/ultralytics/segm（分割模型）。bbox 模型只输出 bbox 检测器；segm 模型同时输出 bbox 与 segm 两个检测器（共用同一模型）。输出与 Impact Pack 的 BBOX_DETECTOR / SEGM_DETECTOR 类型一致，可接 Impact 的 Detailer 等节点。文件夹为空时首次运行会自动下载默认模型（人脸/手部/人体）。

## 输入（从上到下）

| 输入 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `模型` | COMBO | 第一个 | **必填**。YOLO 模型文件：bbox/ 开头的是检测模型（只出框），segm/ 开头的是分割模型（出框加像素级遮罩）。模型文件放在 ComfyUI/models/ultralytics/bbox 与 models/ultralytics/segm，放入新模型后重启 ComfyUI 刷新列表。列表为空时选默认模型会在首次运行时自动下载。 |

## 输出（从上到下）

| 输出 | 类型 | 说明 |
| --- | --- | --- |
| `bbox检测器` | BBOX_DETECTOR | 框检测器，输出矩形遮罩的 SEGS。接 LN-简易Seg检测或 Impact 的检测/Detailer 节点。 |
| `segm检测器` | SEGM_DETECTOR | 分割检测器，输出像素级遮罩的 SEGS。选 bbox 模型时此口为占位（无检测结果）。 |

## 说明

- 模型按文件名前缀区分 bbox/segm（与 Impact Subpack 相同）：把分割模型放进 segm 文件夹才会给出 segm 检测器。
- 默认自动下载的模型：bbox/face_yolov8m.pt（人脸）、bbox/hand_yolov8s.pt（手部）、segm/person_yolov8m-seg.pt（人体），下载到 ComfyUI/models/ultralytics 对应子文件夹。
- 需要 ultralytics 库（已在插件 requirements 中声明，安装工具会自动安装）。
