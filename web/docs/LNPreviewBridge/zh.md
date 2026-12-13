# LN-桥接预览（图像）

在输入图像上用遮罩编辑器绘制遮罩，并把图像与遮罩传给下游（与 Impact Pack 的 PreviewBridge 用法一致）。右键节点打开遮罩编辑器；block 设为 if_empty_mask 时遮罩为空会阻断下游执行。

## 输入（从上到下）

| 输入 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `图像` | IMAGE | - | **必填**。要预览并在其上编辑遮罩的图像。 |
| `预览图` | STRING | `` | **必填**。节点内部保存的预览图标识，由遮罩编辑器自动维护，一般不要手动修改。 |
| `空遮罩阻断` | BOOLEAN | `never` | 可选。if_empty_mask 时遮罩为空阻断下游执行；never 从不阻断。 |
| `恢复遮罩` | COMBO | `never` | 可选。输入图像变化时是否恢复上次保存的遮罩：never 不恢复、always 总是恢复、if_same_size 仅尺寸相同时恢复。优先级高于空遮罩阻断。 |
| `Alpha 作遮罩` | BOOLEAN | `disabled` | 可选。RGBA 的 alpha 如何处理：disabled 时 alpha 是图像的一部分（棋盘格显示透明区）；enabled 时 alpha 即自带遮罩，图像输出以当前遮罩为 alpha。 |

## 输出（从上到下）

| 输出 | 类型 | 说明 |
| --- | --- | --- |
| `图像` | IMAGE | 图像（alpha_as_mask 开启时以当前遮罩为 alpha）。 |
| `遮罩` | MASK | 编辑后的遮罩。 |

## 说明

- 行为与 Impact Pack PreviewBridge 一致；服务端路由使用 /ln/ 前缀，不依赖 Impact Pack。
