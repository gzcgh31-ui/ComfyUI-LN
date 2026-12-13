# LN-桥接预览（Latent）

在 latent 的预览图上用遮罩编辑器绘制遮罩，并把 latent 与遮罩传给下游（与 Impact Pack 的 PreviewBridgeLatent 用法一致）。遮罩会写入 latent 的 noise_mask；block 设为 if_empty_mask 时遮罩为空会阻断下游执行。

## 输入（从上到下）

| 输入 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `Latent` | LATENT | - | **必填**。要预览并在其上编辑遮罩的 latent。 |
| `预览图` | STRING | `` | **必填**。节点内部保存的预览图标识，由遮罩编辑器自动维护，一般不要手动修改。 |
| `预览方式` | COMBO | `Latent2RGB-FLUX.1` | **必填**。latent 解码成预览图的方式：Latent2RGB-* 按模型类型快速近似（通道数须匹配），TAE* 用 TAESD 小模型解码画质更好。连接 VAE 时不生效。 |
| `VAE（可选）` | VAE | - | 可选。用这个 VAE 解码预览图，画质最准。 |
| `空遮罩阻断` | BOOLEAN | `never` | 可选。if_empty_mask 时遮罩为空阻断下游执行；never 从不阻断，改为返回全白遮罩。 |
| `恢复遮罩` | COMBO | `never` | 可选。输入 latent 变化时是否恢复上次保存的遮罩：never 不恢复、always 总是恢复、if_same_size 仅尺寸相同时恢复。优先级高于空遮罩阻断；latent 自带遮罩时不恢复。 |

## 输出（从上到下）

| 输出 | 类型 | 说明 |
| --- | --- | --- |
| `Latent` | LATENT | Latent（有遮罩时写入 noise_mask）。 |
| `遮罩` | MASK | 编辑后的遮罩。 |

## 说明

- 行为与 Impact Pack PreviewBridgeLatent 一致；服务端路由使用 /ln/ 前缀，不依赖 Impact Pack。
