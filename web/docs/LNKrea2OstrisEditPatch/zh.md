# LN-Krea2编辑补丁

给 Krea 2 模型打补丁，让它能读 conditioning 里的参考图 latent（index_timestep_zero 方式，与 ai-toolkit 编辑训练一致），完全仿照 ostris 的 Krea 2 Ostris Edit Model Patch。参考图由编码节点（如 Text Encode Krea 2 Ostris Edit 或官方 ReferenceLatent）塞进 conditioning，本节点只连模型；没有参考图时与原版模型完全一致，可常驻工作流。新版 ComfyUI 核心已原生支持参考图联合注意力，但没有 kv_cache 隔离几何，kv_cache 训练的 LoRA 必须用本节点并打开 KV缓存。

## 输入（从上到下）

| 输入 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `模型` | MODEL | – | **必填**。Krea 2 模型（编辑 LoRA 加载之后再连进来）：连线顺序 模型加载 → LoRA → 本节点 → 采样器。参考图不连本节点，由编码节点塞进 conditioning。 |
| `KV缓存` | BOOLEAN | 关 | **必填**。原版 kv_cache 开关：参考图的注意力 K/V 先单独算一遍（t=0、参考图只和自己算注意力）并缓存，每步直接注入，参考图不进每步序列。仅 ai-toolkit 用 kv_cache 训练的 LoRA 才开；普通编辑 LoRA 必须关，开了出图错误。 |

## 输出（从上到下）

| 输出 | 类型 | 说明 |
| --- | --- | --- |
| `模型` | MODEL | 打好补丁的模型，连采样器。 |

## 说明

- 每张参考图以 RoPE 第一轴 index 1、2、3… 拼到图像 token 序列后、按 t=0 调制，预测只覆盖目标图 token，与原版节点完全一致。
- KV 缓存会在每次采样开始时清空，换 LoRA/权重不会用到旧缓存。
- 普通 ai-toolkit 编辑 LoRA：KV缓存关（或用官方节点）；kv_cache 训练的 LoRA：必须用本节点并打开 KV缓存。
