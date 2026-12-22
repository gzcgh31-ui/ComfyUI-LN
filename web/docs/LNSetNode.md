# Set LN

Stores a value under a name so Get LN nodes anywhere in the workflow can use it without a long wire. Pure frontend virtual node: it never reaches the backend; at queue time each Get resolves directly to this node's source, so there is no execution-order issue. The output is a passthrough of the input.

## Inputs (top to bottom)

| Input | Type | Default | Description |
| --- | --- | --- | --- |
| `*` | * | – | Any type. The slot adopts the connected type and color. |
| `Constant` | STRING | (empty) | The name. Duplicate names in scope are auto-renamed with a `_0`, `_1` suffix; renaming updates paired Get nodes. |

## Outputs (top to bottom)

| Output | Type | Description |
| --- | --- | --- |
| `*` | * | Passthrough of the input. |

## Notes

- Right-click any node: 添加设置点 / 添加获取点 / 添加文本预览 / 将所有输出转为 Set/Get.
- Right-click this node for 添加配对获取点， 获取点列表， 显示/隐藏连线， 转为普通连线.
- Works across subgraphs: a Set in a parent graph is visible inside descendant subgraphs.
- Settings under ComfyUI-LN → 设置点/获取点 (auto-color, show links, middle-click creation, naming, convert all to links).
