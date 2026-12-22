# Get LN

Retrieves the value stored by the Set LN node with the chosen name. Pure frontend virtual node: at queue time the output resolves directly to the Set node's source. If no Set node with that name exists, a warning toast appears at queue time and the input stays unconnected.

## Inputs (top to bottom)

| Input | Type | Default | Description |
| --- | --- | --- | --- |
| `Constant` | COMBO | (empty) | Dropdown listing all visible Set names (current graph + ancestors), optionally filtered by the connected type. |

## Outputs (top to bottom)

| Output | Type | Description |
| --- | --- | --- |
| `*` | * | The stored value; type and color follow the paired Set node. |

## Notes

- Double-click to jump to the paired Set node; right-click for 跳到设置点 / 显示连线 / 转为普通连线.
- Works across subgraphs: looks up its own graph first, then ancestors.
