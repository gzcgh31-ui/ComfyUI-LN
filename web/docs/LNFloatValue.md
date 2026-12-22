# Float Value LN

Float value node: 0.01 steps, two decimals, effectively unlimited range (±1 billion). Use it to feed parameters whose built-in step is too coarse (e.g. CFG, LoRA strength): convert the parameter to an input and connect this node.

## Inputs (top to bottom)

| Input | Type | Default | Description |
| --- | --- | --- | --- |
| `数值` | FLOAT | `0` | **Required**. Float value; arrows/dragging step by 0.01, or type any value directly. |

## Outputs (top to bottom)

| Output | Type | Description |
| --- | --- | --- |
| `浮点` | FLOAT | The value snapped to a multiple of 0.01 (half-up). |

## Notes

- Non-finite values (NaN/Infinity from upstream) fall back to 0.
