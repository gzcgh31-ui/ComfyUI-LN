# LN-Slider

A slider value node: drag the slider to output a number. Integer type steps by 1, float type steps by 0.05 with two decimals; both the integer and float outputs always carry a value.

## Inputs (top to bottom)

| Input | Type | Default | Description |
| --- | --- | --- | --- |
| `类型` | COMBO | `浮点` | **Required**. "整数": the slider changes by 1 and the value is an integer. "浮点": the slider changes by 0.05 and the value keeps two decimals. Switching type rounds/snaps the current value to the new type; the range is unchanged. |
| `最小值` | FLOAT | `0` | **Required**. Lower bound of the slider. Swapped automatically when greater than the maximum. |
| `最大值` | FLOAT | `1` | **Required**. Upper bound of the slider. Swapped automatically when smaller than the minimum. |
| `数值` | FLOAT | `0` | **Required**. Drag the slider or type a value; the range comes from minimum/maximum. Integer type steps by 1, float type by 0.05. |

## Outputs (top to bottom)

| Output | Type | Description |
| --- | --- | --- |
| `整数` | INT | Integer value. In float mode, the current value rounded to the nearest integer. |
| `浮点` | FLOAT | Float value. In integer mode, the current integer as a float. |

## Notes

- The value is always clamped between minimum and maximum; after snapping to a multiple of 0.05, a bound wins if the snapped value would cross it.
- Switching type or editing minimum/maximum updates the slider step, display precision, and range immediately.
