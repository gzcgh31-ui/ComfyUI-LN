# LN-Slider

Float slider node: drag the slider to output a float value in 0.05 steps with two decimals. The minimum/maximum inputs set the slider range and are swapped automatically when reversed.

## Inputs (top to bottom)

| Input | Type | Default | Description |
| --- | --- | --- | --- |
| `最小值` | FLOAT | `0` | **Required**. Lower bound of the slider. Swapped automatically when greater than the maximum. |
| `最大值` | FLOAT | `1` | **Required**. Upper bound of the slider. Swapped automatically when smaller than the minimum. |
| `数值` | FLOAT | `0` | **Required**. Drag the slider or type a value; the range comes from minimum/maximum and each step is 0.05. |

## Outputs (top to bottom)

| Output | Type | Description |
| --- | --- | --- |
| `浮点` | FLOAT | The slider value, snapped to a multiple of 0.05 and clamped to the minimum/maximum range. |

## Notes

- The value is always clamped between minimum and maximum; after snapping to a multiple of 0.05, a bound wins if the snapped value would cross it (e.g. with a maximum of 0.99 the value stops at 0.99 instead of jumping to 1.00).
- Editing minimum/maximum updates the slider range and the current value immediately (snapped to 0.05 and clamped into the new range).
