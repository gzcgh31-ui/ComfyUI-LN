# LN-Mask Area Condition

Measures how much of the frame a mask covers (non-zero pixels divided by total pixels)
and judges that coverage against an area range. Inspired by the `MaskAreaCondition` node
of [ComfyUI_MaskAreaCondition](https://github.com/a-und-b/ComfyUI_MaskAreaCondition),
extended with an upper bound, batch handling and pass-through outputs.

## Inputs (top to bottom)

| Input | Type | Default | Description |
| --- | --- | --- | --- |
| `Mask` | MASK | – | **Required**. Mask to measure; accepts [H,W] and [B,H,W]. Non-zero pixels count as masked, and the percentage is non-zero pixels / frame pixels * 100. |
| `Min Percent` | FLOAT | `10.0` | **Required**. A smaller percentage means the mask is too small; 0 only flags completely blank masks. |
| `Max Percent` | FLOAT | `100.0` | **Required**. A larger percentage means the mask is too big; keep 100 to leave the upper bound unrestricted. |
| `Whole Batch` | BOOLEAN | off | **Required**. Disabled: every mask is measured on its own and the percentage is returned per frame. Enabled: the whole batch is merged into one measurement. |
| `Image` | IMAGE | – | Optional. When connected, the image size is used as the denominator and the image is passed through; otherwise the mask size is used. |

## Outputs (top to bottom)

| Output | Type | Description |
| --- | --- | --- |
| `Area Percent` | FLOAT | Masked pixels as a percentage of the frame. |
| `Pixel Count` | INT | Non-zero pixels that were measured. |
| `Below Min` | BOOLEAN | `true` when the percentage is under `Min Percent`. |
| `In Range` | BOOLEAN | `true` when the percentage is inside `Min Percent`–`Max Percent`. |
| `Above Max` | BOOLEAN | `true` when the percentage is over `Max Percent`. |
| `Is Empty` | BOOLEAN | `true` when the mask has no non-zero pixel at all. |
| `Summary` | STRING | One-line text summary with the numbers and every judgement. |
| `Mask` | MASK | The input mask, passed through unchanged. |
| `Image` | IMAGE | The optional input image passed through; generated from the mask when nothing is connected. |

## Usage

1. Connect a mask (or the mask output of `Load Image`) to the `Mask` input.
2. Set `Min Percent` (and `Max Percent`) to the coverage range you consider valid.
3. Read `In Range` to run detailing only for subjects of a useful size, or branch on
   `Below Min` / `Above Max` to handle a too-small or too-large subject differently.

Typical uses:

- Run face or eye detailing only when the detected face is big enough to pay off.
- Skip an inpaint pass when the mask is empty (`Is Empty`) or negligible.
- Refuse a crop-and-stitch pass when the mask swallows most of the frame (`Above Max`).
- Gate API-costing nodes behind a cheap mask measurement.

## Counting rules

- A pixel belongs to the mask when its value is **greater than 0**, so soft or blurred mask
  edges still count as masked.
- `Area Percent = non-zero pixels / frame pixels * 100`, using `H * W` of one frame as the
  denominator.
- `Whole Batch` off: every frame is measured on its own. `Area Percent` and `Pixel Count`
  then carry **one value per frame**, and the judged boolean ports are per-frame lists too.
- `Whole Batch` on: all non-zero pixels of the batch are divided by `frame pixels * batch size`,
  so a single value comes out for the whole batch.
- The percentage can never exceed `100`; a fully covered frame equals `100%`.

## About the `[ ... ]` around values

ComfyUI transports every node output as a one-element array. A single-frame run therefore
reports `Area Percent = [3.67]` in `/history` or in `PreviewAny`, exactly like the built-in
`PrimitiveBoolean` reports `[True]`. Inside a connected node the array is unwrapped again,
so a downstream node receives the plain `3.67` (or `false`). Values wrapped **twice**
(`[[3.67]]` / `["[false]"]`) are the bug fixed in this version — if you still see those,
the copy of the node loaded by ComfyUI is stale and needs a restart.

## Notes

- `Max Percent` must not be smaller than `Min Percent`; the node raises an error otherwise.
- An empty mask measures `0%`, so it is *below* any `Min Percent` greater than 0. Read
  `Is Empty` as well when empty and tiny have to be told apart.
- When `Image` is connected its height and width must match the mask; a mismatch raises an
  error instead of silently producing a skewed percentage.
- `Summary` is a single string even in `Whole Batch` mode; with a large batch it lists the
  first 12 frames and then reports the total.
