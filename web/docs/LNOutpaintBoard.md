# LN-Outpaint Board

Drag inside the node to edit the outpaint region: expand or crop each side, with ratio locking, a maximum output long edge and multiple alignment; outputs the expanded image, mask and whether outpainting exists.
get the padded image and the matching mask. The board also locks an output aspect ratio,
limits the longest side, and aligns the result to a multiple of 8/16/32/64.

The interactive board comes from this package's frontend extension
(`web/outpaint_board.js`). Without the frontend the node still runs, but only the four
number widgets are available.

## Inputs (top to bottom)

| Input | Type | Default | Description |
| --- | --- | --- | --- |
| `Image` | IMAGE | – | **Required**. Picture to outpaint. The editor reads the upstream image for a live preview. |
| `Unit` | COMBO | `Percentage` | **Required**. Unit for the four side values: "Percent" counts percent of the corresponding original edge (width for left/right, height for top/bottom), truncated; "Pixels" counts pixels. |
| `Left` / `Right` / `Top` / `Bottom` | INT | `0` | Positive expands, negative crops; range −3000–3000. |
| `Max Long Side` | INT | `0` | Upper bound for the longest output side, `0` disables it. Only scales down. |
| `Multiple` | COMBO | `0` | **Required**. Aligns the output to this multiple. Single-axis outpaint scales the whole image; dual-axis outpaint only adds/removes padding color and never touches the source. 0 disables alignment; combined with Max Output Edge both constraints hold (the aligned size never exceeds the edge cap). |
| `Outpaint Color` | COLOR | `#808080` | Fill color for expanded areas. `#RRGGBBAA` also writes the alpha channel. |
| `Mask` | MASK | – | Optional. When connected, source areas are filled with the padding color according to the mask, which also becomes the source part of the output mask. |
| `Layout Data` | STRING | – | **Required**. Exact pixel layout maintained by the editor; no manual editing needed. |

## Outputs (top to bottom)

| Output | Type | Description |
| --- | --- | --- |
| `Image` | IMAGE | Padded/cropped picture, same batch size as the input. |
| `Mask` | MASK | `1` on expanded areas, the input mask inside the source region (`0` when no mask is connected). |
| `Outpainted` | BOOLEAN | `true` when at least one side expands; `false` for pure cropping. |

## Board gestures

- Drag an edge to expand or crop that side; edges snap to `0` near the source border.
- Hold **Shift** while dragging to mirror the opposite side.
- The colored padding strip itself is draggable, so the border does not need pixel accuracy.
- Drag **inside** the source image to redistribute padding without changing the output size
  (this keeps integer pixels and skips the 90% crop guard on the backend).
- Wheel zooms, middle-drag pans. `Reload` re-reads the upstream preview, `Reset` clears all
  four sides, and the ratio menu locks the output aspect ratio.
- Dashed guide lines appear while dragging the source image: the source edges extended
  across the preview (white) and the output-box center cross (amber) for position and
  alignment reference.
- Switching between percent and pixel units converts the widget values automatically; the
  padded amount stays the same.

The preview is taken from, in order: the upstream `Load Image` file, the most recent
execution output of any other upstream node, or a hint to run the graph once. The board
never queues an extra prompt just to build a preview.

## Multiple / alignment rules

- **Only one axis has padding** (e.g. left/right only): the other axis is scaled/cropped
  to the multiple so the padded sides stay flush; the image itself may be resized slightly.
- **Both axes padded, or neither**: only the padding area is added or removed; source pixels
  are never cropped. When scaled padding is too small to align, padding is trimmed.
- **No padding at all**: the whole image is rounded to the multiple and the extra pixels are
  cropped evenly from both sides.

## Crop guard

Each axis may crop at most 10% of its length (90% of the source is preserved); larger crops
are compressed proportionally. Layouts produced by dragging the source inside the board are
exempt. In percentage mode negative values truncate toward zero, so `-0.5%` of a 100px axis
becomes `0`, not `-1`.

## Mask semantics

- No mask: the output mask is white only on the new padding and black on the source.
- With a mask: the source region is lerped toward the outpaint color where the mask is set,
  the output mask keeps the input mask inside the source, and padding stays white.
- A mask with a different size is bilinearly resized; batches are matched by repeating the
  last frame or truncating the extras.

## Layout data (advanced)

The board writes exact pixels into the hidden `Layout Data` input:

```json
{
  "source": [1024, 1024],
  "ratio": "16:9",
  "unit": "百分比",
  "pads": [128, 128, 0, 0],
  "translated": false
}
```

The backend only honours `pads` when `source` matches the current image size; otherwise it
falls back to the widget values. `translated: true` marks a source drag and skips the 90%
crop guard.

## Notes

- The board is editing UI only; the node executes without it.
- Total output is capped at 32768 pixels per side to avoid accidental out-of-memory runs.
- If the preview changes size, the board shows "preview size differs from layout" and falls
  back to the widget values instead of silently applying stale pixels.
