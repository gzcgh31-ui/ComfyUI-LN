# Text Redraw LN

Redraws text onto a clean background image from OCR results: paste <ref>text</ref><box><x1><y1><x2><y2></box> entries (coordinates are 0-1000 relative values), font size auto-fits each box, and positions stay put however the background is scaled. Color can be picked manually or sampled per box from the original image; slanted text can be angle-estimated from the original and drawn rotated. Fonts come from the plugin fonts/ folder only. For crisp HD text, upscale the background first, then feed it here.

## Inputs (top to bottom)

| Input | Type | Default | Description |
| --- | --- | --- | --- |
| `Background` | IMAGE | – | **Required**. The clean background without text; batches get the same OCR text drawn frame by frame, output keeps the input size and Alpha. |
| `OCR Text` | STRING | empty | **Required**. Paste the OCR result as `<ref>text</ref><box><x1><y1><x2><y2></box>` entries with 0-1000 relative coordinates; commas or newlines between entries are fine. |
| `Font` | COMBO | first in `fonts/` | **Required**. Lists only fonts in the plugin `fonts/` folder; restart ComfyUI after adding fonts. When `fonts/` is empty the default font (Source Han Sans) downloads on first use. If the original font is not in the folder the result only approximates it. |
| `Color Mode` | COMBO | Manual Color | **Required**. Manual Color: all text uses the color picker below. Sample from Original: connect Original and each segment's color is sampled from its box (e.g. gold text on black comes back automatically). |
| `Text Color` | COLOR | #ffffff | **Required**. Text color in Manual Color mode (color picker); ignored when sampling from the original. |
| `Bold Stroke` | BOOLEAN | on | **Required**. On: stroke proportional to font size simulates bold (typical for the original artwork). Turn off when the font itself is already bold. |
| `Angle Mode` | COMBO | Auto Estimate | **Required**. Auto Estimate: with Original connected, each box's tilt is estimated from its text pixels and drawn rotated (no original = no rotation). No Rotation: all text drawn horizontally. |
| `Size Scale` | FLOAT | 1.0 | **Required**. Overall font size multiplier; 1 auto-fits each box, raise if text looks small overall, lower if too big. |
| `Original (optional)` | IMAGE | – | Optional. The original image with text: color sampling and angle estimation read from it; its size may differ from the background (relative coordinates). Not needed for Manual Color + No Rotation. |

## Outputs (top to bottom)

| Output | Type | Description |
| --- | --- | --- |
| `Redrawn Image` | IMAGE | Background with the text drawn back on, same size as the background. |

## Notes

- Coordinates are relative (0-1000), so the background can be any size; upscale it first for genuinely crisp text.
- Font size fits each box: capped by box height and scaled so the rendered width fills the box width; text is left-aligned to the box and vertically centered.
- Color sampling takes the median of the box pixels farthest from the background color, which lands on the solid text color and skips anti-aliased edges.
- Angle estimation uses the principal axis of the text pixels in each box; tilts under 2° count as horizontal. Vertical text is not estimated.
- No old-text removal: the background is expected to be clean already.
