# LN-Text Adder

Renders text onto an image with adjustable font, size, spacing, position, max width, alignment and outline. The Font dropdown lists only font files in the plugin fonts/ folder; add fonts there and restart ComfyUI to use them. System fonts are not read. Dropdowns: Font picks from the plugin fonts/ folder only; Alignment left/center/right aligns text within the Max Width region (or the text block itself when Max Width is 0).

## Inputs

| Input | Type | Default | Notes |
| --- | --- | --- | --- |
| `Image` | IMAGE | – | Base image; RGB/RGBA/grayscale/batch, output keeps size. **Required.** |
| `Text` | STRING | `` | Text to render; Enter starts a new line. **Required.** |
| `Font` | COMBO | – | Font dropdown; lists only font files in the plugin fonts/ folder. **Required.** |
| `Font Size` | INT | `48` | Pixels. **Required.** |
| `Letter Spacing` | INT | `0` | Extra gap between characters; negative tightens. **Required.** |
| `Line Spacing` | INT | `0` | Line height = glyph height + this value. **Required.** |
| `X` | INT | `50` | Top-left X of the text block; negatives allowed. **Required.** |
| `Y` | INT | `50` | Y of the first line's glyph top; negatives allowed. **Required.** |
| `Max Width` | INT | `0` | Wrap width; 0 = unlimited; small values wrap by characters per line. **Required.** |
| `Alignment` | COMBO | `left` | Within the Max Width region, or the text block when Max Width is 0. **Required.** |
| `Text Color` | COLOR | `#ffffff` | Fill color. **Required.** |
| `Outline Color` | COLOR | `#000000` | Outline color. **Required.** |
| `Outline Width` | INT | `0` | Outline thickness in pixels; 0 disables. **Required.** |

## Outputs

| Output | Type | Notes |
| --- | --- | --- |
| `Image` | IMAGE | Image with text rendered. |

## Notes

- The Font dropdown lists only font files in the plugin fonts/ folder (see fonts/README.md); system fonts are not read. Add your own fonts to that folder and restart ComfyUI to use them. A selected font missing from the folder falls back to the first font in the folder instead of failing.
- Max Width wraps by pixels; small values (e.g. 12) wrap by characters per line. Enter and blank lines are preserved.
- Outline thickness is exact (distance-field based) when scipy is available, with a morphological fallback otherwise.
