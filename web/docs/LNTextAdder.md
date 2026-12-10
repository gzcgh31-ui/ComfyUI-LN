# LN-Text Adder

Renders text onto an image with adjustable font, size, spacing, position, max width, alignment and outline. The Font dropdown lists only font files in the plugin fonts/ folder; add fonts there and restart ComfyUI to use them. System fonts are not read.

## Inputs

| Input | Type | Default | Notes |
| --- | --- | --- | --- |
| `Image` | IMAGE | – | **Required**. Base image; supports RGB, RGBA, grayscale and batches. Output keeps the input size. |
| `Text` | STRING | `` | **Required**. Text to render. Enter starts a new line; long lines wrap at Max Width. |
| `Font` | COMBO | – | **Required**. Font dropdown listing only the plugin fonts/ folder; restart ComfyUI after adding fonts. When fonts/ is empty, the first use downloads the default font (Noto Sans CJK SC Regular, ~16 MB) automatically. |
| `Font Size` | INT | `48` | **Required**. Font size in pixels. |
| `Letter Spacing` | INT | `0` | **Required**. Extra horizontal gap between characters; negative values tighten. |
| `Line Spacing` | INT | `0` | **Required**. Line height = glyph height + this value; positive spreads lines, negative tightens. |
| `X` | INT | `50` | **Required**. X coordinate of the text block's top-left corner; negative values allowed for bleed layouts. |
| `Y` | INT | `50` | **Required**. Y coordinate of the first line's glyph top; negative values allowed. |
| `Max Width` | INT | `0` | **Required**. Wrap lines wider than this; 0 = unlimited. Small values (e.g. 12) wrap by characters per line. |
| `Alignment` | COMBO | `left` | **Required**. Alignment within the Max Width area: left, center or right; with Max Width 0 the text block's own width is used. |
| `Text Color` | COLOR | `#ffffff` | **Required**. Text fill color (color picker). |
| `Outline Color` | COLOR | `#000000` | **Required**. Outline color (color picker). |
| `Outline Width` | INT | `0` | **Required**. Outline thickness in pixels; 0 disables the outline. |

## Outputs

| Output | Type | Notes |
| --- | --- | --- |
| `Image` | IMAGE | Image with text rendered. |

## Notes

- The Font dropdown lists only font files in the plugin fonts/ folder (see fonts/README.md); system fonts are not read. Add your own fonts to that folder and restart ComfyUI to use them. A selected font missing from the folder falls back to the first font in the folder instead of failing. When fonts/ is empty, the first use downloads the default font automatically; if that fails it falls back to PIL's built-in font with a console warning.
- Max Width wraps by pixels; small values (e.g. 12) wrap by characters per line. Enter and blank lines are preserved.
- Outline thickness is exact (distance-field based) when scipy is available, with a morphological fallback otherwise.
