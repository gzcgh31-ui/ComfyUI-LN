# LN-Image Title

Adds an outside title bar above or below the image, or overlays a title inside the image; batch images can take per-line titles. Dropdowns: Title Position Outside Top/Bottom extends the canvas with a bar (taller output), Inside Top/Bottom overlays the bar on the image, Middle centers it; Text Alignment aligns text left/center/right inside the bar; Output Size scales by long edge before drawing: Original keeps size, 1K/2K/4K scale to that long edge.

## Inputs

| Input | Type | Default | Notes |
| --- | --- | --- | --- |
| `Image` | IMAGE | – | Input image; batches supported. **Required.** |
| `Titles (one per line)` | STRING | `image-01` | One title line per batch image. **Required.** |
| `Title Position` | COMBO | – | Outside/inside top, middle, inside/outside bottom. **Required.** |
| `Bar Color` | COLOR | `#2563EB` | Title bar background color. **Required.** |
| `Bar Opacity` | INT | `60` | Bar background opacity, 0-100%. **Required.** |
| `Bar Height` | INT | `10` | Bar height as a percentage of image height. **Required.** |
| `Font Size` | INT | `36` | Title font size; auto-shrinks to fit. **Required.** |
| `Padding` | INT | `4` | Gap between title bar and image edge. **Required.** |
| `Text Color` | COLOR | `#FFFFFF` | Title text color. **Required.** |
| `Text Alignment` | COMBO | – | Left, center or right. **Required.** |
| `Output Size` | COMBO | – | Scale by long edge before drawing: original, 1K, 2K or 4K. **Required.** |

## Outputs

| Output | Type | Notes |
| --- | --- | --- |
| `Image` | IMAGE | Image with titles drawn. |

## Notes

- One title line per batch image; images without a title get no title bar (outside positions pad the height with edge-replicated pixels).
- Text auto-shrinks to fit the bar height and width, then truncates with an ellipsis if needed.
- Fonts prefer system CJK fonts; set COMFYUI_LN_TITLE_FONT or drop a font into the package fonts/ folder. Fallbacks are logged.
