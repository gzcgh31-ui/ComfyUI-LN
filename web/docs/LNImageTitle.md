# LN-Image Title

Adds an outside title bar above or below the image, or overlays a title inside the image; batch images can take per-line titles.

## Inputs

| Input | Type | Default | Notes |
| --- | --- | --- | --- |
| `Image` | IMAGE | – | **Required**. Image that receives the title; a batch consumes one title line per frame. |
| `Titles (one per line)` | STRING | `image-01` | **Required**. One line per frame in the batch; frames without a line keep an empty title bar. |
| `Title Position` | COMBO | – | **Required**. Title bar position: "Outside Top/Bottom" extends a bar outside the image (output grows taller); "Inside Top/Bottom" overlays the bar inside the image (size unchanged); "Middle" centers the bar. |
| `Bar Color` | COLOR | `#2563EB` | Title bar background color. **Required.** |
| `Bar Opacity` | INT | `60` | **Required**. Opacity of the title bar background; 0 makes it fully transparent. |
| `Bar Height` | INT | `10` | Bar height as a percentage of image height. **Required.** |
| `Font Size` | INT | `36` | **Required**. Title font size in pixels. |
| `Padding` | INT | `4` | Gap between title bar and image edge. **Required.** |
| `Text Color` | COLOR | `#FFFFFF` | **Required**. Color of the title text. |
| `Text Alignment` | COMBO | – | **Required**. Horizontal alignment of the title text inside the bar: Left, Center or Right. |
| `Output Size` | COMBO | – | **Required**. Scale the image by its longest edge before drawing the title: "Original" keeps the size; "1K/2K/4K" scales the longest edge to 1024/2048/4096. |

## Outputs

| Output | Type | Notes |
| --- | --- | --- |
| `Image` | IMAGE | Image with titles drawn. |

## Notes

- One title line per batch image; images without a title get no title bar (outside positions pad the height with edge-replicated pixels).
- Text auto-shrinks to fit the bar height and width, then truncates with an ellipsis if needed.
- Fonts prefer system CJK fonts; set COMFYUI_LN_TITLE_FONT or drop a font into the package fonts/ folder. Fallbacks are logged.
