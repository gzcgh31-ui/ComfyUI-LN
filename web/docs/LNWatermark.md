# LN-Watermark

Add a text or image watermark: connect Watermark Image for an image watermark, otherwise a text watermark is used. Text size is a percentage of the base height; image watermarks scale by their own size. Supports position, offsets, rotation, text tiling and opacity; batches are processed frame by frame.

## Inputs (top to bottom)

| Input | Type | Default | Description |
| --- | --- | --- | --- |
| `图像` | IMAGE | — | **Required**. The image to watermark. |
| `水印文本` | STRING | `水印` | **Required**. Text watermark content. Ignored when "Watermark Image" is connected; empty means no watermark. |
| `字体` | COMBO | first font | **Required**. Font for the text watermark; lists only fonts in the plugin fonts/ folder, downloading a default font on first use when the folder is empty. |
| `水印大小百分比` | INT | `5` | **Required**. Text: font size = base height × percent. Image: scaled by its own size (100 = original). 0 adds no watermark. |
| `水印不透明度` | INT | `50` | **Required**. Watermark opacity in percent: 0 fully transparent, 100 fully opaque. Image watermarks scale their own alpha by this ratio. |
| `水平位置` | COMBO | `居中` | **Required**. Horizontal position: centered, left, or right. Ignored when tiling. |
| `垂直位置` | COMBO | `居中` | **Required**. Vertical position: centered, top, or bottom. Ignored when tiling. |
| `X偏移百分比` | INT | `0` | **Required**. Horizontal offset as a percent of base width: inward at the edges, rightward when centered. Ignored when tiling. |
| `Y偏移百分比` | INT | `0` | **Required**. Vertical offset as a percent of base height: inward at the edges, downward when centered. Ignored when tiling. |
| `文字颜色` | COLOR | `#ffffff` | **Required**. Text watermark color (color picker). Ignored when "Watermark Image" is connected. |
| `水印平铺` | BOOLEAN | `false` | **Required**. Tile the text watermark in a grid over the whole image (each block rotated individually); position and offsets are ignored. Image watermarks do not tile. |
| `水印角度` | INT | `0` | **Required**. Watermark rotation in degrees; positive is counter-clockwise. |
| `水印间距` | INT | `10` | **Required**. Gap between tiled blocks as a percent of base height (same horizontally and vertically). Ignored when not tiling. |
| `输出透明通道` | BOOLEAN | `false` | **Required**. Off: output RGB without alpha. On: output RGBA keeping the base image alpha. |
| `水印图像` | IMAGE | — | Optional: connect to use an image watermark instead (text, font, color, tiling and spacing are ignored). Paired cyclically per batch frame. |

## Outputs (top to bottom)

| Output | Type | Description |
| --- | --- | --- |
| `图像` | IMAGE | The watermarked image; batches are processed frame by frame. |

## Notes

- Text and image watermarks are mutually exclusive: connecting "Watermark Image" selects the image path.
- Offsets are always non-negative: inward at the edges, right/down when centered (matching the Goohai original).
- Opacity applies at its true ratio (50 is half-transparent); the Goohai original applies alpha twice in compositing, so its 50 looks like about 25.
- Size 0, opacity 0, or empty text returns the image unchanged instead of erroring.
