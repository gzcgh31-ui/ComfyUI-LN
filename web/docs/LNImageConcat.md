# LN-Image Concat

Concatenates multiple images horizontally, vertically, or in a grid. The first image sets the size baseline: horizontal scales the rest to the first image's height, vertical to its width, grid fits each image centered in a first-image-sized cell. Grid Columns 0 computes columns automatically (square root of the image count, rounded up). Dropdowns: Layout chooses horizontal/vertical/grid; Crop Mode none is plain concatenation, the rest are two-image split modes (exactly two images; the second is cover-cropped to the first image's size first): Standard Crop joins the left half of the first image with the right half of the second into a continuous split (top/bottom halves when vertical), Left/Center/Right Crop place the same-position halves of both images side by side (Left = top, Right = bottom when vertical). Crop modes cannot combine with grid columns other than 1.

## Inputs

| Input | Type | Default | Notes |
| --- | --- | --- | --- |
| `Images` | IMAGE (dynamic) | – | Images to concatenate; transparency is composited onto the background color. **Required.** |
| `Layout` | COMBO | `横向` | Horizontal, vertical or grid. **Required.** |
| `Crop Mode` | COMBO | `none` | Crop concatenation needs exactly two images; not with grid columns other than 1. **Required.** |
| `Grid Columns` | INT | `0` | Grid column count; 0 = automatic. **Required.** |
| `Margin / Spacing` | INT | `4` | Outer margin and spacing in pixels. **Required.** |
| `Background Color` | COLOR | `#2563EB` | Canvas background; also composites transparent pixels. **Required.** |

## Outputs

| Output | Type | Notes |
| --- | --- | --- |
| `Image` | IMAGE | Concatenated image. |

## Notes

- The first image sets the size baseline. Batches are flattened; at most 256 images and 64MP of canvas are allowed.
- Crop modes require exactly two images and cannot be combined with grid columns other than 1.
- Grayscale, gray+alpha and RGBA inputs are supported; transparent pixels are composited onto the background color.
