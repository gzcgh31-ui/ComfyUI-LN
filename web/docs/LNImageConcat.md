# LN-Image Concat

Concatenates multiple images horizontally, vertically, or in a grid. The first image sets the size baseline: horizontal scales the rest to the first image's height, vertical to its width, grid fits each image centered in a first-image-sized cell. Grid Columns 0 computes columns automatically (square root of the image count, rounded up).

## Inputs

| Input | Type | Default | Notes |
| --- | --- | --- | --- |
| `Images` | IMAGE (dynamic) | – | **Required**. Images to concatenate; images with transparency are composited onto the background color first. |
| `Layout` | COMBO | `横向` | **Required**. Arrangement: "Horizontal" side by side; "Vertical" stacked; "Grid" rows and columns per Grid Columns. |
| `Crop Mode` | COMBO | `none` | **Required**. Two-image split concatenation (exactly two images; the second is first scaled to cover the first image's size and center-cropped): "none" plain concatenation; "Standard" joins the first image's left half with the second's right half as one continuous split (top/bottom halves when vertical); "Left/Center/Right" place the same-position halves side by side (vertical: Left=top, Right=bottom). Not compatible with grid columns other than 1. |
| `Grid Columns` | INT | `0` | **Required**. Grid layout only; 0 computes columns automatically. |
| `Margin / Spacing` | INT | `4` | **Required**. Outer margin and spacing between images, in pixels. |
| `Background Color` | COLOR | `#2563EB` | **Required**. Canvas background color; also used to composite transparent pixels. |

## Outputs

| Output | Type | Notes |
| --- | --- | --- |
| `Image` | IMAGE | Concatenated image. |

## Notes

- The first image sets the size baseline. Batches are flattened; at most 256 images and 64MP of canvas are allowed.
- Crop modes require exactly two images and cannot be combined with grid columns other than 1.
- Grayscale, gray+alpha and RGBA inputs are supported; transparent pixels are composited onto the background color.
