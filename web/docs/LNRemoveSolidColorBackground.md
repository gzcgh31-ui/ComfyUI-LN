# LN-Remove Solid Background

Estimates the dominant solid background color from the image borders and removes matching colors across the whole image.

## Inputs

| Input | Type | Default | Notes |
| --- | --- | --- | --- |
| `Image` | IMAGE | – | **Required**. Input image; supports RGB, RGBA, grayscale and batches, each image detects its own background color. |
| `Color Threshold` | FLOAT | `0.1` | **Required**. Normalized by mean per-channel color difference (0-1 maps to a mean difference of 0-255); at maximum any color can be removed. |
| `Edge Sample Density` | INT | `30` | **Required**. Smaller values sample the border more densely for background estimation. |
| `Expand Removal` | INT | `0` | **Required**. Expands the removed region by this many pixels. |
| `Blur Radius` | FLOAT | `0.5` | **Required**. 0 keeps hard edges; above 0 feathers symmetrically. Semi-transparent edges are decontaminated against the background color. |

## Outputs

| Output | Type | Notes |
| --- | --- | --- |
| `Transparent Image` | IMAGE | RGBA with background removed. |
| `Foreground Mask` | MASK | White = kept foreground. |
| `Repaint Mask` | MASK | White = removed background (ComfyUI convention). |

## Notes

- The threshold is normalized by mean per-channel color difference (0-1 maps to a mean difference of 0-255).
- Semi-transparent edges are decontaminated against the background color, so compositing onto a new background leaves no color halo.
- Foreground Mask is white on kept foreground; Repaint Mask is white on the removed background (ComfyUI convention) and can feed inpaint nodes directly.
- Best for solid or near-solid backgrounds; hair, glass and complex shadows need a dedicated matting model.
