# LN-Image & Mask Preview

Previews the composite of an image and a mask and always outputs the composite image: with both connected, the mask is overlaid in the chosen color and opacity; mask only previews the mask as grayscale; image only previews the image. The mask color is picked with a color picker. Batches are composited frame by frame, and a mask whose size differs from the image is resized to fit.

## Inputs (top to bottom)

| Input | Type | Default | Description |
| --- | --- | --- | --- |
| `图像` | IMAGE | - | Optional. Base image; leave unconnected to preview the mask alone. |
| `遮罩` | MASK | - | Optional. Mask to overlay; leave unconnected to preview the image alone. Resized to the image size when needed. |
| `遮罩不透明度` | FLOAT | `1` | **Required**. Overlay opacity: 1 fully covers with the mask color, 0 hides the mask. |
| `遮罩颜色` | COLOR | `#ffffff` | **Required**. Overlay color, chosen with the color picker. |

## Outputs (top to bottom)

| Output | Type | Description |
| --- | --- | --- |
| `合并图` | IMAGE | The composited image (same as the preview). |

## Notes

- At least one of image/mask must be connected, otherwise the node errors.
- Batch counts must match, or one side must be a single frame (broadcast to the other batch). This differs from the KJ original, which errors on size mismatch; LN resizes the mask instead.
- RGBA images keep their alpha channel; only RGB is blended.
